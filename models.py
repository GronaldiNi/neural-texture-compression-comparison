# models.py
# Neural network definitions for the two compression methods.
#   MultiResGrid    : multi-resolution feature encoding (shared building block)
#   CoordinateNet   : the INR — (u,v) → texel, no pixel data stored
#   BlockDecoder    : the block method — latent code → 4×4 texel block


import torch
import torch.nn.functional as F
from torch import nn


# Multi-Resolution Feature Grid

class MultiResGrid(nn.Module):
    def __init__(
        self,
        levels:   int = 8,
        base_res: int = 16,
        max_res:  int = 128,
        feat_dim: int = 2,
    ):
        super().__init__()
        self.levels   = levels
        self.feat_dim = feat_dim

        # Resolutions grow geometrically from base_res to max_res across levels.
        growth = (max_res / base_res) ** (1.0 / max(levels - 1, 1))
        self.resolutions = [
            max(2, round(base_res * growth ** lvl)) for lvl in range(levels)
        ]

        # One learnable grid per level, shaped (1, feat_dim, res, res) so it can
        # be sampled directly by F.grid_sample.
        self.grids = nn.ParameterList([
            nn.Parameter(torch.empty(1, feat_dim, res, res))
            for res in self.resolutions
        ])

        # Initialise near zero so the first forward pass doesn't saturate the MLP.
        for grid in self.grids:
            nn.init.uniform_(grid, -1e-4, 1e-4)

    @property
    def out_dim(self) -> int:
        #Total feature dimension after concatenating all levels.
        return self.levels * self.feat_dim

    def forward(self, uv: torch.Tensor) -> torch.Tensor:
        #uv: (N, 2) coordinates in [0, 1].Returns concatenated features of shape (N, levels * feat_dim).
        # grid_sample expects coords in [-1, 1] and a 4D sampling grid.
        # We treat the N query points as a (1, 1, N, 2) "image" of coordinates.
        xy = (uv * 2.0 - 1.0).unsqueeze(0).unsqueeze(0)   # (1, 1, N, 2)

        features = []
        for grid in self.grids:
            sampled = F.grid_sample(
                grid, xy,
                mode="bilinear",
                align_corners=True,
                padding_mode="border",   # clamp to edge outside [0,1]
            )                            # (1, feat_dim, 1, N)
            features.append(sampled.squeeze(0).squeeze(1).T)   # (N, feat_dim)

        return torch.cat(features, dim=1)   # (N, levels * feat_dim)


# Coordinate Network (INR)

class CoordinateNet(nn.Module):
    """
    Implicit neural representation: maps (u, v) → 7-channel texel.

    The compressed file is simply this network's weights (grid + MLP); no pixel
    data is stored. Decompression queries the network on a grid of coordinates.

    Design notes:
      - MultiResGrid encoding instead of Fourier features (local, multi-scale).
      - SELU activations: self-normalising, good gradient flow (Fujieda & Harada).
      - Trained one model per material (mixing materials destroys the mapping).
    """

    def __init__(
        self,
        out_dim:       int = 7,
        grid_levels:   int = 8,
        grid_base_res: int = 16,
        grid_max_res:  int = 128,
        grid_feat_dim: int = 2,
        hidden_dim:    int = 128,
        num_layers:    int = 3,
    ):
        super().__init__()

        # Feature encoding stage
        self.grid = MultiResGrid(
            levels=grid_levels, base_res=grid_base_res,
            max_res=grid_max_res, feat_dim=grid_feat_dim,
        )

        # Decoder MLP: encoded features → texel value.
        # Build [Linear, SELU] × num_layers, then a final Linear + Sigmoid
        # to constrain outputs to [0, 1].
        layers = [nn.Linear(self.grid.out_dim, hidden_dim), nn.SELU()]
        for _ in range(num_layers - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.SELU()]
        layers += [nn.Linear(hidden_dim, out_dim), nn.Sigmoid()]
        self.mlp = nn.Sequential(*layers)

    def forward(self, uv: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.grid(uv))

    def param_count(self) -> dict:
        """Parameter counts split into grid vs. MLP, for reporting."""
        grid_p = sum(g.numel() for g in self.grid.grids)
        mlp_p  = sum(p.numel() for p in self.mlp.parameters())
        return {"grid": grid_p, "mlp": mlp_p, "total": grid_p + mlp_p}

    def grid_resolutions(self) -> list:
        return self.grid.resolutions


# Block Decoder

class BlockDecoder(nn.Module):
    """
    Shared decoder for the block method: latent code → flattened 4×4 texel block.

    Each texture block has its own learnable latent code (stored separately in an
    nn.Embedding during training). The decoder is shared across all blocks, so
    the compressed file is: decoder weights + the per-block latent table.

    Decompression: run every latent code through the decoder, then tile the
    resulting blocks back into the full image.
    """

    def __init__(
        self,
        latent_dim:   int = 8,
        hidden_dim:   int = 128,
        out_channels: int = 7,
        block_size:   int = 4,
    ):
        super().__init__()
        self.latent_dim   = latent_dim
        self.block_size   = block_size
        self.out_channels = out_channels

        # Output is the flattened block: block_size² texels × out_channels.
        out_dim = block_size * block_size * out_channels   # 4·4·7 = 112

        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim), nn.SELU(),
            nn.Linear(hidden_dim, hidden_dim), nn.SELU(),
            nn.Linear(hidden_dim, out_dim),    nn.Sigmoid(),   # clamp to [0,1]
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        #z: (N, latent_dim) → (N, block_size² · out_channels).
        return self.net(z)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())