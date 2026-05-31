# dataset.py
# Loads PBR material textures and exposes them as PyTorch datasets for the two
# compression methods:
#   - CoordinateTextureDataset : (uv, texel) pairs       → trains the INR
#   - BlockTextureDataset      : (block_index, block)    → trains the block net

import os
from PIL import Image
import numpy as np
import torch
from torch.utils.data import Dataset


# ── Material loading ────────────────────────────────────────────────────────

def load_material_stack(
    mat_dir: str,
    diffuse_name: str = "diffuse.png",
    normal_name:  str = "normal_dx.png",
    rough_name:   str = "rough.png",
    size: int = 512,
) -> np.ndarray:
    """
    Load one material's three maps and stack them into an H×W×7 float array.

    Channel layout: [diffuse R, G, B | normal R, G, B | roughness].
    All values are normalised to [0, 1] and resized to (size, size).
    """

    # Diffuse and normal are colour (3 channels); roughness is single-channel.
    def load_rgb(path: str) -> np.ndarray:
        img = Image.open(path).convert("RGB").resize((size, size), Image.BICUBIC)
        return np.asarray(img, dtype=np.float32) / 255.0          # H, W, 3

    def load_gray(path: str) -> np.ndarray:
        img = Image.open(path).convert("L").resize((size, size), Image.BICUBIC)
        return np.asarray(img, dtype=np.float32) / 255.0          # H, W

    diffuse = load_rgb(os.path.join(mat_dir, diffuse_name))        # H, W, 3
    normal  = load_rgb(os.path.join(mat_dir, normal_name))         # H, W, 3
    rough   = load_gray(os.path.join(mat_dir, rough_name))[..., None]  # H, W, 1

    # Concatenate along the channel axis → H, W, 7
    return np.concatenate([diffuse, normal, rough], axis=2)


# ── Coordinate dataset (for the INR) ────────────────────────────────────────

class CoordinateTextureDataset(Dataset):
    """
    Yields (uv_coordinate, texel) pairs for a SINGLE material.

    Each pixel becomes one training sample: the network learns the mapping
    (u, v) → 7-channel texel value.

    IMPORTANT: never mix materials in one dataset. Two materials have different
    texels at the same (u, v), so the target becomes non-unique and the network
    is forced to predict their average (a muddy mean image).
    """

    def __init__(self, mat_dir: str, size: int = 512):
        self.tex = load_material_stack(mat_dir, size=size)        # H, W, 7
        self.H, self.W, self.C = self.tex.shape

    def __len__(self) -> int:
        return self.H * self.W   # one sample per pixel

    def __getitem__(self, idx: int):
        # Flat index → (row, col) pixel position
        y, x = divmod(idx, self.W)

        # Normalise pixel position to a UV coordinate in [0, 1]
        coord = torch.tensor(
            [x / (self.W - 1), y / (self.H - 1)],
            dtype=torch.float32,
        )                                                         # (2,)
        texel = torch.tensor(self.tex[y, x], dtype=torch.float32)  # (7,)
        return coord, texel


# ── Block dataset (for the block decoder) ───────────────────────────────────

class BlockTextureDataset(Dataset):
    """
    Yields (block_index, flattened 4×4×7 block) for a SINGLE material.

    The block index identifies which learnable latent code corresponds to this
    block; the flattened block is the reconstruction target. Together these
    train the shared decoder and the per-block latent table jointly.
    """

    def __init__(self, mat_dir: str, size: int = 512, block_size: int = 4):
        # Crop size down to a multiple of block_size so blocks tile exactly.
        size = (size // block_size) * block_size

        self.tex = load_material_stack(mat_dir, size=size)        # H, W, 7
        self.H, self.W, self.C = self.tex.shape
        self.block_size = block_size

        # Number of blocks along each axis
        self.bh = self.H // block_size   # block rows
        self.bw = self.W // block_size   # block cols

    def __len__(self) -> int:
        return self.bh * self.bw   # one sample per block

    def __getitem__(self, idx: int):
        # Flat block index → (block_row, block_col)
        brow, bcol = divmod(idx, self.bw)

        # Top-left pixel of this block
        y0, x0 = brow * self.block_size, bcol * self.block_size

        # Extract the 4×4×7 block and flatten to a 112-vector (channels innermost)
        block = self.tex[y0:y0 + self.block_size, x0:x0 + self.block_size, :]
        return idx, torch.tensor(block.reshape(-1), dtype=torch.float32)