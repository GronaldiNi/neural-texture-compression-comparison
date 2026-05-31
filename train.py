# train.py
# Trains both compression models, one per material:
#   train_coordinate() : fits a CoordinateNet (INR) to a material
#   train_block()      : fits a BlockDecoder + per-block latent codes

import os
import time
import torch
from torch import nn
from torch.utils.data import DataLoader

from dataset import CoordinateTextureDataset, BlockTextureDataset
from models import CoordinateNet, BlockDecoder

MATERIALS = ["stone", "tiling", "wood"]
DATA_ROOT = "data"
SIZE      = 512        # texture resolution
OUT_DIR   = "outputs"

# Per-channel loss weights: [diffuse RGB | normal RGB | roughness].
# Normals are upweighted 1.5× because they are higher-frequency and matter more
# for shading; diffuse and roughness stay at the 1.0× baseline.
CHANNEL_WEIGHTS = torch.tensor([1.0, 1.0, 1.0,    # diffuse
                                1.5, 1.5, 1.5,    # normal
                                1.0])             # roughness


# Loss functions

def _weighted_mse(pred: torch.Tensor, target: torch.Tensor,
                  weights: torch.Tensor) -> torch.Tensor:
    """Mean squared error with a per-channel weighting applied before averaging."""
    w = weights.to(pred.device)
    return ((pred - target) ** 2 * w).mean()


def _make_block_weights(block_size: int, device) -> torch.Tensor:
    """
    The block target is a flat vector of shape (block_size² · C,) laid out with
    channels innermost. Tile the per-channel weights to match that layout so the
    same weighting can be applied to the block loss.
    """
    return (CHANNEL_WEIGHTS
            .unsqueeze(0)                          # (1, C)
            .expand(block_size * block_size, -1)   # (B², C)
            .reshape(-1)                           # (B² · C,)
            .to(device))


# Progress / timing helpers

def _fmt_time(seconds: float) -> str:
    return f"{seconds:.1f}s" if seconds < 60 else f"{seconds / 60:.1f}m"


def _progress(epoch, epochs, loss, lr, epoch_times) -> str:
    """Format a one-line progress string with a rolling average epoch time + ETA."""
    n     = min(len(epoch_times), 10)              # rolling window
    avg_t = sum(epoch_times[-n:]) / n
    eta   = avg_t * (epochs - epoch)
    return (f"  epoch {epoch:4d}/{epochs}  loss={loss:.6f}  lr={lr:.1e}  "
            f"{avg_t:.2f}s/ep  ETA {_fmt_time(eta)}")


# Coordinate (INR) training

def train_coordinate(
    material: str,
    data_root: str = DATA_ROOT,
    size:      int = SIZE,
    # Feature grid configuration
    grid_levels:   int = 8,
    grid_base_res: int = 16,
    grid_max_res:  int = 128,   # keep ≤ size; larger → better quality, bigger file
    grid_feat_dim: int = 2,
    # MLP decoder configuration
    hidden_dim: int = 128,
    num_layers: int = 3,
    # Optimisation
    epochs:     int = 200,
    batch_size: int = 8192,
    lr:         float = 5e-4,
    out_dir:    str = OUT_DIR,
    device:     str = None,
):
    #Fit one CoordinateNet to a single material and save its checkpoint.
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"\n[Coordinate] {material}"
          f"  grid={grid_levels}L×{grid_base_res}–{grid_max_res}R×{grid_feat_dim}F"
          f"  mlp={hidden_dim}×{num_layers}  E={epochs}  dev={device}")

    # Data: one (uv, texel) sample per pixel
    ds     = CoordinateTextureDataset(os.path.join(data_root, material), size=size)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=0)

    # Model
    model = CoordinateNet(
        out_dim=ds.C,
        grid_levels=grid_levels, grid_base_res=grid_base_res,
        grid_max_res=grid_max_res, grid_feat_dim=grid_feat_dim,
        hidden_dim=hidden_dim, num_layers=num_layers,
    ).to(device)

    pc = model.param_count()
    print(f"  Params → grid: {pc['grid']:,}  mlp: {pc['mlp']:,}  "
          f"total: {pc['total']:,}  resolutions: {model.grid_resolutions()}")

    # Optimiser + cosine LR decay to 1% of the initial rate
    opt   = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.01)

    # Training loop
    log_every     = max(1, epochs // 20)
    epoch_times   = []
    t_train_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        total_loss = 0.0

        for coords, target in loader:
            coords, target = coords.to(device), target.to(device)
            loss = _weighted_mse(model(coords), target, CHANNEL_WEIGHTS)

            opt.zero_grad()
            loss.backward()
            opt.step()

            total_loss += loss.item() * coords.size(0)   # un-average for the epoch mean

        epoch_times.append(time.perf_counter() - t0)
        sched.step()

        if epoch % log_every == 0 or epoch == 1:
            print(_progress(epoch, epochs, total_loss / len(ds),
                            sched.get_last_lr()[0], epoch_times))

    total_time = time.perf_counter() - t_train_start
    print(f"  ✓ Done: {_fmt_time(total_time)} total  ({total_time / epochs:.2f}s/epoch avg)")

    # Save checkpoint: model weights + all config needed to rebuild it at eval time
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{material}_coordinate.pt")
    torch.save(dict(
        state         = model.state_dict(),
        size          = size,
        channels      = ds.C,
        grid_levels   = grid_levels,
        grid_base_res = grid_base_res,
        grid_max_res  = grid_max_res,
        grid_feat_dim = grid_feat_dim,
        hidden_dim    = hidden_dim,
        num_layers    = num_layers,
        train_time_s  = total_time,
        avg_epoch_s   = total_time / epochs,
        epochs        = epochs,
    ), path)
    print(f"  → {path}")


# Block training

def train_block(
    material: str,
    data_root: str = DATA_ROOT,
    size:       int = SIZE,
    latent_dim: int = 8,
    hidden_dim: int = 128,
    block_size: int = 4,
    epochs:     int = 200,
    batch_size: int = 1024,
    lr_dec:     float = 1e-3,    # decoder learning rate
    lr_lat:     float = 1e-2,    # latent-code learning rate (higher: codes from scratch)
    out_dir:    str = OUT_DIR,
    device:     str = None,
):
    #Jointly fit a shared BlockDecoder and per-block latent codes for one material.
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"\n[Block] {material}"
          f"  lat={latent_dim}  hidden={hidden_dim}  E={epochs}  dev={device}")

    # Data: one (block_index, flat_block) sample per 4×4 block
    ds     = BlockTextureDataset(os.path.join(data_root, material), size, block_size)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=0)

    # One learnable latent code per block, plus the shared decoder
    latents = nn.Embedding(len(ds), latent_dim).to(device)
    nn.init.normal_(latents.weight, 0.0, 0.1)
    decoder = BlockDecoder(latent_dim, hidden_dim, ds.C, block_size).to(device)

    dec_p, lat_p = decoder.param_count(), latents.weight.numel()
    print(f"  Params → decoder: {dec_p:,}  latents: {lat_p:,}  "
          f"total: {dec_p + lat_p:,}  blocks: {len(ds):,}")

    # Decoder and latents get separate learning rates in one optimiser
    opt = torch.optim.Adam([
        {"params": decoder.parameters(), "lr": lr_dec},
        {"params": latents.parameters(), "lr": lr_lat},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr_dec * 0.01)

    # Precompute the flat-block loss weights once
    block_weights = _make_block_weights(block_size, device)

    # Training loop
    log_every     = max(1, epochs // 20)
    epoch_times   = []
    t_train_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        decoder.train()
        total_loss = 0.0

        for idx, block_flat in loader:
            idx, block_flat = idx.to(device), block_flat.to(device)
            # Look up each block's latent code, decode it, compare to the target
            pred = decoder(latents(idx))
            loss = ((pred - block_flat) ** 2 * block_weights).mean()

            opt.zero_grad()
            loss.backward()
            opt.step()

            total_loss += loss.item() * idx.size(0)

        epoch_times.append(time.perf_counter() - t0)
        sched.step()

        if epoch % log_every == 0 or epoch == 1:
            print(_progress(epoch, epochs, total_loss / len(ds),
                            sched.get_last_lr()[0], epoch_times))

    total_time = time.perf_counter() - t_train_start
    print(f"  ✓ Done: {_fmt_time(total_time)} total  ({total_time / epochs:.2f}s/epoch avg)")

    # Save: decoder weights + latent table + config + layout (bh, bw for re-tiling)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{material}_block.pt")
    torch.save(dict(
        decoder_state = decoder.state_dict(),
        latents       = latents.weight.detach().cpu(),
        size          = size,
        channels      = ds.C,
        latent_dim    = latent_dim,
        hidden_dim    = hidden_dim,
        block_size    = block_size,
        bh            = ds.bh,
        bw            = ds.bw,
        train_time_s  = total_time,
        avg_epoch_s   = total_time / epochs,
        epochs        = epochs,
    ), path)
    print(f"  → {path}")

if __name__ == "__main__":
    t_all = time.perf_counter()

    for mat in MATERIALS:
        train_coordinate(mat)
    for mat in MATERIALS:
        train_block(mat)

    total = time.perf_counter() - t_all
    print(f"\n{'═' * 50}")
    print(f"All training complete in {_fmt_time(total)}")
    print(f"{'═' * 50}")