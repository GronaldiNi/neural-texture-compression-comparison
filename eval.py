# eval.py
# Methods evaluated:
#   eval_coordinate()       : the INR
#   eval_block()            : block method, float32 latents
#   eval_block_quantized()  : block method, latents quantised to int8
#   eval_jpeg()             : JPEG baseline
#   bc_theoretical()        : theoretical BC1+BC4 size (no PSNR)

import io, os, time
import numpy as np
from PIL import Image
import torch

# SSIM is optional; if scikit-image isn't installed we skip it gracefully.
try:
    from skimage.metrics import structural_similarity as _ssim_fn
    HAS_SKIMAGE = True
except ImportError:
    HAS_SKIMAGE = False

from dataset import load_material_stack
from models import CoordinateNet, BlockDecoder

OUT_DIR   = "outputs"
DATA_ROOT = "data"
MATERIALS = ["stone", "tiling", "wood"]
EVAL_SIZE = 512   # must match the training resolution


# ── Metric helpers ───────────────────────────────────────────────────────────

def psnr(mse: float) -> float:
    """Peak signal-to-noise ratio in dB. PSNR = 10·log10(1/MSE) for data in [0,1]."""
    return float("inf") if mse <= 0.0 else 10.0 * np.log10(1.0 / mse)

def file_kb(path: str) -> float:
    return os.path.getsize(path) / 1024.0

def fmt_time(s: float) -> str:
    if s < 60:   return f"{s:.1f}s"
    if s < 3600: return f"{s / 60:.1f}m"
    return f"{s / 3600:.1f}h"

def bpp(comp_kb: float, H: int, W: int) -> float:
    #Bits per pixel of the compressed file. Measured against the full image area.
    return comp_kb * 1024.0 * 8.0 / (H * W)


def _ssim_channels(a: np.ndarray, b: np.ndarray) -> float:
    #Mean SSIM computed per channel. Inputs (H,W,C) or (H,W) in [0,1].
    if not HAS_SKIMAGE:
        return float("nan")
    a, b = np.clip(a, 0, 1), np.clip(b, 0, 1)
    if a.ndim == 2:
        return float(_ssim_fn(a, b, data_range=1.0))
    return float(np.mean([
        _ssim_fn(a[..., c], b[..., c], data_range=1.0)
        for c in range(a.shape[-1])
    ]))


def compute_metrics(tex: np.ndarray, recon: np.ndarray) -> dict:
    #PSNR and SSIM for each channel group (diffuse / normal / roughness), plus the averages over groups.
    #Caveat: stone and tiling roughness maps are near-constant, so their
    #roughness PSNR is very high and inflates avg_psnr — avg_ssim is the more
    #representative quality summary for those materials.
    groups = {
        "diffuse": (tex[..., :3],  recon[..., :3]),
        "normal":  (tex[..., 3:6], recon[..., 3:6]),
        "rough":   (tex[..., 6:],  recon[..., 6:]),
    }

    p_dict, s_dict = {}, {}
    for name, (t, r) in groups.items():
        mse          = float(np.mean((t - r) ** 2))
        p_dict[name] = psnr(mse)
        s_dict[name] = _ssim_channels(t, r)

    # Average only over finite PSNRs (a perfect channel gives +inf).
    finite_psnr = [v for v in p_dict.values() if v < float("inf")]
    finite_ssim = [v for v in s_dict.values() if not np.isnan(v)]
    return dict(
        psnr     = p_dict,
        ssim     = s_dict,
        avg_psnr = float(np.mean(finite_psnr)) if finite_psnr else float("inf"),
        avg_ssim = float(np.mean(finite_ssim)) if finite_ssim else float("nan"),
    )


# Shared output / packaging helpers

def save_maps(recon: np.ndarray, material: str, tag: str, out_dir: str):
    #Write the diffuse / normal / roughness reconstructions as PNGs.
    os.makedirs(out_dir, exist_ok=True)
    slices = {"diffuse": recon[..., :3], "normal": recon[..., 3:6], "rough": recon[..., 6:]}
    for name, ch in slices.items():
        arr = np.clip(ch[..., 0] if ch.shape[-1] == 1 else ch, 0, 1)
        Image.fromarray((arr * 255).astype(np.uint8)).save(
            os.path.join(out_dir, f"{material}_{tag}_{name}.png"))


def _result(method, material, metrics, orig_kb, comp_kb, H, W, infer_s,
            train_time_s=0., avg_epoch_s=0., epochs=0,
            params_grid=0, params_mlp=0) -> dict:
    #Bundle everything report() / summary_table() / sweep.py expect into one dict.
    return dict(
        method       = method,
        material     = material,
        psnr         = metrics["psnr"],
        ssim         = metrics["ssim"],
        avg_psnr     = metrics["avg_psnr"],
        avg_ssim     = metrics["avg_ssim"],
        orig_kb      = orig_kb,
        comp_kb      = comp_kb,
        ratio        = orig_kb / max(comp_kb, 1e-9),
        bpp          = bpp(comp_kb, H, W),
        infer_ms     = infer_s * 1000,
        mpx_per_s    = (H * W) / infer_s / 1e6,
        train_time_s = train_time_s,
        avg_epoch_s  = avg_epoch_s,
        epochs       = epochs,
        params_grid  = params_grid,
        params_mlp   = params_mlp,
        params_total = params_grid + params_mlp,
    )


def _decode_blocks(decoder, latents, bh, bw, bs, C):
    #Decode every latent code and tile the resulting blocks into a full image.
    #Returns (reconstructed_image, inference_seconds).
    # Timed decode of all blocks in chunks
    t0 = time.perf_counter()
    with torch.no_grad():
        all_pred = np.concatenate([
            decoder(latents[i:i + 1024]).numpy()
            for i in range(0, len(latents), 1024)
        ])
    infer_s = time.perf_counter() - t0

    # Place each decoded block back at its (row, col) position
    H, W  = bh * bs, bw * bs
    recon = np.zeros((H, W, C), dtype=np.float32)
    for idx, flat in enumerate(all_pred):
        brow, bcol = divmod(idx, bw)
        y0, x0     = brow * bs, bcol * bs
        recon[y0:y0 + bs, x0:x0 + bs, :] = flat.reshape(bs, bs, C)
    return recon, infer_s


# Coordinate (INR) evaluation

def eval_coordinate(material, data_root=DATA_ROOT, out_dir=OUT_DIR, batch_size=8192):
    # Load checkpoint and rebuild the model with the saved config
    path = os.path.join(out_dir, f"{material}_coordinate.pt")
    ck   = torch.load(path, map_location="cpu", weights_only=False)

    model = CoordinateNet(
        out_dim       = ck["channels"],
        grid_levels   = ck["grid_levels"],
        grid_base_res = ck["grid_base_res"],
        grid_max_res  = ck["grid_max_res"],
        grid_feat_dim = ck["grid_feat_dim"],
        hidden_dim    = ck["hidden_dim"],
        num_layers    = ck["num_layers"],
    )
    model.load_state_dict(ck["state"])
    model.eval()

    # Ground-truth material
    size    = ck["size"]
    tex     = load_material_stack(os.path.join(data_root, material), size=size)
    H, W, C = tex.shape

    # Build the full UV grid: one coordinate per output pixel
    us, vs = np.linspace(0, 1, W, dtype=np.float32), np.linspace(0, 1, H, dtype=np.float32)
    uu, vv = np.meshgrid(us, vs)
    coords = torch.from_numpy(np.stack([uu, vv], -1).reshape(-1, 2))

    # Timed inference: query the network over all coordinates in batches
    preds = []
    t0    = time.perf_counter()
    with torch.no_grad():
        for i in range(0, len(coords), batch_size):
            preds.append(model(coords[i:i + batch_size]).numpy())
    infer_s = time.perf_counter() - t0

    recon   = np.concatenate(preds).reshape(H, W, C)
    metrics = compute_metrics(tex, recon)
    save_maps(recon, material, "coord", out_dir)

    pc = model.param_count()
    return _result(
        "coordinate", material, metrics,
        H * W * C / 1024., file_kb(path), H, W, infer_s,
        train_time_s=ck.get("train_time_s", 0.), avg_epoch_s=ck.get("avg_epoch_s", 0.),
        epochs=ck.get("epochs", 0), params_grid=pc["grid"], params_mlp=pc["mlp"],
    )


# Block evaluation (float32 latents)

def eval_block(material, data_root=DATA_ROOT, out_dir=OUT_DIR):
    path = os.path.join(out_dir, f"{material}_block.pt")
    ck   = torch.load(path, map_location="cpu", weights_only=False)

    decoder = BlockDecoder(
        latent_dim   = ck["latent_dim"],
        hidden_dim   = ck["hidden_dim"],
        out_channels = ck["channels"],
        block_size   = ck["block_size"],
    )
    decoder.load_state_dict(ck["decoder_state"])
    decoder.eval()

    latents       = ck["latents"]
    bh, bw, bs, C = ck["bh"], ck["bw"], ck["block_size"], ck["channels"]
    tex           = load_material_stack(os.path.join(data_root, material), size=ck["size"])
    H, W          = bh * bs, bw * bs

    recon, infer_s = _decode_blocks(decoder, latents, bh, bw, bs, C)
    metrics = compute_metrics(tex[:H, :W], recon)
    save_maps(recon, material, "block", out_dir)

    return _result(
        "block", material, metrics,
        H * W * C / 1024., file_kb(path), H, W, infer_s,
        train_time_s=ck.get("train_time_s", 0.), avg_epoch_s=ck.get("avg_epoch_s", 0.),
        epochs=ck.get("epochs", 0),
        params_grid=latents.numel(), params_mlp=decoder.param_count(),
    )


# ── Block evaluation (int8-quantised latents) ────────────────────────────────

def eval_block_quantized(material, data_root=DATA_ROOT, out_dir=OUT_DIR):
    #Same trained block model, but latent codes are quantised to uint8 before
    #decoding. No retraining — this estimates the storage win from quantisation.
    #Estimated file size = float32 decoder + uint8 latents + per-dimension
    #scale & offset (float32). At 512² this roughly quarters the latent table.
    path = os.path.join(out_dir, f"{material}_block.pt")
    ck   = torch.load(path, map_location="cpu", weights_only=False)

    lats_f32 = ck["latents"]   # (num_blocks, latent_dim) float32

    # Per-dimension min-max quantisation to 256 levels, then dequantise for decode
    lat_min = lats_f32.min(dim=0, keepdim=True).values
    lat_max = lats_f32.max(dim=0, keepdim=True).values
    scale   = (lat_max - lat_min).clamp(min=1e-8) / 255.0
    lat_u8  = ((lats_f32 - lat_min) / scale).round().clamp(0, 255).to(torch.uint8)
    lat_deq = lat_u8.float() * scale + lat_min

    decoder = BlockDecoder(
        latent_dim   = ck["latent_dim"],
        hidden_dim   = ck["hidden_dim"],
        out_channels = ck["channels"],
        block_size   = ck["block_size"],
    )
    decoder.load_state_dict(ck["decoder_state"])
    decoder.eval()

    bh, bw, bs, C = ck["bh"], ck["bw"], ck["block_size"], ck["channels"]
    tex           = load_material_stack(os.path.join(data_root, material), size=ck["size"])
    H, W          = bh * bs, bw * bs

    recon, infer_s = _decode_blocks(decoder, lat_deq, bh, bw, bs, C)
    metrics = compute_metrics(tex[:H, :W], recon)
    save_maps(recon, material, "block_q8", out_dir)

    # Estimate the quantised file size from byte counts
    dec_p = decoder.param_count()              # float32 decoder weights
    lat_p = lat_u8.numel()                      # uint8 latents
    sc_p  = scale.numel() + lat_min.numel()     # float32 scale + offset per dim
    est_bytes = dec_p * 4 + lat_p * 1 + sc_p * 4

    return _result(
        "block_int8", material, metrics,
        H * W * C / 1024., est_bytes / 1024., H, W, infer_s,
        train_time_s=ck.get("train_time_s", 0.), avg_epoch_s=ck.get("avg_epoch_s", 0.),
        epochs=ck.get("epochs", 0), params_grid=lat_p, params_mlp=dec_p,
    )


# JPEG baseline

def eval_jpeg(material, data_root=DATA_ROOT, size=EVAL_SIZE, quality=75):
    #Compress each map with JPEG and measure quality + total size.
    tex     = load_material_stack(os.path.join(data_root, material), size=size)
    H, W, C = tex.shape
    slices  = {"diffuse": tex[..., :3], "normal": tex[..., 3:6], "rough": tex[..., 6:7]}

    total_bytes    = 0
    p_dict, s_dict = {}, {}

    t0 = time.perf_counter()
    for name, ch in slices.items():
        # Encode to an in-memory JPEG, then decode back to measure error + size
        arr_u8 = (np.clip(ch[..., 0] if ch.shape[-1] == 1 else ch, 0, 1) * 255).astype(np.uint8)
        buf    = io.BytesIO()
        Image.fromarray(arr_u8).save(buf, format="JPEG", quality=quality)
        total_bytes += len(buf.getvalue())

        buf.seek(0)
        rec = np.asarray(Image.open(buf), dtype=np.float32) / 255.0
        if rec.ndim == 2: rec = rec[..., None]
        ref = arr_u8.astype(np.float32) / 255.0
        if ref.ndim == 2: ref = ref[..., None]

        p_dict[name] = psnr(float(np.mean((ref - rec) ** 2)))
        s_dict[name] = _ssim_channels(ref, rec)
    infer_s = time.perf_counter() - t0

    finite_psnr = [v for v in p_dict.values() if v < float("inf")]
    finite_ssim = [v for v in s_dict.values() if not np.isnan(v)]
    metrics = dict(
        psnr=p_dict, ssim=s_dict,
        avg_psnr=float(np.mean(finite_psnr)) if finite_psnr else float("inf"),
        avg_ssim=float(np.mean(finite_ssim)) if finite_ssim else float("nan"),
    )
    return _result(
        f"jpeg_q{quality}", material, metrics,
        H * W * C / 1024., total_bytes / 1024., H, W, infer_s,
    )


# BC1+BC4 theoretical size

def bc_theoretical(size=EVAL_SIZE):
    #Theoretical hardware-BC size: BC1 (4 bpp) for the two RGB maps and BC4
    #(4 bpp) for roughness — 3 maps at half a byte per texel.
    per_map = size * size // 2          # bytes per map at 4 bpp
    comp_kb = 3 * per_map / 1024.0
    orig_kb = size * size * 7 / 1024.0
    ratio   = orig_kb / comp_kb
    bpp_val = comp_kb * 1024 * 8 / (size * size)
    print(f"\n[BC1+BC4 theoretical @{size}²]")
    print(f"  Compressed : {comp_kb:.1f} KB   Raw: {orig_kb:.1f} KB   "
          f"Ratio: {ratio:.2f}×   bpp: {bpp_val:.2f}")
    return dict(comp_kb=comp_kb, orig_kb=orig_kb, ratio=ratio, bpp=bpp_val)


# Console reporting

def _psnr_bar(v: float, width: int = 14) -> str:
    """Little ASCII bar so PSNR values are scannable in the terminal."""
    if v == float("inf"):
        return "█" * width + "  ∞ dB"
    filled = min(int(v / 50.0 * width), width)   # full bar ≈ 50 dB
    return "█" * filled + "░" * (width - filled) + f"  {v:.2f} dB"


def report(r: dict):
    #Pretty per-method block of output.
    nan = float("nan")
    print(f"\n{'─' * 64}")
    print(f"  {r['method']:<22}  {r['material']}")
    print(f"  Size  : {r['comp_kb']:7.1f} KB / {r['orig_kb']:.1f} KB raw  →  "
          f"{r['ratio']:.2f}×  ({r.get('bpp', 0):.2f} bpp)")
    print(f"  Params: {r['params_total']:,}  "
          f"(grid/latents: {r['params_grid']:,}  |  mlp/dec: {r['params_mlp']:,})")
    if r.get("train_time_s", 0) > 0:
        print(f"  Train : {fmt_time(r['train_time_s'])} total  "
              f"({r['avg_epoch_s']:.2f}s/ep × {r['epochs']} epochs)")
    print(f"  Infer : {r['infer_ms']:.1f} ms  ({r['mpx_per_s']:.2f} Mpx/s)")
    for name in ["diffuse", "normal", "rough"]:
        p = r["psnr"][name]
        s = r.get("ssim", {}).get(name, nan)
        s_str = f"  SSIM {s:.3f}" if not np.isnan(s) else ""
        print(f"  [{name:7s}]  {_psnr_bar(p)}{s_str}")
    ap, as_ = r.get("avg_psnr", 0.), r.get("avg_ssim", nan)
    s_str = f"  avg SSIM {as_:.3f}" if not np.isnan(as_) else ""
    print(f"  {'':9}  Avg PSNR {ap:.2f} dB{s_str}")


def summary_table(results: list, title: str = ""):
    #Compact one-line-per-method comparison table.
    W = 86
    if title:
        print(f"\n{'═' * W}")
        print(f"  {title}")
    print(f"{'═' * W}")
    print(f"{'METHOD':<22} {'MAT':<8} {'BPP':>5} {'RATIO':>6} "
          f"{'AvgPSNR':>8} {'AvgSSIM':>8} {'TRAIN':>8} {'INFER ms':>9}")
    print(f"{'─' * W}")
    for r in results:
        ap, as_ = r.get("avg_psnr", 0.), r.get("avg_ssim", float("nan"))
        pstr = f"{ap:.2f}" if ap < float("inf") else "   ∞  "
        sstr = f"{as_:.3f}" if not np.isnan(as_) else "   —  "
        tstr = fmt_time(r["train_time_s"]) if r.get("train_time_s", 0) > 0 else "   —  "
        print(f"{r['method']:<22} {r['material']:<8} "
              f"{r.get('bpp', 0):>5.2f} {r['ratio']:>6.2f}× "
              f"{pstr:>8} {sstr:>8} {tstr:>8} {r['infer_ms']:>9.1f}")
    print(f"{'═' * W}")


# Standalone entry point

if __name__ == "__main__":
    if not HAS_SKIMAGE:
        print("WARNING: SSIM disabled.  Fix with:  pip install scikit-image\n")

    os.makedirs(OUT_DIR, exist_ok=True)
    results = []

    print("\n── Coordinate (INR) ──────────────────────────────────")
    for mat in MATERIALS:
        r = eval_coordinate(mat); report(r); results.append(r)

    print("\n── Block (float32 latents) ───────────────────────────")
    for mat in MATERIALS:
        r = eval_block(mat); report(r); results.append(r)

    print("\n── Block (int8 quantised latents) ────────────────────")
    for mat in MATERIALS:
        r = eval_block_quantized(mat); report(r); results.append(r)

    print("\n── JPEG q75 baseline ─────────────────────────────────")
    for mat in MATERIALS:
        r = eval_jpeg(mat, size=EVAL_SIZE, quality=75); report(r); results.append(r)

    bc_theoretical(size=EVAL_SIZE)
    summary_table(results)