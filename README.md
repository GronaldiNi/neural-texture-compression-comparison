# Neural Texture Compression

Seminar project for the *Neural Rendering and Graphics* course,
University of Ljubljana, 2025.

Implements and compares two neural compression alternatives to BCn texture
formats across three PBR materials at 256, 512, and 1024 px:

| Method | Compression (512²) | AvgSSIM (stone, 512²) | Decode time |
|---|---|---|---|
| INR (coordinate net) | 4.16× | 0.764 | ~260 ms |
| Block decoder (float32) | 2.80× | 0.866 | ~12 ms |
| Block decoder (int8 latents) | **7.07×** | 0.866 | ~12 ms |
| BC1+BC4 theoretical | 4.67× | — | ≈0 ms (hardware) |

Key finding: the INR's compression ratio scales with the square of resolution
(16.65× at 1024²) but its structural quality degrades; the block method
maintains stable quality across all resolutions.

---

## Repository structure

```
├── dataset.py      # data loading and PyTorch dataset classes
├── models.py       # MultiResGrid, CoordinateNet, BlockDecoder
├── train.py        # training loops for both methods
├── eval.py         # evaluation: PSNR, SSIM, compression ratio, timing
├── sweep.py        # full resolution sweep (256 / 512 / 1024)
├── figures.py      # matplotlib figure generation for the report
├── data/           # textures — download separately (see below)
└── outputs/        # generated checkpoints and reconstructions
```

---

## Requirements

```bash
# GTX 1080 or older Pascal GPU (sm_61) — use this exact version:
pip install torch==2.0.1+cu118 torchvision==0.15.2+cu118 \
    --index-url https://download.pytorch.org/whl/cu118

# Newer GPUs (Ampere / Ada):
pip install torch torchvision

# All other dependencies:
pip install -r requirements.txt
```

Python 3.10+ recommended.

---

## Dataset

Download the following free PBR materials from [Poly Haven](https://polyhaven.com)
and place them under `data/`:

```
data/
├── stone/          # marble_cliff_04  — https://polyhaven.com/a/marble_cliff_04
│   ├── diffuse.png
│   ├── normal_dx.png
│   └── rough.png
├── tiling/         # interior_tiles   — https://polyhaven.com/a/interior_tiles
│   ├── diffuse.png
│   ├── normal_dx.png
│   └── rough.png
└── wood/           # wood_table_001   — https://polyhaven.com/a/wood_table_001
    ├── diffuse.png
    ├── normal_dx.png
    └── rough.png
```

Download the 2k resolution versions and rename the files as above.

---

## Usage

### Train one resolution (default 512²)

```bash
python train.py
# Saves checkpoints to outputs/{material}_coordinate.pt and outputs/{material}_block.pt
```

### Evaluate

```bash
python eval.py
# Prints PSNR, SSIM, ratio, bpp, and timing; saves reconstruction PNGs to outputs/
```
