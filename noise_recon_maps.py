"""
Noise-robust reconstruction field maps (U10 channel only): one figure per model,
rows = scale s, columns = noise strength sigma.

Design notes:
- Each figure shows only the reconstruction field (bilinear(noisy LR) + residual);
  no error field / GT / bilinear reference.
- Rows = scale (s=2/4/8, auto-grouped by the upscale read from --ckpt), columns = noise strength sigma.
- The three architectures share a random seed for a given (noise type, sigma)
  -> they see the identical noise realization, so differences come purely from the architecture.
- Unified color scale: the [2%, 98%] percentiles of the GT U10 field across all scales are used
  as the global vmin/vmax; all three models share the same color scale so that models / scales /
  sigma levels can be compared directly.
- Inference pipeline is identical to noise_robustness.py (6D input + bilinear baseline + residual add).

Usage (GPU server):
  python noise_recon_maps.py $ZARR \
    --ckpt "ifformer_s2=results/atmospair_ifformer_s2_d64_3/checkpoint_best.pth" \
    --ckpt "cnn_s2=results/atmospair_cnn_s2_d64_0/checkpoint_best.pth" \
    --ckpt "fno_s2=results/atmospair_fno_s2_d64_3/checkpoint_best.pth" \
    --ckpt "ifformer_s4=results/atmospair_ifformer_s4_d64_5/checkpoint_best.pth" \
    --ckpt "cnn_s4=results/atmospair_cnn_s4_d64_1/checkpoint_best.pth" \
    --ckpt "fno_s4=results/atmospair_fno_s4_d64_0/checkpoint_best.pth" \
    --ckpt "ifformer_s8=results/atmospair_ifformer_s8_d64_0/checkpoint_best.pth" \
    --ckpt "cnn_s8=results/atmospair_cnn_s8_d64_0/checkpoint_best.pth" \
    --ckpt "fno_s8=results/atmospair_fno_s8_d64_0/checkpoint_best.pth" \
    --out results/noise_recon --samples 0 --noise-type white

Outputs: 
  results/noise_recon/noise_recon_{arch}_{noise-type}_sample{idx}.png
"""

import os
import argparse

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import zoom, gaussian_filter

# ============ Figure typesetting ============
# Serif font for text with Times New Roman for Latin/digits; 8pt figure text;
# 0.75pt main lines, 0.5pt auxiliary lines.
from matplotlib import font_manager as _fm
_FONT_CANDIDATES = ['Times New Roman', 'SimSun', 'Noto Serif CJK SC',
                    'AR PL UMing CN', 'Source Han Serif SC', 'DejaVu Serif']
_installed = {f.name for f in _fm.fontManager.ttflist}
_fonts = [c for c in _FONT_CANDIDATES if c in _installed] or ['DejaVu Sans']
_mpl_minor = int(matplotlib.__version__.split('.')[1])
if _mpl_minor >= 6:
    matplotlib.rcParams['font.family'] = _fonts
else:
    matplotlib.rcParams['font.family'] = 'serif'
    matplotlib.rcParams['font.serif'] = _fonts
matplotlib.rcParams['axes.unicode_minus'] = False
matplotlib.rcParams['mathtext.fontset'] = 'stix'

_FS = 8          # in-figure font size (pt)
_MAIN_LW = 0.75  # main line width (pt)
_AUX_LW = 0.5    # auxiliary line width (pt)
_DPI = 300       # export resolution
_CM = lambda v: v / 2.54  # cm -> inch

from atmospair_data_loader import create_atmospair_dataloaders
from libs.model_baselines import load_model_from_checkpoint

N_CH = 4
CHANNEL_NAMES = ['T2', 'U10', 'V10', 'Z']
U10_IDX = 1      # only plot U10 (zonal wind, the most representative/comparable channel)

ARCH_ORDER = ['ifformer', 'cnn', 'fno']
ARCH_CN = {'ifformer': 'IFactFormer', 'cnn': 'CNN', 'fno': 'FNO'}

NOISE_TYPES = ['white', 'lowfreq']
NOISE_CN = {'white': 'Gaussian white noise', 'lowfreq': 'Low-frequency noise'}
SIGMAS = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5]   # relative std (normalized space, 1 sigma = 1 std)


# ======================================================================
# Noise generation (kept identical to noise_robustness.py for consistent behavior)
# ======================================================================

def make_lowfreq_noise(shape, sigma_amp, smooth):
    """Low-frequency noise: white noise Gaussian-smoothed (keeping only large scales),
    then normalized to the target std."""
    noise = np.random.randn(*shape).astype(np.float32)
    for b in range(shape[0]):
        for c in range(shape[3]):
            noise[b, :, :, c] = gaussian_filter(noise[b, :, :, c], sigma=smooth)
    std = float(noise.std())
    return (noise / (std + 1e-8) * sigma_amp).astype(np.float32)


def add_noise(x_np, sigma, noise_type, smooth):
    """Inject noise into an LR patch. x_np: (B, ps, ps, C)."""
    if sigma == 0:
        return x_np
    if noise_type == 'white':
        noise = np.random.randn(*x_np.shape).astype(np.float32) * sigma
    elif noise_type == 'lowfreq':
        noise = make_lowfreq_noise(x_np.shape, sigma, smooth)
    else:
        raise ValueError(f"unknown noise_type={noise_type}")
    return x_np + noise


# ======================================================================
# Sample inference (noisy path)
# ======================================================================

def collect_noisy(arch_models, test_loader, upscale, sample_idx, sigmas,
                  noise_type, smooth=1.0):
    """For a given test sample, inject noise at each sigma and run forward.

    Returns {sigma: {'gt': ..., 'pred': {arch: ...}}}.
    Seed rule aligned with noise_robustness.py: seed = 1000 + nt_idx*100 + si,
    so the three architectures see the identical noise realization for a given
    (noise type, sigma).
    """
    nt_idx = NOISE_TYPES.index(noise_type)
    device = next(arch_models[ARCH_ORDER[0]].parameters()).device
    out = {sigma: None for sigma in sigmas}
    n = 0
    with torch.no_grad():
        for x, y, pos_lst in test_loader:
            if n > sample_idx:
                break
            x_np = x.numpy()
            y_np = y.numpy()
            pos_lst = [p.to(device) for p in pos_lst]

            # Check whether this batch contains the target sample (only then do the noisy forward)
            hit = n <= sample_idx < n + x.shape[0]

            # Clean path (for GT and color-scale reference)
            bilinear_clean = zoom(x_np, (1, upscale, upscale, 1), order=1)
            gt_all = bilinear_clean + y_np  # (B, 64, 64, C)

            if hit:
                b = sample_idx - n
                for si, sigma in enumerate(sigmas):
                    np.random.seed(1000 + nt_idx * 100 + si)
                    x_noisy = add_noise(x_np, sigma, noise_type, smooth)
                    x_model = torch.from_numpy(x_noisy).unsqueeze(1).unsqueeze(4).to(device)
                    preds = {a: m(x_model, pos_lst).cpu().numpy()
                             for a, m in arch_models.items()}
                    bilinear_noisy = zoom(x_noisy, (1, upscale, upscale, 1), order=1)
                    out[sigma] = {
                        'gt': gt_all[b],
                        'pred': {a: bilinear_noisy[b] + preds[a][b]
                                 for a in arch_models},
                    }
                break  # target sample acquired
            n += x.shape[0]

    if any(v is None for v in out.values()):
        raise RuntimeError(f"Test set too small: missing sample index {sample_idx}")
    return out


# ======================================================================
# Main pipeline
# ======================================================================

def main():
    p = argparse.ArgumentParser(description="Noise-robust reconstruction field maps (one per model, rows=s, cols=sigma)")
    p.add_argument('zarr_path', help='Path to atmospair.zarr')
    p.add_argument('--ckpt', action='append', required=True,
                   metavar='LABEL=PATH', help='checkpoint (repeatable, e.g. ifformer_s2=path)')
    p.add_argument('--samples', type=int, nargs='+', default=[0],
                   help='Test sample indices to plot (default 0)')
    p.add_argument('--sigmas', type=float, nargs='+', default=SIGMAS,
                   help='Noise strength list (default 0,0.05,0.1,0.2,0.3,0.5)')
    p.add_argument('--noise-type', default='white', choices=['white', 'lowfreq'],
                   help='Noise type (default white)')
    p.add_argument('--out', default='results/noise_recon', help='Output directory')
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}  noise_type={args.noise_type}  sigmas={args.sigmas}")

    # ---- Load models grouped by upscale ----
    models = {}   # upscale -> {arch: model}
    for spec in args.ckpt:
        label, path = spec.split('=', 1)
        model, cfg, mtype = load_model_from_checkpoint(path, device)
        up = cfg.upscale
        if mtype in models.setdefault(up, {}):
            print(f"  Warning: multiple checkpoints for {mtype} at s={up}; keeping {label}")
        models[up][mtype] = model
        print(f"  [{label}] type={mtype} upscale={up}")
    for up, am in models.items():
        miss = [a for a in ARCH_ORDER if a not in am]
        if miss:
            raise RuntimeError(f"s={up} missing architecture(s): {miss}")

    # ---- Collect noisy reconstruction data per scale ----
    all_data = {idx: {} for idx in args.samples}   # idx -> {scale: {sigma: data}}
    for up, arch_models in sorted(models.items()):
        print(f"\n=== s={up}: loading test data ===")
        _, _, test_loader, _ = create_atmospair_dataloaders(
            zarr_path=args.zarr_path,
            channel_indices=[0, 1, 2, 31],
            sub_factor=up, patch_size_lr=64 // up,
            stride_lr=16 // (up // 2),
            residual_learning=True, batch_size=16,
            num_workers=2, cache_dir="./cache")
        print(f"  test={len(test_loader.dataset):,} samples, plotting indices {args.samples}")
        for idx in args.samples:
            all_data[idx][up] = collect_noisy(
                arch_models, test_loader, up, idx, args.sigmas, args.noise_type)

    # ---- One figure per model (rows=s, cols=sigma, shared color scale) ----
    for idx in args.samples:
        # Each figure shows only one model's reconstruction field, so re-render per model
        for arch in ARCH_ORDER:
            _plot_one_arch(all_data[idx], arch, args.sigmas, idx,
                           args.noise_type, args.out)


def _plot_one_arch(data_by_scale, arch, sigmas, sample_idx, noise_type, out_dir):
    """Draw a rows=s x cols=sigma reconstruction-field map for a single model;
    the three figures share the same color scale."""
    scales = sorted(data_by_scale.keys())
    n_rows, n_cols = len(scales), len(sigmas)

    # Unified color scale: [2%, 98%] percentiles of the GT U10 field across all scales
    # (model-independent, shared by all three figures)
    all_gt = np.concatenate([data_by_scale[s][0.0]['gt'][..., U10_IDX].ravel()
                             for s in scales])
    vmin, vmax = np.percentile(all_gt, [2.0, 98.0])

    content_w = _CM(16) * 0.90
    cell_w = content_w / n_cols
    fig_h = cell_w * n_rows * 1.25 + 0.6
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(_CM(16), fig_h),
                             squeeze=False)

    im = None
    for r, s in enumerate(scales):
        d = data_by_scale[s]
        for c, sigma in enumerate(sigmas):
            ax = axes[r, c]
            p = np.nan_to_num(d[sigma]['pred'][arch][..., U10_IDX])
            im = ax.imshow(p, cmap='RdBu_r', origin='lower', aspect='equal',
                           vmin=vmin, vmax=vmax, interpolation='bilinear')
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(f'sigma={sigma:g}', fontsize=_FS)
            if c == 0:
                ax.set_ylabel(f's={s}', fontsize=_FS)

    fig.suptitle(f'{ARCH_CN[arch]} noise-robust reconstruction (U10, {NOISE_CN[noise_type]}, '
                 f'test sample {sample_idx})', fontsize=9)
    fig.tight_layout(rect=[0, 0, 0.90, 0.96])
    cax = fig.add_axes([0.915, 0.12, 0.012, 0.72])
    cb = fig.colorbar(im, cax=cax)
    cb.ax.tick_params(labelsize=_FS, width=_AUX_LW)
    cb.set_label('U10 (normalized space)', fontsize=_FS)
    path = os.path.join(out_dir, f'noise_recon_{arch}_{noise_type}_sample{sample_idx}.png')
    fig.savefig(path, dpi=_DPI)
    plt.close(fig)
    print(f"  Saved: {path}")


if __name__ == '__main__':
    main()
