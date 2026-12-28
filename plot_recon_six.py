"""
Multi-scale reconstruction field comparison: U10 channel only, across s=2/4/8.

Design notes:
- Each figure: rows = scale (s=2 / s=4 / s=8), columns = model
  (reconstruction field: LR input | bilinear | IFactFormer | CNN | FNO | GT;
   error field: bilinear | IFactFormer | CNN | FNO).
- The three architectures at the same scale share the same test sample.
- Reconstruction field: unified color scale across scales ([2%, 98%] percentiles of the
  GT U10 field over all scales) with a single shared colorbar, so the s=2/4/8 rows are
  directly comparable.
- Error field: unified vmax across scales (95th percentile of the absolute model errors
  over all scales, excluding bilinear; bilinear excess saturates) with a single shared
  colorbar, so the s=2/4/8 rows are directly comparable (scales with smaller error appear
  overall fainter).
  By default it plots the absolute value |prediction - target| (grayscale gray_r,
  white = zero error -> black = large error); pass --error-mode signed to switch to the
  signed error (prediction - target) with the diverging RdBu_r colormap
  (blue = underestimate / white = zero / red = overestimate).
- Inference pipeline is identical to compare_architectures.py (6D input + bilinear baseline + residual add).

Usage (GPU server):
  python plot_recon_six.py $ZARR \
    --ckpt "ifformer_s2=results/atmospair_ifformer_s2_d64_3/checkpoint_best.pth" \
    --ckpt "cnn_s2=results/atmospair_cnn_s2_d64_0/checkpoint_best.pth" \
    --ckpt "fno_s2=results/atmospair_fno_s2_d64_3/checkpoint_best.pth" \
    --ckpt "ifformer_s4=results/atmospair_ifformer_s4_d64_5/checkpoint_best.pth" \
    --ckpt "cnn_s4=results/atmospair_cnn_s4_d64_1/checkpoint_best.pth" \
    --ckpt "fno_s4=results/atmospair_fno_s4_d64_0/checkpoint_best.pth" \
    --ckpt "ifformer_s8=results/atmospair_ifformer_s8_d64_0/checkpoint_best.pth" \
    --ckpt "cnn_s8=results/atmospair_cnn_s8_d64_0/checkpoint_best.pth" \
    --ckpt "fno_s8=results/atmospair_fno_s8_d64_0/checkpoint_best.pth" \
    --out results/recon_six --samples 0 1

Outputs:
  results/recon_six/recon_multiscale_sample{idx}.png            (reconstruction field)
  results/recon_six/recon_err_abs_multiscale_sample{idx}.png    (error field, absolute, default)
  results/recon_six/recon_err_signed_multiscale_sample{idx}.png (error field, signed, --error-mode signed)
"""

import os
import argparse

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import zoom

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
    # 3.6+ supports a font fallback list: Latin/digits use Times New Roman first,
    # CJK glyphs fall back to the serif fonts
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


# ======================================================================
# Sample inference
# ======================================================================

def collect_samples(arch_models, test_loader, upscale, sample_indices):
    """Forward-pass the test samples at the given indices. Returns {idx: {'lr','bilinear','gt','pred'}}."""
    want = sorted(sample_indices)
    out = {}
    device = next(arch_models[ARCH_ORDER[0]].parameters()).device
    n = 0
    with torch.no_grad():
        for x, y, pos_lst in test_loader:
            if n > want[-1]:
                break
            x_model = x.unsqueeze(1).unsqueeze(4).to(device)
            pos_lst = [p.to(device) for p in pos_lst]
            preds = {a: m(x_model, pos_lst).cpu().numpy()
                     for a, m in arch_models.items()}
            x_np, y_np = x.numpy(), y.numpy()
            for b in range(x.shape[0]):
                if n in want:
                    bil = zoom(x_np[b], (upscale, upscale, 1), order=1)
                    gt = bil + y_np[b]
                    out[n] = {
                        'lr': x_np[b],
                        'bilinear': bil,
                        'gt': gt,
                        'pred': {a: bil + preds[a][b] for a in arch_models},
                    }
                n += 1
            if n > want[-1]:
                break
    missing = [i for i in want if i not in out]
    if missing:
        raise RuntimeError(f"Test set too small: missing indices {missing}")
    return out


# ======================================================================
# Plotting
# ======================================================================

def _style_cax(cax):
    """Uniform tick-label font size on the standalone colorbar axis."""
    for t in cax.get_yticklabels():
        t.set_fontsize(_FS)
    cax.tick_params(width=_AUX_LW)


def plot_multiscale_recon(data_by_scale, sample_idx, save_path):
    """Reconstruction field (U10 only): rows = scale (s=2/4/8),
    columns = LR input | bilinear | IFactFormer | CNN | FNO | GT.

    Unified color scale across scales: [2%, 98%] percentiles of the GT U10 field
    over all scales, with a single shared colorbar.
    """
    scales = sorted(data_by_scale.keys())
    col_names = ['LR input', 'Bilinear', 'IFactFormer', 'CNN', 'FNO', 'High-resolution GT']

    # Unified color scale (based on GT targets, across scales)
    all_gt = np.concatenate([data_by_scale[s]['gt'][..., U10_IDX].ravel()
                             for s in scales])
    vmin, vmax = np.percentile(all_gt, [2.0, 98.0])

    fig, axes = plt.subplots(len(scales), 6, figsize=(_CM(16), _CM(8.4)))
    for r, s in enumerate(scales):
        d = data_by_scale[s]
        panels = [d['lr'][..., U10_IDX], d['bilinear'][..., U10_IDX],
                  d['pred']['ifformer'][..., U10_IDX],
                  d['pred']['cnn'][..., U10_IDX],
                  d['pred']['fno'][..., U10_IDX],
                  d['gt'][..., U10_IDX]]
        for j, p in enumerate(panels):
            ax = axes[r, j]
            im = ax.imshow(p, cmap='RdBu_r', origin='lower', aspect='equal',
                           vmin=vmin, vmax=vmax,
                           interpolation='nearest' if j == 0 else 'bilinear')
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(col_names[j], fontsize=_FS)
            if j == 0:
                ax.set_ylabel(f's={s}', fontsize=_FS)
    fig.suptitle(f'Reconstruction field (U10, s=2/4/8, test sample {sample_idx})', fontsize=9)
    fig.tight_layout(rect=[0, 0, 0.92, 0.95])  # leave colorbar space on the right
    cax = fig.add_axes([0.935, 0.12, 0.012, 0.72])
    cb = fig.colorbar(im, cax=cax)
    cb.ax.tick_params(labelsize=_FS, width=_AUX_LW)
    fig.savefig(save_path, dpi=_DPI)
    plt.close(fig)
    print(f"  Saved: {save_path}")


def plot_multiscale_error(data_by_scale, sample_idx, save_path, mode='absolute'):
    """Error field (U10 only): rows = scale, columns = bilinear | IFactFormer | CNN | FNO.

    mode='absolute': plots |prediction - target| with grayscale gray_r (white = zero error
                     -> black = large error), vmin=0 (default).
    mode='signed':   plots prediction - target with RdBu_r (blue = underestimate -> white = zero
                     -> red = overestimate), symmetric vmin/vmax.
    Unified vmax across scales (95th percentile of the absolute model errors over all scales,
    excluding bilinear), with a single shared colorbar, so the s=2/4/8 rows are directly
    comparable (scales with smaller error appear overall fainter).
    """
    scales = sorted(data_by_scale.keys())
    col_names = ['Bilinear', 'IFactFormer', 'CNN', 'FNO']

    # absolute: white (zero error) -> black (large error); signed: blue (under) -> white (zero) -> red (over)
    cmap = 'gray_r' if mode == 'absolute' else 'RdBu_r'

    # Unified vmax across scales: 95th percentile of the absolute model errors (excluding bilinear)
    all_model_err = np.concatenate([
        np.abs(data_by_scale[s]['pred'][a][..., U10_IDX]
               - data_by_scale[s]['gt'][..., U10_IDX]).ravel()
        for s in scales for a in ARCH_ORDER])
    vmax = max(float(np.percentile(all_model_err, 95)), 1e-4)

    fig, axes = plt.subplots(len(scales), 4, figsize=(_CM(16), _CM(11.8)))
    im = None
    for r, s in enumerate(scales):
        d = data_by_scale[s]
        errs = [d['bilinear'] - d['gt'],
                d['pred']['ifformer'] - d['gt'],
                d['pred']['cnn'] - d['gt'],
                d['pred']['fno'] - d['gt']]
        for j, e in enumerate(errs):
            ax = axes[r, j]
            field = np.abs(e[..., U10_IDX]) if mode == 'absolute' else e[..., U10_IDX]
            vmin = 0.0 if mode == 'absolute' else -vmax
            im = ax.imshow(field, cmap=cmap, origin='lower',
                           aspect='equal', vmin=vmin, vmax=vmax,
                           interpolation='bilinear')
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(col_names[j], fontsize=_FS)
            if j == 0:
                ax.set_ylabel(f's={s}', fontsize=_FS)

    if mode == 'absolute':
        title = f'Reconstruction error field (U10, |prediction - target|, s=2/4/8, test sample {sample_idx})'
    else:
        title = f'Reconstruction error field (U10, prediction - target, s=2/4/8, test sample {sample_idx})'
    fig.suptitle(title, fontsize=9)
    fig.tight_layout(rect=[0, 0, 0.92, 0.95])  # leave shared-colorbar space on the right
    cax = fig.add_axes([0.935, 0.12, 0.012, 0.72])
    cb = fig.colorbar(im, cax=cax)
    cb.ax.tick_params(labelsize=_FS, width=_AUX_LW)
    fig.savefig(save_path, dpi=_DPI)
    plt.close(fig)
    print(f"  Saved: {save_path}")


# ======================================================================
# Main pipeline
# ======================================================================

def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('zarr_path', help='Path to atmospair.zarr')
    p.add_argument('--ckpt', action='append', required=True,
                   metavar='LABEL=PATH', help='checkpoint (repeatable, e.g. ifformer_s2=path)')
    p.add_argument('--samples', type=int, nargs='+', default=[0],
                   help='Test sample indices to plot (default 0)')
    p.add_argument('--error-mode', choices=['absolute', 'signed'],
                   default='absolute',
                   help='Error-field mode: absolute=|prediction-target| (default, emphasizes magnitude) / '
                        'signed=prediction-target (distinguishes over-/under-estimate)')
    p.add_argument('--out', default='results/recon_six', help='Output directory')
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ---- Load models grouped by upscale (architecture read from checkpoint) ----
    models = {}   # upscale -> {arch: model}
    for spec in args.ckpt:
        label, path = spec.split('=', 1)
        model, cfg, mtype = load_model_from_checkpoint(path, device)
        up = cfg.upscale
        if mtype in models.setdefault(up, {}):
            print(f"  Warning: multiple checkpoints for {mtype} at s={up}; keeping {label}")
        models[up][mtype] = model
        print(f"  [{label}] type={mtype} upscale={up} params loaded")
    for up, am in models.items():
        miss = [a for a in ARCH_ORDER if a not in am]
        if miss:
            raise RuntimeError(f"s={up} missing architecture(s): {miss}")

    # ---- Collect data for all scales first (unified cross-scale color scale needs all data) ----
    all_data = {idx: {} for idx in args.samples}   # idx -> {scale: data}
    for up, arch_models in sorted(models.items()):
        print(f"\n=== s={up}: loading test data ===")
        _, _, test_loader, _ = create_atmospair_dataloaders(
            zarr_path=args.zarr_path,
            channel_indices=[0, 1, 2, 31],
            sub_factor=up, patch_size_lr=64 // up,
            stride_lr=16 // (up // 2),
            residual_learning=True, batch_size=16,
            num_workers=2, cache_dir="./cache")
        print(f"  test={len(test_loader.dataset):,} samples, "
              f"plotting indices {args.samples}")
        data = collect_samples(arch_models, test_loader, up, args.samples)
        for idx in args.samples:
            all_data[idx][up] = data[idx]

    # ---- One set of cross-scale figures per sample (reconstruction + error) ----
    for idx in args.samples:
        plot_multiscale_recon(
            all_data[idx], idx,
            os.path.join(args.out, f"recon_multiscale_sample{idx}.png"))
        suffix = 'abs' if args.error_mode == 'absolute' else 'signed'
        plot_multiscale_error(
            all_data[idx], idx,
            os.path.join(args.out, f"recon_err_{suffix}_multiscale_sample{idx}.png"),
            mode=args.error_mode)

    print(f"\nDone. Figures in {args.out}/")


if __name__ == '__main__':
    main()
