"""
noise_robustness.py — Noise robustness comparison across three architectures.

On checkpoints trained on clean data, inject noise into the LR input, scan the
noise strength sigma, and evaluate how reconstruction error (L1 / PSNR / SSIM)
degrades as a function of sigma.

Noise types:
  1. white   Gaussian white noise — uniform perturbation across all frequencies
             (observation / sensor random error)
  2. lowfreq Low-frequency noise — white noise smoothed at large scales, keeping
             only the low frequencies (systematic bias / model error); its std is
             normalized to match white noise, so only the spectral distribution differs

Key design:
  - Noise is injected into the LR input (in normalized space); the HR target stays clean
  - The bilinear baseline uses the noisy LR (in reality bilinear also starts from noisy
    observations) -> end-to-end robustness
  - The three architectures use the same random seed for a given (noise type, sigma)
    -> they see the identical noise realization, so differences come purely from the architecture

Outputs:
  noise_curve_grid.png    — multi-scale robustness curves (rows = noise type, columns = scale, shared y-axis)
  noise_robustness.json   — full data (L1/PSNR/SSIM per sigma)

Usage (pass all 9 checkpoints for s=2/4/8 at once; auto-grouped by upscale):
  python noise_robustness.py --zarr $ZARR \
      --ckpt "ifformer_s2=results/atmospair_ifformer_s2_d64_3/checkpoint_best.pth" \
      --ckpt "cnn_s2=results/atmospair_cnn_s2_d64_0/checkpoint_best.pth" \
      --ckpt "fno_s2=results/atmospair_fno_s2_d64_3/checkpoint_best.pth" \
      --ckpt "ifformer_s4=results/atmospair_ifformer_s4_d64_5/checkpoint_best.pth" \
      --ckpt "cnn_s4=results/atmospair_cnn_s4_d64_1/checkpoint_best.pth" \
      --ckpt "fno_s4=results/atmospair_fno_s4_d64_0/checkpoint_best.pth" \
      --ckpt "ifformer_s8=results/atmospair_ifformer_s8_d64_0/checkpoint_best.pth" \
      --ckpt "cnn_s8=results/atmospair_cnn_s8_d64_0/checkpoint_best.pth" \
      --ckpt "fno_s8=results/atmospair_fno_s8_d64_0/checkpoint_best.pth" \
      --out results/noise_robustness --samples 1000
"""

import os, sys, argparse, json
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
# Figure style: serif font for text with Times New Roman for Latin/digits; 8pt.
plt.rcParams['font.family'] = ['Times New Roman', 'SimSun', 'Noto Serif CJK SC', 'Noto Sans CJK SC', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['font.size'] = 8
plt.rcParams['axes.titlesize'] = 8
plt.rcParams['axes.labelsize'] = 8
plt.rcParams['xtick.labelsize'] = 8
plt.rcParams['ytick.labelsize'] = 8
plt.rcParams['legend.fontsize'] = 8
plt.rcParams['axes.linewidth'] = 0.75          # axis frame = 0.75pt main line
plt.rcParams['xtick.major.width'] = 0.5
plt.rcParams['ytick.major.width'] = 0.5
from scipy.ndimage import zoom, gaussian_filter

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from atmospair_data_loader import create_atmospair_dataloaders
from libs.model_baselines import load_model_from_checkpoint
from compare_architectures import (compute_psnr, compute_ssim, compute_data_range,
                                   CHANNEL_NAMES, N_CH)

ARCH_ORDER = ['ifformer', 'cnn', 'fno']
ARCH_CN = {'ifformer': 'IFactFormer', 'cnn': 'CNN', 'fno': 'FNO'}
# Unified color scheme across the whole paper: IFactFormer=blue / CNN=red / FNO=green
ARCH_COLOR = {'ifformer': '#1F77B4', 'cnn': '#D62728', 'fno': '#2CA02C'}
NOISE_TYPES = ['white', 'lowfreq']
NOISE_CN = {'white': 'Gaussian white noise', 'lowfreq': 'Low-frequency noise'}
SIGMAS = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5]   # relative std (normalized space, 1 sigma = 1 std)

# ---- Figure typesetting ----
MAIN_LW = 0.75   # main lines (curves / axes / frames)
AUX_LW  = 0.5    # auxiliary lines (grid)
DPI = 300
def _cm(w_cm):
    return w_cm / 2.54


# ======================================================================
# Noise generation
# ======================================================================

def make_lowfreq_noise(shape, sigma_amp, smooth):
    """Low-frequency noise: white noise Gaussian-smoothed (keeping only large scales),
    then normalized to the target std.

    Normalization is key — it guarantees the low-frequency noise has the same total
    energy (std) as white noise, differing only in spectral distribution; otherwise
    the low-pass filter would reduce the energy and bias the comparison.
    """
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
# Noisy evaluation
# ======================================================================

def evaluate_noisy(model, loader, upscale, data_range, sigma, noise_type,
                   num_samples, device, seed):
    """Evaluate on noisy LR, returning (mean_L1, mean_PSNR, mean_SSIM).

    seed guarantees the three architectures see the same noise realization
    for a given (noise type, sigma).
    """
    np.random.seed(seed)
    l1_sum = 0.0
    psnr_sum = 0.0
    ssim_sum = 0.0
    n = 0

    with torch.no_grad():
        for x, y, pos_lst in loader:
            if n >= num_samples:
                break
            x_np = x.numpy()                       # clean LR
            y_np = y.numpy()                       # residual target (based on clean LR)
            ps = x_np.shape[1]
            # Low-frequency noise: mild low-pass (sigma=1) filters the highest frequencies;
            # energy stays concentrated in the low modes that FNO retains. This corresponds
            # semantically to FNO's truncation (s=2 keeps modes <= 12, s=8 keeps modes <= 4).
            smooth = 1.0
            x_noisy = add_noise(x_np, sigma, noise_type, smooth)

            x_model = torch.from_numpy(x_noisy).unsqueeze(1).unsqueeze(4).to(device)
            pos_lst = [p.to(device) for p in pos_lst]
            pred = model(x_model, pos_lst).cpu().numpy()   # residual

            for b in range(x.shape[0]):
                if n >= num_samples:
                    break
                bilinear_clean = zoom(x_np[b], (upscale, upscale, 1), order=1)
                bilinear_noisy = zoom(x_noisy[b], (upscale, upscale, 1), order=1)
                hr_pred = bilinear_noisy + pred[b]          # reconstruction via the noisy path
                hr_gt = bilinear_clean + y_np[b]            # clean HR target
                for c in range(N_CH):
                    d = hr_pred[..., c] - hr_gt[..., c]
                    l1_sum += float(np.abs(d).mean())
                    mse = float((d ** 2).mean())
                    psnr_sum += compute_psnr(mse, data_range[c])
                    ssim_sum += compute_ssim(hr_pred[..., c], hr_gt[..., c], data_range[c])
                n += 1

    return l1_sum / (n * N_CH), psnr_sum / (n * N_CH), ssim_sum / (n * N_CH)


# ======================================================================
# Plotting
# ======================================================================

def plot_noise_grid(results, out_dir):
    """Multi-scale grid: rows = noise type (white / low-frequency), columns = downsampling
    factor s, shared y-axis. results: {(noise_type, arch, up): [(sigma, L1, PSNR, SSIM), ...]}
    """
    scales = sorted({up for (_, _, up) in results.keys()})
    n_rows, n_cols = len(NOISE_TYPES), len(scales)

    # Unified y-axis: max L1 across all scales/architectures/noise types, rounded up to 0.05, always starting at 0
    all_l1 = [p[1] for pts in results.values() for p in pts]
    vmax = float(np.ceil(max(all_l1) * 20) / 20)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(_cm(16), _cm(8.6)),
                             sharex=True, sharey=True, squeeze=False)

    for r, nt in enumerate(NOISE_TYPES):
        for c, up in enumerate(scales):
            ax = axes[r, c]
            for arch in ARCH_ORDER:
                pts = results[(nt, arch, up)]
                xs = [p[0] for p in pts]
                ys = [p[1] for p in pts]
                ax.plot(xs, ys, marker='o', markersize=3.0, markeredgewidth=0,
                        lw=MAIN_LW, color=ARCH_COLOR[arch], label=ARCH_CN[arch])
            ax.set_ylim(0, vmax)
            ax.set_xlim(0, SIGMAS[-1])
            ax.grid(True, lw=AUX_LW, linestyle=':', alpha=0.6)
            ax.tick_params(width=AUX_LW)
            for sp in ax.spines.values():
                sp.set_linewidth(MAIN_LW)
            if r == 0:
                ax.set_title(f's={up}', fontsize=8, pad=3)
            if c == 0:
                ax.set_ylabel(f'{NOISE_CN[nt]}\nL1', fontsize=8)

    # Bottom x-axis label (last row only)
    for c in range(n_cols):
        axes[-1, c].set_xlabel('Noise strength sigma (relative std)', fontsize=8)

    # Shared legend (top center)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=3, frameon=False,
               handlelength=1.8, handletextpad=0.4, columnspacing=0.8,
               bbox_to_anchor=(0.5, 1.02))

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(out_dir, 'noise_curve_grid.png'), dpi=DPI,
                pad_inches=0.02)
    plt.close(fig)
    print(f"  Saved: noise_curve_grid.png (shared y-axis 0~{vmax})")


# ======================================================================
# Main pipeline
# ======================================================================

def main():
    p = argparse.ArgumentParser(description="Noise robustness comparison across three architectures")
    p.add_argument('--zarr', required=True, help='Path to the AtmospAIr zarr')
    p.add_argument('--ckpt', action='append', required=True, metavar='LABEL=PATH',
                   help='checkpoint (repeatable; auto-grouped by upscale)')
    p.add_argument('--out', default='results/noise_robustness')
    p.add_argument('--samples', type=int, default=1000, help='Number of evaluation samples')
    p.add_argument('--sigmas', type=float, nargs='+', default=SIGMAS,
                   help='Noise strength list (default 0,0.05,0.1,0.2,0.3,0.5)')
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # ---- Load models grouped by upscale ----
    models = {}   # upscale -> {arch: model}
    for spec in args.ckpt:
        label, path = spec.split('=', 1)
        model, cfg, mtype = load_model_from_checkpoint(path, device)
        up = cfg.upscale
        models.setdefault(up, {})[mtype] = model
        print(f"  [{label}] type={mtype} upscale={up}")
    for up, am in models.items():
        miss = [a for a in ARCH_ORDER if a not in am]
        if miss:
            raise RuntimeError(f"s={up} missing architecture(s): {miss}")

    # ---- Evaluate per scale ----
    results = {}   # (noise_type, arch, up) -> [(sigma, L1, PSNR, SSIM), ...]
    for up, arch_models in sorted(models.items()):
        print(f"\n=== s={up} ===")
        _, _, test_loader, _ = create_atmospair_dataloaders(
            zarr_path=args.zarr, channel_indices=[0, 1, 2, 31],
            sub_factor=up, patch_size_lr=64 // up, stride_lr=16 // (up // 2),
            residual_learning=True, batch_size=16,
            num_workers=2, cache_dir='./cache')
        data_range = compute_data_range(test_loader, up, args.samples)
        print(f"  data_range = {[f'{r:.2f}' for r in data_range]}")

        for arch in ARCH_ORDER:
            model = arch_models[arch]
            for nt_idx, noise_type in enumerate(NOISE_TYPES):
                pts = []
                for si, sigma in enumerate(args.sigmas):
                    # Same (type, sigma) shares a seed, so all three architectures see identical noise
                    seed = 1000 + nt_idx * 100 + si
                    l1, psnr, ssim = evaluate_noisy(
                        model, test_loader, up, data_range, sigma, noise_type,
                        args.samples, device, seed)
                    pts.append((sigma, l1, psnr, ssim))
                    print(f"  [{arch:8s}][{noise_type:7s}] sigma={sigma:.2f}: "
                          f"L1={l1:.4f} PSNR={psnr:.2f} SSIM={ssim:.4f}")
                results[(noise_type, arch, up)] = pts

    # ---- Plot (multi-scale grid, shared y-axis) ----
    print(f"\nPlotting...")
    plot_noise_grid(results, args.out)

    # ---- Save json ----
    json_data = {}
    for (nt, arch, up), pts in results.items():
        json_data[f'{arch}_s{up}_{nt}'] = [
            {'sigma': s, 'L1': l1, 'PSNR': psnr, 'SSIM': ssim}
            for s, l1, psnr, ssim in pts
        ]
    with open(os.path.join(args.out, 'noise_robustness.json'), 'w',
              encoding='utf-8') as f:
        json.dump(json_data, f, indent=2, ensure_ascii=False)

    print(f"\nDone. Results in {args.out}/")


if __name__ == '__main__':
    main()
