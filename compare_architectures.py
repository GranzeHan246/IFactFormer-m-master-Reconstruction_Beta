"""
compare_architectures.py — Multi-architecture x multi-scale comparison.

Controlled comparison (core experiment):
  Three architectures: IFactFormer-Recon vs plain CNN vs FNO
  (same scale, grouped automatically by --ckpt).
  Multi-scale boundary: s=2 / s=4 / s=8 (LR 32^2/16^2/8^2 -> HR 64^2),
  all three architectures evaluated at every scale.

Metrics:
  Reconstruction: L1 / MSE / PSNR / SSIM
  Spectrum:       radial mean energy spectrum (sample-averaged) + spectral log error

Usage:
  python compare_architectures.py --zarr /path/atmospair.zarr \
      --ckpt "ifformer_s2=results/atmospair_ifformer_s2_d64_3/checkpoint_best.pth" \
      --ckpt "cnn_s2=results/atmospair_cnn_s2_d64_0/checkpoint_best.pth" \
      --ckpt "fno_s2=results/atmospair_fno_s2_d64_3/checkpoint_best.pth" \
      --ckpt "ifformer_s4=results/atmospair_ifformer_s4_d64_5/checkpoint_best.pth" \
      --out results/compare_arch --samples 2000
"""

import os, sys, argparse, json
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
matplotlib.rcParams['mathtext.fontset'] = 'stix'  # STIX for math glyphs (minus sign), avoids missing CJK glyphs

_FS = 8          # in-figure font size (pt)
_MAIN_LW = 0.75  # main line width (pt)
_AUX_LW = 0.5    # auxiliary line width (pt)
_DPI = 300       # export resolution
_CM = lambda v: v / 2.54  # cm -> inch
from scipy.ndimage import zoom, gaussian_filter

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from atmospair_data_loader import create_atmospair_dataloaders
from libs.model_baselines import load_model_from_checkpoint, count_params_real
from spectrum_compare import (compute_radial_spectrum,
                               fit_kolmogorov_slope, compute_spectral_error)

CHANNEL_NAMES = ["T2", "U10", "V10", "Z"]
N_CH = len(CHANNEL_NAMES)
N_BINS = 32  # HR patch 64x64 -> Nyquist = 32


# ======================================================================
# PSNR / SSIM (scipy Gaussian-window implementation; no skimage dependency)
# ======================================================================

def compute_psnr(mse, data_range):
    if mse <= 1e-12:
        return float('inf')
    return 10.0 * np.log10(data_range ** 2 / mse)


def compute_ssim(img1, img2, data_range=1.0, sigma=1.5):
    """Structural similarity between two grayscale images (Gaussian-window SSIM)."""
    C1 = (0.01 * data_range) ** 2
    C2 = (0.03 * data_range) ** 2
    mu1 = gaussian_filter(img1, sigma)
    mu2 = gaussian_filter(img2, sigma)
    mu1_sq, mu2_sq, mu1_mu2 = mu1 ** 2, mu2 ** 2, mu1 * mu2
    sigma1_sq = gaussian_filter(img1 ** 2, sigma) - mu1_sq
    sigma2_sq = gaussian_filter(img2 ** 2, sigma) - mu2_sq
    sigma12 = gaussian_filter(img1 * img2, sigma) - mu1_mu2
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
               ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    return float(ssim_map.mean())


def compute_data_range(test_loader, upscale, num_samples):
    """Pre-scan the test set to get the per-channel dynamic range (max-min) of HR targets."""
    cmin = [np.inf] * N_CH
    cmax = [-np.inf] * N_CH
    n = 0
    for x, y, _ in test_loader:
        if n >= num_samples:
            break
        x_np = x.numpy()
        y_np = y.numpy()
        for b in range(x.shape[0]):
            if n >= num_samples:
                break
            hr_gt = zoom(x_np[b], (upscale, upscale, 1), order=1) + y_np[b]
            for c in range(N_CH):
                cmin[c] = min(cmin[c], float(hr_gt[..., c].min()))
                cmax[c] = max(cmax[c], float(hr_gt[..., c].max()))
            n += 1
    return [cmax[c] - cmin[c] for c in range(N_CH)]


# ======================================================================
# Single-model inference + metric accumulation
# ======================================================================

def evaluate_one_model(model, test_loader, upscale, data_range,
                       num_samples):
    """Run inference and accumulate reconstruction metrics + spectra. Returns a metrics dict."""
    l1 = np.zeros(N_CH)
    mse = np.zeros(N_CH)
    ssim = np.zeros(N_CH)
    spec_sum = np.zeros((N_CH, N_BINS))
    per_sample_l1 = [[] for _ in range(N_CH)]  # per-sample per-channel L1, for box plots
    n = 0

    with torch.no_grad():
        for x, y, pos_lst in test_loader:
            if n >= num_samples:
                break
            x_model = x.unsqueeze(1).unsqueeze(4).to(model.parameters().__next__().device)
            pos_lst = [p.to(x_model.device) for p in pos_lst]
            pred = model(x_model, pos_lst).cpu().numpy()  # (B, 64, 64, 4) residual

            x_np = x.numpy()
            y_np = y.numpy()
            for b in range(x.shape[0]):
                if n >= num_samples:
                    break
                hr_bilinear = zoom(x_np[b], (upscale, upscale, 1), order=1)
                hr_pred = hr_bilinear + pred[b]
                hr_gt = hr_bilinear + y_np[b]

                for c in range(N_CH):
                    d = hr_pred[..., c] - hr_gt[..., c]
                    l1_c = np.abs(d).mean()
                    l1[c] += l1_c
                    per_sample_l1[c].append(float(l1_c))
                    mse[c] += (d ** 2).mean()
                    ssim[c] += compute_ssim(hr_pred[..., c], hr_gt[..., c],
                                            data_range[c])
                    ek, kv = compute_radial_spectrum(hr_pred[..., c][..., None])
                    spec_sum[c, :min(len(kv), N_BINS)] += ek[0, :min(len(kv), N_BINS)]
                n += 1

    l1 /= n
    mse /= n
    ssim /= n
    spec_sum /= n
    return {
        'L1': l1.tolist(), 'MSE': mse.tolist(),
        'PSNR': [compute_psnr(mse[c], data_range[c]) for c in range(N_CH)],
        'SSIM': ssim.tolist(),
        'spectrum': spec_sum.tolist(),
        'per_sample_l1': per_sample_l1,
        'n': n,
    }


# ======================================================================
# Plotting
# ======================================================================

def plot_spectrum_panel(specs, kv, title, save_path, channels=CHANNEL_NAMES):
    """specs: {label: (N_CH, n_bins) array}"""
    fig, axes = plt.subplots(2, 2, figsize=(16, 14))
    axes = axes.flatten()
    palette = {"Ground Truth": "black", "Bilinear": "gray",
               "IFactFormer": "#2196F3", "CNN": "#FF5722",
               "FNO": "#4CAF50"}
    for c, name in enumerate(channels):
        ax = axes[c]
        k = kv[:30]
        for label, E in specs.items():
            color = palette.get(label, None)
            ax.loglog(k[:len(E[c][:30])], np.asarray(E[c][:30]) + 1e-15,
                      lw=1.8 if label != "Ground Truth" else 2.5,
                      alpha=0.85 if label != "Bilinear" else 0.5,
                      color=color, label=label)
        # K41 -5/3 reference line
        k_ref = np.array([3, 20])
        ref = specs["Ground Truth"][c][3] * (k_ref / 3) ** (-5 / 3)
        ax.loglog(k_ref, ref, "--", color="black", lw=1, alpha=0.4,
                  label="K41 $-5/3$")
        ax.set_xlabel("Wavenumber $k$", fontsize=20)
        ax.set_ylabel("$E(k)$", fontsize=20)
        ax.set_title(name, fontsize=26, fontweight="bold")
        ax.tick_params(labelsize=16)
        ax.legend(fontsize=16, loc="lower left"); ax.grid(True, alpha=0.3)
    fig.suptitle(title, fontsize=30, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


# ======================================================================
# Architecture labels + supplementary comparison plots
# ======================================================================

ARCH_CN = {'ifformer': 'IFactFormer', 'cnn': 'CNN', 'fno': 'FNO'}
ARCH_COLOR = {'ifformer': '#2196F3', 'cnn': '#FF5722', 'fno': '#4CAF50'}


def _group_by_arch(table, model_types):
    """Group {label: result} by architecture (ifformer/cnn/fno) and scale (upscale),
    returning {arch: {up: {label: result}}}."""
    grouped = {}
    for label, r in table.items():
        arch = model_types.get(label)
        if arch is None:
            continue
        grouped.setdefault(arch, {}).setdefault(r['upscale'], {})[label] = r
    return grouped


def plot_l1_bars(table, model_types, out_dir):
    """L1 bar chart: one panel per scale, three architectures side by side.
    Shows the ranking of architectures within each scale."""
    ups = sorted({r['upscale'] for r in table.values()})
    for up in ups:
        archs, l1s = [], []
        for arch in ['ifformer', 'cnn', 'fno']:
            for label, r in table.items():
                if model_types.get(label) == arch and r['upscale'] == up:
                    archs.append(ARCH_CN[arch])
                    l1s.append(r['L1'])
                    break
        fig, ax = plt.subplots(figsize=(6, 4.5))
        bars = ax.bar(archs, l1s,
                      color=[ARCH_COLOR[a] for a in ['ifformer', 'cnn', 'fno']],
                      width=0.55)
        for b, v in zip(bars, l1s):
            ax.text(b.get_x() + b.get_width() / 2, v, f'{v:.4f}',
                    ha='center', va='bottom', fontsize=10)
        ax.set_ylabel('Mean L1 error')
        ax.set_title(f'Reconstruction error at downsampling factor s={up}')
        ax.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        fig.savefig(os.path.join(out_dir, f'bar_l1_s{up}.png'), dpi=150,
                    bbox_inches='tight')
        plt.close()
        print(f"  Saved: bar_l1_s{up}.png")


def plot_params_vs_l1(table, params, model_types, out_dir):
    """Parameter count vs L1 scatter (log axes). Shows parameter efficiency."""
    fig, ax = plt.subplots(figsize=(7, 5))
    markers = {2: 'o', 4: 's'}
    for arch in ['ifformer', 'cnn', 'fno']:
        for up in [2, 4]:
            for label, r in table.items():
                if model_types.get(label) == arch and r['upscale'] == up:
                    ax.scatter(params.get(label, 0) / 1e6, r['L1'],
                               c=ARCH_COLOR[arch], marker=markers[up], s=130,
                               edgecolors='black', linewidths=0.5,
                               label=f'{ARCH_CN[arch]} (s={up})')
                    break
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlabel('Parameters (millions, log)')
    ax.set_ylabel('Mean L1 error (log)')
    ax.set_title('Parameters vs reconstruction error')
    ax.legend(fontsize=9, ncol=2)
    ax.grid(True, alpha=0.3, which='both')
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, 'params_vs_l1.png'), dpi=150,
                bbox_inches='tight')
    plt.close()
    print(f"  Saved: params_vs_l1.png")


def plot_advantage_vs_subfactor(table, model_types, out_dir):
    """IFactFormer's L1 reduction vs CNN, plotted against downsampling factor.
    Shows how the global-dependency advantage varies with resolution."""
    ups = sorted({r['upscale'] for r in table.values()})
    vals = []
    for up in ups:
        l1_if = l1_cnn = None
        for label, r in table.items():
            if r['upscale'] != up:
                continue
            if model_types.get(label) == 'ifformer':
                l1_if = r['L1']
            elif model_types.get(label) == 'cnn':
                l1_cnn = r['L1']
        if l1_if is not None and l1_cnn is not None:
            vals.append((l1_cnn - l1_if) / l1_cnn * 100)
        else:
            vals.append(0.0)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    bars = ax.bar([f's={u}' for u in ups], vals, color='#2196F3', width=0.5)
    ax.axhline(0, color='black', lw=0.8)
    ax.set_ylabel('IFactFormer L1 reduction vs CNN (%)')
    ax.set_title('Global-dependency advantage vs resolution')
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, f'{v:.1f}%',
                ha='center', va='bottom' if v >= 0 else 'top', fontsize=11)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, 'advantage_vs_subfactor.png'), dpi=150,
                bbox_inches='tight')
    plt.close()
    print(f"  Saved: advantage_vs_subfactor.png")


def plot_per_channel_boxplot(results, model_types, out_dir):
    """Per-channel L1 box plot across 6 models: left/right subplots (s=2 / s=4),
    x-axis = 3 architectures, within each architecture 4 channel boxes
    (color-coded by channel). Both subplots share the same y-axis limits so
    scales can be compared directly."""
    ch_colors = {'T2': '#42A5F5', 'U10': '#EF5350',
                 'V10': '#FFA726', 'Z': '#66BB6A'}
    ARCH_CN = {'ifformer': 'IFactFormer', 'cnn': 'CNN', 'fno': 'FNO'}

    # Unified y-axis upper limit: 95th percentile of all per-sample L1 (ignore extreme outliers)
    all_l1 = np.concatenate([
        np.concatenate(r['per_sample_l1']) for r in results.values()
    ])
    y_max = float(np.percentile(all_l1, 95)) * 1.05

    ups = sorted({r['upscale'] for r in results.values()})
    fig, axes = plt.subplots(1, len(ups), figsize=(_CM(16), _CM(6.0)))
    for ax, up in zip(axes, ups):
        for gi, arch in enumerate(['ifformer', 'cnn', 'fno']):
            per = None
            for label, r in results.items():
                if model_types.get(label) == arch and r['upscale'] == up:
                    per = r['per_sample_l1']
                    break
            if per is None:
                continue
            for ci, ch in enumerate(CHANNEL_NAMES):
                pos = gi * 5 + ci
                ax.boxplot(per[ci], positions=[pos], widths=0.55,
                           patch_artist=True, showfliers=False,
                           medianprops=dict(color='black', linewidth=_MAIN_LW),
                           boxprops=dict(facecolor=ch_colors[ch],
                                         edgecolor='#333333', linewidth=_AUX_LW),
                           whiskerprops=dict(color='#555555', linewidth=_AUX_LW),
                           capprops=dict(color='#555555', linewidth=_AUX_LW))
        ax.set_xticks([gi * 5 + 1.5 for gi in range(3)])
        # Key fix: every boxplot call resets xlim (matplotlib's manage_ticks default),
        # which would clip boxes drawn earlier at pos=0/1 (T2/U10) out of view.
        # Explicitly lock the x-axis range here: leftmost box center at 0, rightmost at 13,
        # with half a box width of margin. Must come after set_xticks.
        ax.set_xlim(-0.9, 13.9)
        ax.set_xticklabels([ARCH_CN[a] for a in ['ifformer', 'cnn', 'fno']],
                           fontsize=_FS)
        ax.set_ylim(0, y_max)  # unified y-axis limits
        ax.set_ylabel('Per-sample L1 error', fontsize=_FS)
        ax.set_title(f'Downsampling factor s={up}', fontsize=_FS)
        ax.grid(axis='y', alpha=0.3, linewidth=_AUX_LW)
        ax.tick_params(width=_AUX_LW, labelsize=_FS)
        for s in ax.spines.values():
            s.set_linewidth(_MAIN_LW)

    handles = [plt.Rectangle((0, 0), 1, 1, fc=c) for c in ch_colors.values()]
    fig.legend(handles, CHANNEL_NAMES, loc='upper center',
               ncol=4, fontsize=_FS, frameon=False)
    plt.tight_layout(rect=[0, 0, 1, 0.88])
    fig.savefig(os.path.join(out_dir, 'per_channel_boxplot.png'),
                dpi=_DPI)
    plt.close()
    print(f"  Saved: per_channel_boxplot.png")


# ======================================================================
# Main pipeline
# ======================================================================

def run_comparison(zarr_path, ckpts, out_dir, num_samples=2000, plots=None):
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ---- Load models grouped by upscale ----
    models = {}   # upscale -> {label: model}
    model_types = {}
    params = {}   # label -> parameter count
    for label, path in ckpts:
        model, cfg, mtype = load_model_from_checkpoint(path, device)
        up = cfg.upscale
        models.setdefault(up, {})[label] = model
        model_types[label] = mtype
        params[label] = count_params_real(model)
        print(f"  [{label}] type={mtype} upscale={up} "
              f"(dim={cfg.dim}, n_res={cfg.n_res_blocks}, params={params[label]:,})")

    # ---- Test loader + data_range per upscale ----
    loaders, ranges = {}, {}
    for up in sorted(models):
        print(f"\nLoading test data (sub_factor={up})...")
        _, _, test_loader, _ = create_atmospair_dataloaders(
            zarr_path=zarr_path, channel_indices=[0, 1, 2, 31],
            sub_factor=up, patch_size_lr=64 // up, stride_lr=16 // (up // 2),
            residual_learning=True, batch_size=16,
            num_workers=2, cache_dir="./cache")
        loaders[up] = test_loader
        ranges[up] = compute_data_range(test_loader, up, num_samples)
        print(f"  sub_factor={up}: test={len(test_loader.dataset):,} "
              f"data_range={[f'{r:.2f}' for r in ranges[up]]}")

    # ---- Inference + metrics ----
    results = {}
    gt_spectra = {}   # upscale -> GT spectrum (for spectral error)
    bilinear_spectra = {}

    for up, label_models in models.items():
        loader = loaders[up]
        dr = ranges[up]

        # GT + Bilinear spectra (data-only, model-independent, computed once)
        if up not in gt_spectra:
            gt_spec = np.zeros((N_CH, N_BINS))
            bi_spec = np.zeros((N_CH, N_BINS))
            n = 0
            for x, y, _ in loader:
                if n >= num_samples:
                    break
                x_np = x.numpy(); y_np = y.numpy()
                for b in range(x.shape[0]):
                    if n >= num_samples:
                        break
                    hr_bi = zoom(x_np[b], (up, up, 1), order=1)
                    hr_gt = hr_bi + y_np[b]
                    for c in range(N_CH):
                        ek, kv = compute_radial_spectrum(hr_gt[..., c][..., None])
                        gt_spec[c, :min(len(kv), N_BINS)] += ek[0, :min(len(kv), N_BINS)]
                        ek2, _ = compute_radial_spectrum(hr_bi[..., c][..., None])
                        bi_spec[c, :min(len(kv), N_BINS)] += ek2[0, :min(len(kv), N_BINS)]
                    n += 1
            gt_spectra[up] = gt_spec / n
            bilinear_spectra[up] = bi_spec / n
            kv_global = kv

        for label, model in label_models.items():
            print(f"\nEvaluating [{label}] (s={up})...")
            m = evaluate_one_model(model, loader, up, dr, num_samples)
            # Spectral log error (vs GT)
            spec_err = [compute_spectral_error(np.array(m['spectrum'][c]),
                                               gt_spectra[up][c])
                        for c in range(N_CH)]
            m['spec_err'] = spec_err
            results[f"{label}"] = {**m, 'upscale': up}
            print(f"  L1={np.mean(m['L1']):.5f} MSE={np.mean(m['MSE']):.6f} "
                  f"PSNR={np.nanmean(m['PSNR']):.2f} SSIM={np.mean(m['SSIM']):.4f} "
                  f"spec_err={np.mean(spec_err):.5f}")

    # ---- Plots: same scale, multiple architectures ----
    kv = kv_global
    for up in sorted(models):
        specs = {"Ground Truth": gt_spectra[up], "Bilinear": bilinear_spectra[up]}
        for label in models[up]:
            specs[label] = np.array(results[label]['spectrum'])
        plot_spectrum_panel(
            specs, kv, f"Architecture comparison (s={up})",
            os.path.join(out_dir, f"spectrum_s{up}.png"))

    # ---- Plots: single architecture, two scales ----
    arch_labels = {}
    for up in sorted(models):
        for label in models[up]:
            arch_labels.setdefault(label, {})[up] = np.array(
                results[label]['spectrum'])
    for label, per_scale in arch_labels.items():
        specs = {f"s={up} ({label})": E for up, E in per_scale.items()}
        # GT uses s=2 (scales share the same HR target domain; plotting reference only)
        specs["Ground Truth"] = gt_spectra[2]
        plot_spectrum_panel(
            specs, kv, f"Scale effect: {label} (s=2 vs s=4)",
            os.path.join(out_dir, f"spectrum_scale_{label}.png"))

    # ---- Summary metrics table ----
    def _avg(vals):
        return float(np.mean(vals))

    table = {}
    for label, r in results.items():
        table[label] = {
            "upscale": r["upscale"],
            "L1": _avg(r["L1"]), "MSE": _avg(r["MSE"]),
            "PSNR": _avg([p for p in r["PSNR"] if np.isfinite(p)]),
            "SSIM": _avg(r["SSIM"]), "spec_err": _avg(r["spec_err"]),
            "per_channel_L1": r["L1"],
            "per_channel_spec_err": r["spec_err"],
        }

    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(table, f, indent=2, ensure_ascii=False)

    # ---- Supplementary comparison plots (--plots selects subset; None=all; spectrum plots always produced) ----
    if plots is None or 'bars' in plots:
        plot_l1_bars(table, model_types, out_dir)
    if plots is None or 'params' in plots:
        plot_params_vs_l1(table, params, model_types, out_dir)
    if plots is None or 'advantage' in plots:
        plot_advantage_vs_subfactor(table, model_types, out_dir)
    if plots is None or 'boxplot' in plots:
        plot_per_channel_boxplot(results, model_types, out_dir)

    # Print comparison table
    print(f"\n{'='*78}")
    print(f"{'Model':<22}{'s':>3}{'L1':>10}{'MSE':>11}{'PSNR':>9}{'SSIM':>8}{'spec_err':>11}")
    print('-' * 78)
    for label, r in table.items():
        print(f"{label:<22}{r['upscale']:>3}{r['L1']:>10.5f}{r['MSE']:>11.6f}"
              f"{r['PSNR']:>9.2f}{r['SSIM']:>8.4f}{r['spec_err']:>11.5f}")
    print(f"{'='*78}")
    print(f"\nResults saved to: {out_dir}/")
    return table


# ======================================================================
# CLI
# ======================================================================

def _parse_ckpts(pairs):
    """Parse ['label=path', ...] into [(label, path)]."""
    out = []
    for p in pairs:
        if '=' in p:
            label, path = p.split('=', 1)
        else:
            label, path = os.path.basename(os.path.dirname(p)), p
        out.append((label, path))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multi-architecture x multi-scale comparison")
    parser.add_argument("--zarr", required=True, help="Path to the AtmospAIr zarr")
    parser.add_argument("--ckpt", action="append", required=True,
                        help="label=checkpoint_path; may be passed multiple times")
    parser.add_argument("--out", default="results/compare_arch")
    parser.add_argument("--samples", type=int, default=2000)
    parser.add_argument("--plots", nargs="+", default=None,
                        help="Supplementary plot subset: bars/params/advantage/boxplot "
                             "(default: all; spectrum plots are always produced)")
    args = parser.parse_args()

    run_comparison(args.zarr, _parse_ckpts(args.ckpt), args.out,
                   args.samples, args.plots)
