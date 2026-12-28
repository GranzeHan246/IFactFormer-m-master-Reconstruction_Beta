"""
spectrum_compare.py — Baseline vs no_esc energy-spectrum comparison.

Scientific question (Exp 1):
  How much physical spectral consistency does ESC buy for a -9% penalty in pixel-level L1?

Evaluation:
  Load the baseline (L1+ESC) and no_esc (pure L1) checkpoints and compare on the
  same test samples:
    - radial mean energy spectrum of four channels (T2/U10/V10/Z): HR target vs model vs bilinear baseline
    - per-channel spectral log error
    - deviation from the Kolmogorov -5/3 law

Usage:
  python spectrum_compare.py /path/to/atmospair.zarr \
      results/ablation/baseline/checkpoint_best.pth \
      results/ablation/no_esc/checkpoint_best.pth \
      --out results/ablation/spectra \
      --samples 2000
"""

import os, sys, argparse, json
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from types import SimpleNamespace
from collections import defaultdict

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from atmospair_data_loader import create_atmospair_dataloaders
from libs.model_baselines import load_model_from_checkpoint
from scipy.ndimage import zoom


# ======================================================================
# Spectrum computation (identical to the implementation in train_recon.py)
# ======================================================================

def compute_radial_spectrum(field):
    """
    Compute the radially averaged power spectrum E(k) of a 2D field.

    Args:
        field: (H, W, C) numpy array
    Returns:
        E_k: (C, n_bins) radially averaged power spectrum
        k_vals: (n_bins,) wavenumber values
    """
    H, W, C = field.shape
    n_bins = min(H, W) // 2

    # 2D FFT (numpy, per channel)
    power = np.zeros((C, H, W))
    for c in range(C):
        fft = np.fft.fft2(field[..., c])
        power[c] = np.abs(np.fft.fftshift(fft)) ** 2

    # Radial coordinates
    y = np.arange(H) - H // 2
    x = np.arange(W) - W // 2
    Y, X = np.meshgrid(y, x)
    R = np.sqrt(X**2 + Y**2).astype(int)
    R = np.clip(R, 0, n_bins - 1)

    # Radial average
    E_k = np.zeros((C, n_bins))
    counts = np.zeros(n_bins)
    for k in range(n_bins):
        mask = (R == k)
        if mask.any():
            E_k[:, k] = power[:, mask].mean(axis=1)
            counts[k] = mask.sum()

    k_vals = np.arange(n_bins)
    valid = counts > 0
    return E_k[:, valid], k_vals[valid]


def compute_spectral_error(E_pred, E_true):
    """Log spectral error: ||log(1+E_pred) - log(1+E_true)||^2"""
    log_pred = np.log(1.0 + E_pred)
    log_true = np.log(1.0 + E_true)
    return np.mean((log_pred - log_true) ** 2)


def fit_kolmogorov_slope(k_vals, E_k, k_min=3, k_max=None):
    """
    Fit the Kolmogorov -5/3 slope over the inertial subrange.
    Returns: slope, r_squared
    """
    if k_max is None:
        k_max = len(k_vals) - 1
    mask = (k_vals >= k_min) & (k_vals <= k_max)
    if mask.sum() < 5:
        return np.nan, np.nan

    x = np.log(k_vals[mask])
    y = np.log(E_k[mask])
    x = x[~np.isnan(y) & ~np.isinf(y)]
    y = y[~np.isnan(y) & ~np.isinf(y)]

    if len(x) < 5:
        return np.nan, np.nan

    slope, intercept = np.polyfit(x, y, 1)
    y_pred = slope * x + intercept
    ss_res = np.sum((y - y_pred) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r2 = 1 - ss_res / (ss_tot + 1e-8)
    return slope, r2


# ======================================================================
# Model loading
# ======================================================================

def load_model(ckpt_path, device):
    """Load a model from checkpoint, auto-inferring dimensions (multi-architecture support)."""
    model, model_cfg, model_type = load_model_from_checkpoint(ckpt_path, device)
    print(f"  Loaded: type={model_type}, dim={model_cfg.dim}, "
          f"n_layer={model_cfg.n_layer}, n_res_blocks={model_cfg.n_res_blocks}")
    return model, model_cfg


# ======================================================================
# Main evaluation function
# ======================================================================

def run_spectral_comparison(
    zarr_path,
    ckpt_baseline,
    ckpt_noesc,
    out_dir,
    num_samples=2000,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(out_dir, exist_ok=True)

    print("=" * 60)
    print("Energy-spectrum comparison: Baseline (L1+ESC) vs -ESC (pure L1)")
    print("=" * 60)

    # ---- Load models ----
    print("\n[1/4] Loading models...")
    model_bl, cfg_bl = load_model(ckpt_baseline, device)
    model_ne, cfg_ne = load_model(ckpt_noesc, device)

    # ---- Load test data ----
    print(f"\n[2/4] Loading test data ({num_samples} samples)...")
    _, _, test_loader, _ = create_atmospair_dataloaders(
        zarr_path=zarr_path,
        channel_indices=[0, 1, 2, 31],
        sub_factor=2, patch_size_lr=32, stride_lr=16,
        residual_learning=True,
        batch_size=16, max_train_samples=None,
        num_workers=2, cache_dir="./cache",
    )
    channel_names = ["T2", "U10", "V10", "Z"]
    n_channels = 4

    # ---- Batch inference + spectral accumulation ----
    print(f"\n[3/4] Running inference + spectral averaging...")
    spec_gt = {c: np.zeros(32) for c in range(n_channels)}   # ground truth
    spec_bl = {c: np.zeros(32) for c in range(n_channels)}   # baseline
    spec_ne = {c: np.zeros(32) for c in range(n_channels)}   # no ESC
    spec_bi = {c: np.zeros(32) for c in range(n_channels)}   # bilinear
    n_processed = 0
    n_samples = 0

    with torch.no_grad():
        for x, y, pos_lst in test_loader:
            if n_samples >= num_samples:
                break

            batch = x.shape[0]
            x_model = x.unsqueeze(1).unsqueeze(4).to(device)
            y = y.to(device)
            pos_lst = [p.to(device) for p in pos_lst]

            # Inference for both models
            pred_bl = model_bl(x_model, pos_lst).cpu().numpy()  # (B, 64, 64, 4)
            pred_ne = model_ne(x_model, pos_lst).cpu().numpy()

            # Accumulate spectra per sample
            y_np = y.cpu().numpy()
            x_np = x.cpu().numpy()
            for b in range(batch):
                if n_processed >= num_samples:
                    break

                # Target residual
                y_res = y_np[b]  # (64, 64, 4)

                # Bilinear baseline
                lr_patch = x_np[b]  # (32, 32, 4)
                hr_bilinear = zoom(lr_patch, (2, 2, 1), order=1)  # (64, 64, 4)

                # HR reconstruction of the three fields
                hr_bl = hr_bilinear + pred_bl[b]
                hr_ne = hr_bilinear + pred_ne[b]
                hr_gt = hr_bilinear + y_res

                # Compute spectra
                ek_gt, kv = compute_radial_spectrum(hr_gt)
                ek_bl, _  = compute_radial_spectrum(hr_bl)
                ek_ne, _  = compute_radial_spectrum(hr_ne)
                ek_bi, _  = compute_radial_spectrum(hr_bilinear)

                for c in range(n_channels):
                    nk = min(len(kv), 32)
                    spec_gt[c][:nk] += ek_gt[c, :nk]
                    spec_bl[c][:nk] += ek_bl[c, :nk]
                    spec_ne[c][:nk] += ek_ne[c, :nk]
                    spec_bi[c][:nk] += ek_bi[c, :nk]

                n_processed += 1
            n_samples = n_processed

    # Average
    for c in range(n_channels):
        spec_gt[c] /= n_processed
        spec_bl[c] /= n_processed
        spec_ne[c] /= n_processed
        spec_bi[c] /= n_processed

    print(f"  Processed {n_processed} samples")

    # ---- Numerical metrics ----
    print(f"\n[4/4] Computing metrics...")
    metrics = {}
    kolmo = {}

    for c, name in enumerate(channel_names):
        # Spectral log error
        err_bl = compute_spectral_error(spec_bl[c], spec_gt[c])
        err_ne = compute_spectral_error(spec_ne[c], spec_gt[c])
        err_bi = compute_spectral_error(spec_bi[c], spec_gt[c])

        # Kolmogorov slope
        k_max = min(25, len(spec_gt[c]) - 1)
        slope_gt, r2_gt = fit_kolmogorov_slope(kv[:k_max], spec_gt[c][:k_max])
        slope_bl, r2_bl = fit_kolmogorov_slope(kv[:k_max], spec_bl[c][:k_max])
        slope_ne, r2_ne = fit_kolmogorov_slope(kv[:k_max], spec_ne[c][:k_max])
        slope_bi, r2_bi = fit_kolmogorov_slope(kv[:k_max], spec_bi[c][:k_max])

        # Relative ESC gain
        esc_gain = (err_ne - err_bl) / (err_ne + 1e-8) * 100  # positive = ESC better

        metrics[name] = {
            "spec_err_baseline": float(err_bl),
            "spec_err_noesc": float(err_ne),
            "spec_err_bilinear": float(err_bi),
            "esc_relative_gain_pct": float(esc_gain),
        }

        kolmo[name] = {
            "slope_gt": float(slope_gt) if not np.isnan(slope_gt) else "NaN",
            "slope_bl": float(slope_bl) if not np.isnan(slope_bl) else "NaN",
            "slope_ne": float(slope_ne) if not np.isnan(slope_ne) else "NaN",
            "slope_bi": float(slope_bi) if not np.isnan(slope_bi) else "NaN",
            "r2_gt": float(r2_gt),
            "r2_bl": float(r2_bl),
            "r2_ne": float(r2_ne),
        }

        print(f"\n  --- {name} ---")
        print(f"    Spec err:  baseline={err_bl:.4e} | no_esc={err_ne:.4e} | "
              f"bilinear={err_bi:.4e}")
        print(f"    ESC gain:  {esc_gain:+.1f}%")
        print(f"    K41 slope: gt={slope_gt:.2f} | bl={slope_bl:.2f} | "
              f"ne={slope_ne:.2f} | bi={slope_bi:.2f}")
        print(f"    Target: -1.67 (Kolmogorov -5/3)")

    # ---- Plotting ----
    print(f"\n[Plot] Generating spectrum plots...")
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes = axes.flatten()
    colors = {"GT": "black", "Baseline (L1+ESC)": "#2196F3",
              "-ESC (pure L1)": "#FF5722", "Bilinear": "gray"}

    for c, name in enumerate(channel_names):
        ax = axes[c]
        k = kv[:30]

        # bilinear
        ax.loglog(k[:len(spec_bi[c][:30])], spec_bi[c][:30] + 1e-15,
                  color=colors["Bilinear"], lw=1.5, alpha=0.5, label="Bilinear")
        # no ESC
        ax.loglog(k[:len(spec_ne[c][:30])], spec_ne[c][:30] + 1e-15,
                  color=colors["-ESC (pure L1)"], lw=1.8, alpha=0.8,
                  label="-ESC (pure L1)")
        # baseline
        ax.loglog(k[:len(spec_bl[c][:30])], spec_bl[c][:30] + 1e-15,
                  color=colors["Baseline (L1+ESC)"], lw=1.8, alpha=0.8,
                  label="Baseline (L1+ESC)")
        # ground truth
        ax.loglog(k[:len(spec_gt[c][:30])], spec_gt[c][:30] + 1e-15,
                  color=colors["GT"], lw=2.5, label="Ground Truth")

        # Kolmogorov -5/3 reference line
        k_ref = np.array([3, 20])
        ref = spec_gt[c][3] * (k_ref / 3) ** (-5/3)
        ax.loglog(k_ref, ref, "--", color="black", lw=1, alpha=0.4,
                  label="K41 $-5/3$")

        ax.set_xlabel("Wavenumber $k$", fontsize=11)
        ax.set_ylabel("$E(k)$", fontsize=11)
        ax.set_title(f"{name}", fontsize=13, fontweight="bold")
        ax.legend(fontsize=8, loc="lower left")
        ax.grid(True, alpha=0.3)

    fig.suptitle("Energy Spectrum Comparison: Baseline (L1+ESC) vs Pure L1",
                 fontsize=15, fontweight="bold", y=1.01)
    plt.tight_layout()
    spec_plot = os.path.join(out_dir, "spectrum_comparison.png")
    fig.savefig(spec_plot, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {spec_plot}")

    # ---- Spectral error bar chart ----
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(n_channels)
    width = 0.25
    err_bl_vals = [metrics[n]["spec_err_baseline"] for n in channel_names]
    err_ne_vals = [metrics[n]["spec_err_noesc"] for n in channel_names]
    err_bi_vals = [metrics[n]["spec_err_bilinear"] for n in channel_names]

    ax.bar(x - width, err_bi_vals, width, label="Bilinear", color="gray", alpha=0.6)
    ax.bar(x, err_bl_vals, width, label="Baseline (L1+ESC)", color="#2196F3")
    ax.bar(x + width, err_ne_vals, width, label="-ESC (pure L1)", color="#FF5722")

    ax.set_xticks(x)
    ax.set_xticklabels(channel_names, fontsize=12)
    ax.set_ylabel("Spectral Error (log-space)", fontsize=12)
    ax.set_title("Per-Channel Spectral Error", fontsize=14, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    bar_plot = os.path.join(out_dir, "spectral_error_bars.png")
    fig.savefig(bar_plot, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {bar_plot}")

    # ---- Save numerical metrics ----
    report = {
        "experiment": "Baseline (L1+ESC) vs -ESC (pure L1)",
        "question": "Does ESC improve the physical consistency of the turbulence spectrum?",
        "num_samples": n_processed,
        "per_channel": metrics,
        "kolmogorov_fit": kolmo,
        "summary": {
            "baseline_vs_bilinear_spec_gain_pct": float(
                (np.mean(err_bi_vals) - np.mean(err_bl_vals))
                / (np.mean(err_bi_vals) + 1e-8) * 100
            ),
            "esc_vs_noesc_spec_gain_pct": float(
                (np.mean(err_ne_vals) - np.mean(err_bl_vals))
                / (np.mean(err_ne_vals) + 1e-8) * 100
            ),
            "avg_spec_err_baseline": float(np.mean(err_bl_vals)),
            "avg_spec_err_noesc": float(np.mean(err_ne_vals)),
            "avg_spec_err_bilinear": float(np.mean(err_bi_vals)),
        }
    }

    report_path = os.path.join(out_dir, "spectral_metrics.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\n  Metrics saved: {report_path}")

    # ---- Terminal summary ----
    s = report["summary"]
    print(f"\n{'='*60}")
    print("Summary")
    print(f"{'='*60}")
    print(f"  Bilinear baseline spec err:     {s['avg_spec_err_bilinear']:.4f}")
    print(f"  Baseline (L1+ESC) spec err:     {s['avg_spec_err_baseline']:.4f}")
    print(f"  -ESC (pure L1)    spec err:     {s['avg_spec_err_noesc']:.4f}")
    print(f"")
    print(f"  Model vs Bilinear:              "
          f"{s['baseline_vs_bilinear_spec_gain_pct']:+.1f}%")
    print(f"  ESC vs no-ESC:                  "
          f"{s['esc_vs_noesc_spec_gain_pct']:+.1f}%")
    print(f"")
    if s["esc_vs_noesc_spec_gain_pct"] > 0:
        print(f"  [OK] ESC outperforms pure L1 in the spectrum (+{s['esc_vs_noesc_spec_gain_pct']:.1f}%)")
    else:
        print(f"  [WARN] ESC does not outperform pure L1 in the spectrum")
    print(f"{'='*60}")

    return report


# ======================================================================
# CLI
# ======================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Energy-spectrum comparison: Baseline (L1+ESC) vs -ESC (pure L1)")
    parser.add_argument("zarr_path", help="Path to the AtmospAIr zarr")
    parser.add_argument("ckpt_baseline", help="Baseline checkpoint path")
    parser.add_argument("ckpt_noesc", help="-ESC checkpoint path")
    parser.add_argument("--out", default="results/ablation/spectra",
                        help="Output directory")
    parser.add_argument("--samples", type=int, default=2000,
                        help="Number of test samples (default 2000)")
    args = parser.parse_args()

    run_spectral_comparison(
        zarr_path=args.zarr_path,
        ckpt_baseline=args.ckpt_baseline,
        ckpt_noesc=args.ckpt_noesc,
        out_dir=args.out,
        num_samples=args.samples,
    )
