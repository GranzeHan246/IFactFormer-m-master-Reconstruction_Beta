"""
evaluate_recon.py — comprehensive performance evaluation for the reconstruction model.

Usage:
  python evaluate_recon.py <checkpoint_path> <zarr_path>

Features:
  1. load the best model -> run inference on the test set
  2. compute multi-dimensional metrics (pixel, spectral, statistical, physical)
  3. generate visualization reports (reconstruction comparison, spectra, error distribution)
"""

import os, sys, yaml, argparse, warnings
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')  # headless backend
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from atmospair_data_loader import create_atmospair_dataloaders
from libs.model_baselines import load_model_from_checkpoint
from libs.utils import count_params
from scipy.ndimage import zoom


# ==================================================================
# 1. Spectral analysis
# ==================================================================

def compute_radial_spectrum_2d(field):
    """Compute the 2D radial power spectrum."""
    H, W = field.shape
    fft = np.fft.fftshift(np.fft.fft2(field))
    power = np.abs(fft) ** 2

    y = np.arange(H); x = np.arange(W)
    Y, X = np.meshgrid(y, x, indexing='ij')
    r = np.sqrt((Y - H/2)**2 + (X - W/2)**2).astype(int)
    r_max = min(H, W) // 2

    E_k = np.zeros(r_max)
    count = np.zeros(r_max)
    for k in range(r_max):
        mask = (r == k)
        if mask.any():
            E_k[k] = power[mask].mean()
            count[k] = mask.sum()

    valid = count > 0
    return np.arange(r_max)[valid], E_k[valid]


def spectral_error(pred, target):
    """Log spectral error."""
    k_p, E_p = compute_radial_spectrum_2d(pred)
    k_t, E_t = compute_radial_spectrum_2d(target)
    min_k = min(len(k_p), len(k_t))
    return np.mean((np.log(1 + E_p[:min_k]) - np.log(1 + E_t[:min_k]))**2)


# ==================================================================
# 2. Statistical metrics
# ==================================================================

def compute_all_metrics(pred, target, channel_names):
    """Compute comprehensive metrics per sample and per channel."""
    B = pred.shape[0]
    results = {f'{n}_L1': [] for n in channel_names}
    results.update({f'{n}_MSE': [] for n in channel_names})
    results['L1_total'] = []
    results['MSE_total'] = []
    results['spectral_err'] = []

    for b in range(B):
        # pixel-level
        l1_batch = 0
        mse_batch = 0
        for c, name in enumerate(channel_names):
            l1_c = np.mean(np.abs(pred[b, :, :, c] - target[b, :, :, c]))
            mse_c = np.mean((pred[b, :, :, c] - target[b, :, :, c])**2)
            results[f'{name}_L1'].append(float(l1_c))
            results[f'{name}_MSE'].append(float(mse_c))
            l1_batch += l1_c
            mse_batch += mse_c

        results['L1_total'].append(float(l1_batch / len(channel_names)))
        results['MSE_total'].append(float(mse_batch / len(channel_names)))

        # spectral
        spec_err = 0
        for c in range(len(channel_names)):
            spec_err += spectral_error(pred[b, :, :, c], target[b, :, :, c])
        results['spectral_err'].append(float(spec_err / len(channel_names)))

    # summary statistics
    summary = {}
    for k, v in results.items():
        arr = np.array(v)
        summary[k] = {
            'mean': float(np.mean(arr)),
            'std':  float(np.std(arr)),
            'min':  float(np.min(arr)),
            'max':  float(np.max(arr)),
        }
    return summary, results


# ==================================================================
# 3. Visualization
# ==================================================================

def plot_comparison(lr_patch, hr_pred, hr_true, baseline,
                    channel_names, save_path, sample_idx=0):
    """Plot LR / bilinear baseline / model prediction / HR truth / model error (4x5 layout,
    per-column colorbar, to avoid the double colorbar that would arise if Model Error overlaid
    HR Ground Truth)."""
    n_ch = len(channel_names)
    fig, axes = plt.subplots(n_ch, 5, figsize=(20, 3.5 * n_ch))
    if n_ch == 1:
        axes = axes.reshape(1, -1)

    # columns 1-4: data maps (LR / Bilinear / Model / HR), each with its own colorbar
    titles = ['LR Input', 'Bilinear Baseline', 'Model Prediction', 'HR Ground Truth']
    data_list = [lr_patch, baseline, hr_pred, hr_true]
    for col, (title, data) in enumerate(zip(titles, data_list)):
        for row in range(n_ch):
            ax = axes[row, col]
            v = data[sample_idx, :, :, row]
            im = ax.imshow(v, cmap='RdBu_r', origin='lower', aspect='equal')
            if row == 0:
                ax.set_title(title, fontsize=12, fontweight='bold')
            if col == 0:
                ax.set_ylabel(channel_names[row], fontsize=11)
            ax.set_xticks([]); ax.set_yticks([])
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # column 5: Model Error (coolwarm symmetric colorbar +/-vmax), separate column, no overlay
    for row in range(n_ch):
        ax_err = axes[row, 4]
        err_model = hr_pred[sample_idx, :, :, row] - hr_true[sample_idx, :, :, row]
        vmax = max(abs(err_model.min()), abs(err_model.max()), 1e-8)
        im = ax_err.imshow(err_model, cmap='coolwarm', origin='lower',
                           vmin=-vmax, vmax=vmax, aspect='equal')
        if row == 0:
            ax_err.set_title('Model Error', fontsize=12, fontweight='bold')
        ax_err.set_xticks([]); ax_err.set_yticks([])
        plt.colorbar(im, ax=ax_err, fraction=0.046, pad=0.04)

    plt.suptitle(f'Reconstruction Comparison — Sample {sample_idx}',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")


def plot_spectra(pred, target, channel_names, save_path, max_samples=200):
    """Spectrum comparison (averaged over the first max_samples samples to avoid single-sample fluctuation)."""
    n = min(max_samples, pred.shape[0])
    n_ch = len(channel_names)
    fig, axes = plt.subplots(1, n_ch, figsize=(4 * n_ch, 4))
    if n_ch == 1:
        axes = [axes]
    for c, (ax, name) in enumerate(zip(axes, channel_names)):
        E_p_sum, E_t_sum = None, None
        k_p = k_t = None
        for i in range(n):
            k_p_i, E_p_i = compute_radial_spectrum_2d(pred[i, :, :, c])
            k_t_i, E_t_i = compute_radial_spectrum_2d(target[i, :, :, c])
            if E_p_sum is None:
                E_p_sum = np.zeros(len(E_p_i))
                E_t_sum = np.zeros(len(E_t_i))
                k_p, k_t = k_p_i, k_t_i
            E_p_sum[:len(E_p_i)] += E_p_i
            E_t_sum[:len(E_t_i)] += E_t_i
        E_p, E_t = E_p_sum / n, E_t_sum / n
        min_k = min(len(k_p), len(k_t))
        ax.loglog(k_t[:min_k], E_t[:min_k], 'k-', lw=1.5, alpha=0.7, label='Ground truth')
        ax.loglog(k_p[:min_k], E_p[:min_k], 'r--', lw=1.2, alpha=0.7, label='Model prediction')
        ax.set_xlabel('Wavenumber k'); ax.set_ylabel('E(k)')
        ax.set_title(name); ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
    plt.suptitle(f'Spectrum comparison (averaged over {n} samples)', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")


def plot_error_distribution(per_sample_L1, channel_names, save_path):
    """Histogram of the L1 error distribution."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # per-sample total L1 distribution
    ax = axes[0]
    ax.hist(per_sample_L1['L1_total'], bins=40, color='steelblue',
            edgecolor='white', alpha=0.8)
    ax.axvline(np.mean(per_sample_L1['L1_total']), color='red', lw=2,
               label=f"Mean={np.mean(per_sample_L1['L1_total']):.4f}")
    ax.set_xlabel('Total L1 Error'); ax.set_ylabel('Frequency')
    ax.set_title('L1 Error Distribution (per sample)')
    ax.legend()

    # per-channel L1 boxplot
    ax = axes[1]
    data = [per_sample_L1[f'{n}_L1'] for n in channel_names]
    bp = ax.boxplot(data, labels=channel_names, patch_artist=True)
    for patch in bp['boxes']:
        patch.set_facecolor('lightblue')
    ax.set_ylabel('L1 Error')
    ax.set_title('Per-Channel L1 Error Distribution')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")


# ==================================================================
# 4. Main evaluation flow
# ==================================================================

def evaluate(checkpoint_path, zarr_path, output_dir, n_samples=200):
    """Full evaluation flow."""
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ---- Load checkpoint (multi-architecture + auto-infer upscale) ----
    print(f"\nLoading checkpoint: {checkpoint_path}")
    try:
        _meta = torch.load(checkpoint_path, map_location=device, weights_only=False)
    except TypeError:
        _meta = torch.load(checkpoint_path, map_location=device)
    best_epoch = _meta.get('epoch', '?')
    best_vl = _meta.get('val_l1', '?')
    model, config, model_type = load_model_from_checkpoint(checkpoint_path, device)
    up = config.upscale
    n_params = count_params(model)
    print(f"  Model type={model_type}, upscale={up}, dim={config.dim}, "
          f"params={n_params:,}, epoch={best_epoch}, vl={best_vl}")

    # ---- Data (test only) ----
    print(f"\nLoading test data (sub_factor={up})...")
    _, _, test_loader, norm_params_new = create_atmospair_dataloaders(
        zarr_path=zarr_path,
        channel_indices=[0, 1, 2, 31],
        sub_factor=up,
        patch_size_lr=64 // up,
        stride_lr=16 // (up // 2),
        residual_learning=True,
        batch_size=16,
        num_workers=2,
        prefetch_factor=2,
        cache_dir="./cache",
    )

    channel_names = norm_params_new['names']  # ['T2', 'U10', 'V10', 'Z']
    print(f"  Channels: {channel_names}")
    print(f"  Test samples: {len(test_loader.dataset):,}")

    # ---- Inference ----
    print(f"\nRunning inference on test set (first {n_samples} samples)...")
    all_pred = []
    all_target = []
    all_lr = []

    count = 0
    with torch.no_grad():
        for x, y_res, pos_lst in test_loader:
            if count >= n_samples:
                break

            B = x.shape[0]
            x_model = x.unsqueeze(1).unsqueeze(4).to(device)
            pos_lst = [p.to(device) for p in pos_lst]

            y_pred_res = model(x_model, pos_lst)  # residual prediction (B, 64, 64, 4)

            # reconstruct full HR: bilinear(LR) + residual
            x_np = x.cpu().numpy()
            bilinear_hr = np.stack([
                zoom(x_np[i], (up, up, 1), order=1) for i in range(B)
            ], axis=0)
            hr_pred = bilinear_hr + y_pred_res.cpu().numpy()

            # reconstruct target HR: bilinear(LR) + residual target
            y_res_np = y_res.numpy()
            hr_target = bilinear_hr + y_res_np

            all_pred.append(hr_pred)
            all_target.append(hr_target)
            all_lr.append(x_np)

            count += B
            if count % 50 == 0:
                print(f"  Processed {count} samples...")

    pred_all = np.concatenate(all_pred, axis=0)[:n_samples]
    target_all = np.concatenate(all_target, axis=0)[:n_samples]
    lr_all = np.concatenate(all_lr, axis=0)[:n_samples]
    print(f"  Done. Total: {pred_all.shape[0]} samples")

    # ---- Compute metrics ----
    print(f"\n{'='*60}")
    print(f"Computing comprehensive metrics...")
    print(f"{'='*60}")

    summary, per_sample = compute_all_metrics(pred_all, target_all, channel_names)

    # Print summary table
    print(f"\n{'Metric':<18} {'Mean':>10} {'Std':>10} {'Min':>10} {'Max':>10}")
    print('-' * 58)
    for k in ['L1_total', 'MSE_total', 'spectral_err']:
        s = summary[k]
        print(f"{k:<18} {s['mean']:>10.6f} {s['std']:>10.6f} "
              f"{s['min']:>10.6f} {s['max']:>10.6f}")

    print(f"\n--- Per Channel ---")
    for name in channel_names:
        s_l1 = summary[f'{name}_L1']
        s_mse = summary[f'{name}_MSE']
        print(f"  {name:<6s}: L1={s_l1['mean']:.6f}+/-{s_l1['std']:.6f}, "
              f"MSE={s_mse['mean']:.6f}+/-{s_mse['std']:.6f}")

    # ---- Bilinear baseline comparison ----
    print(f"\n--- Bilinear Baseline Comparison ---")
    for c, name in enumerate(channel_names):
        bilinear_err = np.mean(np.abs(
            np.stack([zoom(lr_all[b], (up, up, 1), order=1)[:, :, c]
                      for b in range(n_samples)], axis=0)
            - target_all[:, :, :, c]
        ))
        rel_improvement = (bilinear_err - summary[f'{name}_L1']['mean']) / bilinear_err * 100
        print(f"  {name:<6s}: bilinear L1={bilinear_err:.6f}, "
              f"model={summary[f'{name}_L1']['mean']:.6f} "
              f"({rel_improvement:+.1f}%)")

    # ---- Generate visualizations ----
    print(f"\n{'='*60}")
    print(f"Generating visualizations...")
    print(f"{'='*60}")

    # reconstruction comparison
    baselines = np.stack([
        zoom(lr_all[b], (up, up, 1), order=1) for b in range(n_samples)
    ], axis=0)

    for sid in [0, n_samples//4, n_samples//2, 3*n_samples//4]:
        plot_comparison(lr_all, pred_all, target_all, baselines,
                        channel_names,
                        os.path.join(output_dir, f'recon_sample_{sid}.png'),
                        sample_idx=sid)

    # spectra
    plot_spectra(pred_all, target_all, channel_names,
                 os.path.join(output_dir, 'energy_spectra.png'))

    # error distribution
    plot_error_distribution(per_sample, channel_names,
                            os.path.join(output_dir, 'error_distribution.png'))

    # ---- Save metrics to file ----
    metrics_path = os.path.join(output_dir, 'metrics_summary.txt')
    with open(metrics_path, 'w') as f:
        f.write(f"Model: {model_type} (upscale={up})\n")
        f.write(f"Checkpoint: {checkpoint_path} (epoch {best_epoch}, vl={best_vl})\n")
        f.write(f"Test samples: {n_samples}\n")
        f.write(f"Channels: {channel_names}\n")
        f.write(f"Params: {n_params:,}\n\n")
        f.write(f"{'Metric':<18} {'Mean':>10} {'Std':>10}\n")
        f.write('-' * 40 + '\n')
        for k, v in summary.items():
            f.write(f"{k:<18} {v['mean']:>10.6f} {v['std']:>10.6f}\n")
        f.write(f"\n--- Bilinear Baseline Comparison ---\n")
        for c, name in enumerate(channel_names):
            bilinear_err_c = np.mean(np.abs(
                np.stack([zoom(lr_all[b], (up, up, 1), order=1)[:, :, c]
                          for b in range(n_samples)], axis=0)
                - target_all[:, :, :, c]
            ))
            rel_imp_c = (bilinear_err_c - summary[f'{name}_L1']['mean']) / bilinear_err_c * 100
            f.write(f"  {name}: {rel_imp_c:.1f}% improvement over bilinear\n")

    print(f"\n{'='*60}")
    print(f"Evaluation complete!")
    print(f"Results saved to: {output_dir}/")
    print(f"  - metrics_summary.txt")
    print(f"  - recon_sample_*.png  (x4)")
    print(f"  - energy_spectra.png")
    print(f"  - error_distribution.png")
    print(f"{'='*60}")

    return summary


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('checkpoint', help='Path to checkpoint_best.pth')
    p.add_argument('zarr', help='Path to atmospair.zarr')
    p.add_argument('--out', default='results/evaluation',
                   help='Output directory')
    p.add_argument('--samples', type=int, default=200,
                   help='Number of test samples to evaluate')
    args = p.parse_args()

    evaluate(args.checkpoint, args.zarr, args.out, args.samples)
