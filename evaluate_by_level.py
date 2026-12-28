"""
evaluate_by_level.py — per-level zero-shot evaluation.

Scientific question: a model trained on a single vertical level (vertical_levels=[7]),
can it generalize to other levels? Low levels (near-surface, strong turbulence) and high
levels (free atmosphere, large-scale smooth) have very different parameters, so the
per-level test checks the model's vertical robustness.

Method:
  1. load the HK12.nc raw data once (avoid re-reading the 5.5GB file per level)
  2. for each target level: select level -> LR-HR pairing -> independent normalization (critical!)
  3. zero-shot inference with the existing checkpoint
  4. compare per-level L1 / residual magnitude / spectral error

Key premise: each level is normalized with its own statistics (near-surface wind ~5 m/s,
upper levels possibly ~20-30 m/s, an order of magnitude apart, so statistics must not be shared).

Usage (run on a GPU server):
  python evaluate_by_level.py \
      --checkpoint results/hk12_transfer/checkpoint_best.pth \
      --nc /path/to/HK12.nc \
      --levels 0,3,6,7,10,14 \
      --out results/evaluation_by_level
"""

import os, sys, argparse
import numpy as np
import torch
from timeit import default_timer

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from wrf_data_loader_recon import (
    load_wrf_raw, destagger_wrf, stack_channels, downsample_fields,
    downsample_latlon, create_lr_hr_pairs, compute_normalization,
    normalize_fields, bilinear_upsample_patch, WRFReconDataset,
)
from libs.model_baselines import load_model_from_checkpoint, _safe_torch_load


# ==============================================================================
# Model loading
# ==============================================================================

def load_model(checkpoint_path, device):
    """Multi-architecture checkpoint loading: auto-detect architecture and upscale."""
    model, cfg, model_type = load_model_from_checkpoint(checkpoint_path, device)
    ckpt = _safe_torch_load(checkpoint_path, device)
    print(f"  Loaded checkpoint: {checkpoint_path}")
    print(f"    model_type={model_type}, upscale={cfg.upscale}")
    print(f"    epoch={ckpt.get('epoch', '?')}, val_l1={ckpt.get('val_l1', '?')}")
    return model


# ==============================================================================
# Vertical level height info
# ==============================================================================

def read_level_info(nc_path):
    """Read the eta values and approximate geometric heights of each vertical level."""
    import netCDF4 as nc
    ds = nc.Dataset(nc_path, 'r')
    info = {}
    if 'ZNU' in ds.variables:
        znu = np.asarray(ds['ZNU'][:], dtype=np.float32)
        if znu.ndim == 2:
            znu = znu[0]  # take the first timestep
        info['eta'] = znu  # (bottom_top,)
    if 'PH' in ds.variables and 'PHB' in ds.variables:
        PH = np.asarray(ds['PH'][:], dtype=np.float32)    # (T, bottom_top_stag, Y, X)
        PHB = np.asarray(ds['PHB'][:], dtype=np.float32)
        g = 9.81
        z_stag = (PH + PHB) / g                      # geometric height (approx)
        z_mass = 0.5 * (z_stag[:, :-1] + z_stag[:, 1:])  # mass level = average of adjacent stag levels
        z_mean = z_mass.mean(axis=(0, 2, 3))         # (bottom_top,) horizontal + temporal average
        info['height'] = z_mean
    ds.close()
    return info


# ==============================================================================
# Spectrum
# ==============================================================================

def radial_spectrum(field):
    """Radially averaged energy spectrum E(k) of a 2D field. field: (H, W)."""
    f = np.fft.fftshift(np.fft.fft2(field))
    power = np.abs(f) ** 2
    H, W = power.shape
    cy, cx = H // 2, W // 2
    y, x = np.ogrid[:H, :W]
    r = np.sqrt((y - cy) ** 2 + (x - cx) ** 2).astype(int)
    k_max = min(cy, cx)
    E = np.zeros(k_max, dtype=np.float64)
    for k in range(k_max):
        mask = (r == k)
        if mask.any():
            E[k] = power[mask].mean()
    return E


def spectral_log_error(pred, target):
    """Log spectral error: normalized ||log(1+E_pred) - log(1+E_true)||_2."""
    errs = []
    C = pred.shape[-1]
    for c in range(C):
        Ep = radial_spectrum(pred[..., c])
        Et = radial_spectrum(target[..., c])
        errs.append(np.mean((np.log1p(Ep) - np.log1p(Et)) ** 2))
    return float(np.mean(errs))


def spectral_log_error_by_band(pred, target, bands=None):
    """
    Band-wise log spectral error, used to localize the source of spec_err (large vs small scale).

    bands: wavenumber segments; the default splits the 64x64 HR patch (Nyquist k=32) into three:
        low  k in [0,8)    wavelength > 8 px (~>8 km, large scale, handled by bilinear)
        mid  k in [8,16)   wavelength 4-8 px (mesoscale)
        high k in [16,32)  wavelength 2-4 px (small scale, the main regime of residual learning)

    Returns dict: {band_name: error} (averaged over channels).
    """
    if bands is None:
        bands = {'low': (0, 8), 'mid': (8, 16), 'high': (16, 32)}
    C = pred.shape[-1]
    out = {name: 0.0 for name in bands}
    for c in range(C):
        Ep = radial_spectrum(pred[..., c])
        Et = radial_spectrum(target[..., c])
        L = min(len(Ep), len(Et))
        for name, (k0, k1) in bands.items():
            k0 = max(0, k0)
            k1 = min(L, k1)
            if k1 <= k0:
                continue
            d = np.log1p(Ep[k0:k1]) - np.log1p(Et[k0:k1])
            out[name] += np.mean(d ** 2)
    for name in out:
        out[name] /= C
    return out


# ==============================================================================
# Single-level evaluation
# ==============================================================================

@torch.no_grad()
def evaluate_level(model, fields_lr_norm, fields_hr_norm, lat_lr, lon_lr,
                   device, patch_size_lr=32, stride_lr=16, upscale=2,
                   batch_size=16):
    """
    Zero-shot inference on a single level; returns a metrics dict.
    fields_lr_norm / fields_hr_norm: (T, 1, Y, X, C), already normalized.
    """
    ds = WRFReconDataset(
        fields_lr_norm, fields_hr_norm, lat_lr, lon_lr,
        patch_size_lr=patch_size_lr, stride_lr=stride_lr, upscale=upscale,
        residual_learning=True,
    )
    loader = torch.utils.data.DataLoader(
        ds, batch_size=batch_size, shuffle=False,
        collate_fn=WRFReconDataset.collate_fn,
    )

    total_l1 = 0.0
    channel_l1 = [0.0] * 4
    true_res_var = 0.0
    pred_res_var = 0.0
    spec_band = {'low': 0.0, 'mid': 0.0, 'high': 0.0}
    spec_count = 0
    n_batches = 0

    for x, y, pos_lst in loader:
        x_model = x.unsqueeze(1).unsqueeze(4).to(device)  # (B,1,32,32,1,4)
        y = y.to(device)
        pos_lst = [p.to(device) for p in pos_lst]

        y_pred = model(x_model, pos_lst)  # (B, 64, 64, 4) residual

        total_l1 += torch.mean(torch.abs(y_pred - y)).item()
        for c in range(4):
            channel_l1[c] += torch.mean(torch.abs(y_pred[..., c] - y[..., c])).item()

        true_res_var += y.var().item()
        pred_res_var += y_pred.var().item()

        # spectral error: computed on "reconstruction = baseline + residual", measuring physical consistency
        x_np = x.cpu().numpy()
        y_np = y.cpu().numpy()
        yp_np = y_pred.cpu().numpy()
        for b in range(x_np.shape[0]):
            baseline = bilinear_upsample_patch(x_np[b], upscale)
            recon = baseline + yp_np[b]          # model reconstruction
            truth = baseline + y_np[b]           # true HR field
            band_err = spectral_log_error_by_band(recon, truth)
            for name in spec_band:
                spec_band[name] += band_err[name]
            spec_count += 1

        n_batches += 1

    n = max(n_batches, 1)
    sc = max(spec_count, 1)
    return {
        'L1': total_l1 / n,
        'L1_U': channel_l1[0] / n,
        'L1_V': channel_l1[1] / n,
        'L1_W': channel_l1[2] / n,
        'L1_P': channel_l1[3] / n,
        'true_res_std': float(np.sqrt(true_res_var / n)),
        'pred_res_std': float(np.sqrt(pred_res_var / n)),
        'spec_low': spec_band['low'] / sc,
        'spec_mid': spec_band['mid'] / sc,
        'spec_high': spec_band['high'] / sc,
        'spec_err': (spec_band['low'] + spec_band['mid'] + spec_band['high']) / (3 * sc),
    }


# ==============================================================================
# Main flow
# ==============================================================================

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True, help='checkpoint path')
    p.add_argument('--nc', required=True, help='HK12.nc path')
    p.add_argument('--levels', default='0,3,6,7,10,14',
                   help='Comma-separated level indices (0-indexed)')
    p.add_argument('--out', default='results/evaluation_by_level')
    p.add_argument('--base_downsample', type=int, default=5)
    p.add_argument('--sub_factor', type=int, default=2, choices=[2, 4, 8],
                   help='Downsampling factor (must match the --sub-factor used in training)')
    p.add_argument('--domain-norm-levels', default='',
                   help='Level indices to normalize domain-wide (not pixelwise), comma-separated, e.g. 10,14')
    args = p.parse_args()

    levels = [int(s) for s in args.levels.split(',')]
    domain_norm_levels = set(
        int(s) for s in args.domain_norm_levels.split(',') if s.strip())
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(args.out, exist_ok=True)

    # derive patch size (consistent with training: HR patch always 64x64)
    patch_size_lr = 64 // args.sub_factor
    stride_lr = patch_size_lr // 2

    print("=" * 70)
    print("Per-level zero-shot test: vertical generalization check")
    print("=" * 70)
    print(f"Device: {device}")
    print(f"Levels: {levels}")
    print(f"Sub factor: {args.sub_factor} (LR patch {patch_size_lr}x{patch_size_lr} "
          f"-> HR 64x64)")

    # ---- model ----
    model = load_model(args.checkpoint, device)

    # ---- level height info ----
    print("\n[1/4] Reading vertical level height info...")
    lvl_info = read_level_info(args.nc)
    nz = None
    if 'eta' in lvl_info:
        nz = len(lvl_info['eta'])
        print(f"  eta values (bottom_top={nz}):")
        for i, e in enumerate(lvl_info['eta']):
            mark = " <- training level" if i == 7 else ""
            print(f"    layer[{i:2d}]: eta={e:.4f}{mark}")
    if 'height' in lvl_info:
        print(f"  Approximate geometric height (m):")
        for i, h in enumerate(lvl_info['height']):
            mark = " <- training level" if i == 7 else ""
            print(f"    layer[{i:2d}]: ~{h:8.1f} m{mark}")
    # ---- load raw data (once) ----
    print("\n[2/4] Loading & preprocessing HK12.nc raw data (once)...")
    t0 = default_timer()
    U_raw, V_raw, W_raw, P_raw, PB_raw, lat2d, lon2d = load_wrf_raw(args.nc)
    U, V, W = destagger_wrf(U_raw, V_raw, W_raw)
    fields = stack_channels(U, V, W, P_raw, PB_raw)   # (T, Z, Y, X, 4)
    print(f"  stacked: {fields.shape}")
    fields_base = downsample_fields(fields, factor=args.base_downsample)
    lat_base, lon_base = downsample_latlon(lat2d, lon2d, factor=args.base_downsample)
    print(f"  base (x{args.base_downsample}): {fields_base.shape} "
          f"[{default_timer()-t0:.0f}s]")

    T, Z, Yb, Xb, C = fields_base.shape
    for l in levels:
        assert 0 <= l < Z, f"level index {l} out of range ({Z} levels, 0-indexed)"

    # ---- per-level evaluation ----
    print(f"\n[3/4] Per-level zero-shot evaluation ({len(levels)} levels)...")
    results = {}
    for l in levels:
        tl = default_timer()
        # select level -> single level (T, 1, Y, X, C)
        f_lvl = fields_base[:, l:l + 1, :, :, :]
        # LR-HR pairing
        f_lr, f_hr, lat_lr, lon_lr = create_lr_hr_pairs(
            f_lvl, lat_base, lon_base, sub_factor=args.sub_factor)
        # per-level independent normalization (critical! upper-level comparison can switch to domain-wide)
        if l in domain_norm_levels:
            pw = []            # domain-wide normalization (upper-level comparison)
            norm_tag = 'domain'
        else:
            pw = [0, 1]        # U/V pixelwise (default)
            norm_tag = 'pixel(U,V)'
        norm = compute_normalization(f_hr, time_indices=None,
                                     pixelwise_channels=pw)
        f_lr_n = normalize_fields(f_lr, norm)
        f_hr_n = normalize_fields(f_hr, norm)
        # inference
        m = evaluate_level(model, f_lr_n, f_hr_n, lat_lr, lon_lr, device,
                           patch_size_lr=patch_size_lr, stride_lr=stride_lr,
                           upscale=args.sub_factor)
        m['level'] = l
        m['norm'] = norm_tag
        m['height'] = float(lvl_info['height'][l]) if 'height' in lvl_info else np.nan
        m['eta'] = float(lvl_info['eta'][l]) if 'eta' in lvl_info else np.nan
        # residual magnitude ratio = pred_std / true_std (near 1 = correct magnitude learned)
        m['res_ratio'] = m['pred_res_std'] / (m['true_res_std'] + 1e-8)
        results[l] = m
        print(f"  layer[{l:2d}] (~{m['height']:7.0f}m) [{m['norm']}] | "
              f"L1={m['L1']:.5f} | ratio={m['res_ratio']:.3f} | "
              f"spec(l/m/h)={m['spec_low']:.4f}/{m['spec_mid']:.4f}/{m['spec_high']:.4f} "
              f"[{default_timer()-tl:.0f}s]")

    # ---- summary & output ----
    print(f"\n[4/4] Summarizing results -> {args.out}/")
    channel_names = ['U', 'V', 'W', 'P']  # consistent with the keys returned by evaluate_level (L1_U/V/W/P)
    summary_path = os.path.join(args.out, 'metrics_summary.txt')
    with open(summary_path, 'w') as f:
        f.write("Per-level zero-shot test results\n")
        f.write(f"checkpoint: {args.checkpoint}\n")
        f.write(f"levels: {levels}\n\n")
        f.write(f"{'layer':>5} {'height(m)':>10} {'eta':>8} {'norm':>11} {'L1':>9} "
                f"{'ratio':>7} {'spec_low':>10} {'spec_mid':>10} {'spec_high':>10}\n")
        f.write("-" * 95 + "\n")
        for l in levels:
            m = results[l]
            f.write(f"{l:5d} {m['height']:10.1f} {m['eta']:8.4f} {m['norm']:>11} "
                    f"{m['L1']:9.5f} {m['res_ratio']:7.3f} "
                    f"{m['spec_low']:10.5f} {m['spec_mid']:10.5f} {m['spec_high']:10.5f}\n")

    # ---- plot ----
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        # font fallback (so any non-ASCII label is not garbled)
        matplotlib.rcParams['font.sans-serif'] = [
            'SimHei', 'Microsoft YaHei', 'WenQuanYi Micro Hei',
            'Noto Sans CJK SC', 'DejaVu Sans']
        matplotlib.rcParams['axes.unicode_minus'] = False

        fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
        lv = [results[l]['level'] for l in levels]

        # left: L1 vs level
        ax = axes[0]
        ax.plot(lv, [results[l]['L1'] for l in levels], 'o-', color='#185FA5',
                label='Total L1')
        for c, cn in enumerate(channel_names):
            key = f'L1_{cn}'
            ax.plot(lv, [results[l][key] for l in levels], 's--', alpha=0.6,
                    label=cn)
        ax.set_xlabel('Vertical level index (0 = near-surface)')
        ax.set_ylabel('L1 (normalized space)')
        ax.set_title('Reconstruction error per level')
        ax.legend()
        ax.grid(alpha=0.3)

        # middle: residual magnitude (true vs predicted)
        ax = axes[1]
        ax.plot(lv, [results[l]['true_res_std'] for l in levels], 'o-',
                color='#185FA5', label='True residual magnitude')
        ax.plot(lv, [results[l]['pred_res_std'] for l in levels], 's--',
                color='#D85A30', label='Predicted residual magnitude')
        ax.set_xlabel('Vertical level index (0 = near-surface)')
        ax.set_ylabel('Residual magnitude (normalized space)')
        ax.set_title('Residual magnitude: true vs predicted')
        ax.legend()
        ax.grid(alpha=0.3)

        # right: band-wise spectral error
        ax = axes[2]
        ax.plot(lv, [results[l]['spec_low'] for l in levels], 'o-',
                color='#185FA5', label='Low freq (k<8)')
        ax.plot(lv, [results[l]['spec_mid'] for l in levels], 's--',
                color='#D85A30', label='Mid freq (8<=k<16)')
        ax.plot(lv, [results[l]['spec_high'] for l in levels], '^:',
                color='#0F6E56', label='High freq (k>=16)')
        ax.set_xlabel('Vertical level index (0 = near-surface)')
        ax.set_ylabel('Log spectral error')
        ax.set_title('Band-wise spectral error')
        ax.legend()
        ax.grid(alpha=0.3)

        plt.tight_layout()
        fig_path = os.path.join(args.out, 'l1_and_residual_vs_level.png')
        plt.savefig(fig_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  Figure saved: {fig_path}")
    except Exception as e:
        print(f"  [WARN] Plotting failed: {e}")

    print(f"\n{'=' * 70}")
    print(f"Done. Results directory: {args.out}/")
    print(f"Interpretation:")
    print(f"  - L1 increasing with height = upper-level failure (large residual that the model cannot learn)")
    print(f"  - res_ratio near 1 = the model correctly learned the residual magnitude at that level")
    print(f"  - upper-level true_res_std near 0 = the upper level itself has a small residual (bilinear is enough)")
    print(f"{'=' * 70}")


if __name__ == '__main__':
    main()
