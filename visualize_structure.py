"""
visualize_structure.py — Verify high-level "structural distortion".

Background: band-wise spectral analysis found that the high-level (free-atmosphere)
spec_high increases sharply, and the log1p metric effect has been ruled out; the
suspicion is that the high-frequency residual the model generates has the right
magnitude but wrong spatial location.

Verification method: pick several representative patches for a given level and draw
three columns side by side:
  [1] True residual   = target HR - bilinear(LR) (the real high-frequency detail)
  [2] Pred residual   = model output (the high-frequency detail the model generates)
  [3] Residual error  = Pred - True (clear spatial structure -> structural distortion;
                                      near white noise -> random error only)

Judgment:
  - Error map is "random white noise" -> the model's high-frequency detail is basically
    correct, with only random error
  - Error map shows "clear spatial structure" (ripples / patches correlated with the true
    residual) -> structural distortion confirmed

Usage (GPU server):
  python visualize_structure.py \
      --checkpoint results/hk12_transfer/checkpoint_best.pth \
      --nc /path/to/HK12.nc \
      --level 14 --out results/structure_check
"""

import os, sys, argparse
import numpy as np
import torch
from types import SimpleNamespace

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from wrf_data_loader_recon import (
    load_wrf_raw, destagger_wrf, stack_channels, downsample_fields,
    downsample_latlon, create_lr_hr_pairs, compute_normalization,
    normalize_fields, bilinear_upsample_patch, WRFReconDataset,
)
from libs.model_recon import ReconModel


def load_model(checkpoint_path, device):
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    sd = ckpt['model_state_dict']
    config = SimpleNamespace(
        in_dim=4, out_dim=4, in_time_window=1,
        dim=64, dim_head=64, heads=5,
        depth=1, n_layer=8, model='IFactFormer_m',
        upscale=2, n_res_blocks=8,
        decoder_hidden_dim=64, use_norm=True,
    )
    model = ReconModel(config).to(device)
    model.load_state_dict(sd)
    model.eval()
    return model


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--nc', required=True)
    p.add_argument('--level', type=int, default=14, help='Layer index to visualize')
    p.add_argument('--out', default='results/structure_check')
    p.add_argument('--n-patches', type=int, default=3,
                   help='Number of patches to pick (top-N by true-residual energy)')
    args = p.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(args.out, exist_ok=True)

    print("=" * 70)
    print(f"Structural-distortion verification: layer[{args.level}]")
    print("=" * 70)

    # ---- Model ----
    model = load_model(args.checkpoint, device)

    # ---- Data (single layer) ----
    print(f"\nLoading HK12.nc and selecting layer {args.level}...")
    U_raw, V_raw, W_raw, P_raw, PB_raw, lat2d, lon2d = load_wrf_raw(args.nc)
    U, V, W = destagger_wrf(U_raw, V_raw, W_raw)
    fields = stack_channels(U, V, W, P_raw, PB_raw)
    fields_base = downsample_fields(fields, factor=5)
    lat_base, lon_base = downsample_latlon(lat2d, lon2d, factor=5)
    Z = fields_base.shape[1]
    assert 0 <= args.level < Z, f"layer {args.level} out of range (total {Z} layers)"

    f_lvl = fields_base[:, args.level:args.level + 1, :, :, :]
    f_lr, f_hr, lat_lr, lon_lr = create_lr_hr_pairs(
        f_lvl, lat_base, lon_base, sub_factor=2)
    norm = compute_normalization(f_hr, time_indices=None, pixelwise_channels=[0, 1])
    f_lr_n = normalize_fields(f_lr, norm)
    f_hr_n = normalize_fields(f_hr, norm)

    ds = WRFReconDataset(f_lr_n, f_hr_n, lat_lr, lon_lr,
                         patch_size_lr=32, stride_lr=16, upscale=2,
                         residual_learning=True)
    loader = torch.utils.data.DataLoader(
        ds, batch_size=16, shuffle=False, collate_fn=WRFReconDataset.collate_fn)

    # ---- Inference: collect the residual of all patches ----
    print("Running inference...")
    all_lr, all_true_res, all_pred_res = [], [], []
    with torch.no_grad():
        for x, y, pos_lst in loader:
            x_model = x.unsqueeze(1).unsqueeze(4).to(device)
            y = y.to(device)
            pos_lst = [p.to(device) for p in pos_lst]
            y_pred = model(x_model, pos_lst)
            all_lr.append(x.cpu().numpy())
            all_true_res.append(y.cpu().numpy())
            all_pred_res.append(y_pred.cpu().numpy())
    lr_all = np.concatenate(all_lr, axis=0)           # (N, 32, 32, 4)
    true_res = np.concatenate(all_true_res, axis=0)   # (N, 64, 64, 4)
    pred_res = np.concatenate(all_pred_res, axis=0)   # (N, 64, 64, 4)

    # ---- Select the top-N patches by true-residual energy ----
    energy = (true_res ** 2).mean(axis=(1, 2, 3))
    top_idx = np.argsort(energy)[::-1][:args.n_patches]

    # ---- Plotting ----
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    ch_names = ['U', 'V', 'W', 'P_HYD']
    for i, idx in enumerate(top_idx):
        fig, axes = plt.subplots(4, 3, figsize=(12, 14))
        for r in range(4):
            tr = true_res[idx, :, :, r]
            pr = pred_res[idx, :, :, r]
            err = pr - tr
            vmax = max(np.abs(tr).max(), np.abs(pr).max())

            ax = axes[r, 0]
            im = ax.imshow(tr, cmap='RdBu_r', origin='lower', vmin=-vmax, vmax=vmax)
            if r == 0:
                ax.set_title('True residual (real detail)', fontsize=11, fontweight='bold')
            if i == 0:
                ax.set_ylabel(ch_names[r], fontsize=11)
            ax.set_xticks([]); ax.set_yticks([])
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

            ax = axes[r, 1]
            im = ax.imshow(pr, cmap='RdBu_r', origin='lower', vmin=-vmax, vmax=vmax)
            if r == 0:
                ax.set_title('Pred residual (model detail)', fontsize=11, fontweight='bold')
            ax.set_xticks([]); ax.set_yticks([])
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

            ax = axes[r, 2]
            e_vmax = np.abs(err).max()
            im = ax.imshow(err, cmap='coolwarm', origin='lower',
                           vmin=-e_vmax, vmax=e_vmax)
            if r == 0:
                ax.set_title('Residual error (Pred - True)', fontsize=11, fontweight='bold')
            ax.set_xticks([]); ax.set_yticks([])
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        plt.suptitle(f'Layer {args.level} — patch #{idx} '
                     f'(true-residual energy rank #{i+1})',
                     fontsize=14, fontweight='bold')
        plt.tight_layout()
        out_path = os.path.join(args.out, f'structure_layer{args.level}_patch{idx}.png')
        plt.savefig(out_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  Saved: {out_path}")

    print(f"\nDone. Results in {args.out}/")
    print("Interpretation: if the third-column error map shows clear spatial structure "
          "(not white noise), 'structural distortion' is confirmed;")
    print("if it is close to random noise, the high-level high frequency contains only "
          "random error, not systematic distortion.")


if __name__ == '__main__':
    main()
