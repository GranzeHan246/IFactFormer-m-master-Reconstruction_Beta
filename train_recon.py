"""
train_recon.py — training script for the IFactFormer-m reconstruction model (super-resolution).

Key design points:
  1. L1 (MAE) loss — the literature consistently reports sharper predictions with L1 (DownscalingCNN, SRGAN)
  2. Residual learning — the model outputs the residual; HR = bilinear(LR) + model(LR)
  3. Energy-spectrum constraint (ESC) — Jiang 2024: removes non-physical features and preserves the turbulence spectrum
  4. ReduceLROnPlateau — replaces StepLR; meteorological losses drop in a stepwise manner
  5. Gradient clipping — physics-constrained losses can produce large gradients

Data flow (s=2 shown; the script supports sub_factor=2/4/8, HR patch is always 64x64):
  Input:  (B,1,32,32,1,4) — normalized LR patch (s=2; s=4 -> 16x16, s=8 -> 8x8)
  Target: (B,64,64,4)     — residual target (HR - bilinear(LR))
  Output: (B,64,64,4)     — predicted residual
  HR_final = bilinear_upsample(LR) + output
"""

import os
import sys
import yaml
import torch
import torch.nn as nn
import numpy as np
from timeit import default_timer
from scipy.ndimage import zoom

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from wrf_data_loader_recon import create_recon_dataloaders, bilinear_upsample_patch
from libs.model_recon import ReconModel
from libs.utils import dict2namespace, count_params


# ==============================================================================
# Configuration & Utilities
# ==============================================================================

def set_random_seed(seed=1234):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def build_save_dir(config):
    """Create a results directory (auto-numbered)."""
    m = config.model
    t = config.training
    i = 0
    while True:
        save_dir = os.path.join(
            config.log_dir,
            f'recon_d{m.dim}_r{m.n_res_blocks}_up{m.upscale}_b{t.batch_size}_{i}'
        )
        if not os.path.exists(save_dir):
            break
        i += 1
    os.makedirs(save_dir, exist_ok=True)
    return save_dir


class EarlyStopper:
    """Early stopper: stop if the validation loss does not improve within `patience` epochs."""
    def __init__(self, patience=20, min_delta=1e-5):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float('inf')

    def __call__(self, val_loss):
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            return False
        else:
            self.counter += 1
            return self.counter >= self.patience


# ==============================================================================
# Energy-spectrum constraint (ESC)
# ==============================================================================

def compute_radial_spectrum(field):
    """
    Compute the radially averaged power spectrum E(k) of a 2D field.

    Reference: Jiang et al. (2024), Physics of Fluids, 36: 103114
          L_ESC = ||log E_pred(k) - log E_true(k)||^2

    Args:
        field: (B, H, W, C) — residual field (multiple batches/channels allowed)
    Returns:
        E_k: (B, C, n_bins) — radially averaged power spectrum
    """
    B, H, W, C = field.shape
    device = field.device

    # 2D FFT (fftshift centers the DC component so that radial binning by radius is correct)
    fft = torch.fft.fftshift(torch.fft.fft2(field.permute(0, 3, 1, 2)))  # (B, C, H, W)
    power = torch.abs(fft) ** 2

    # radial coordinates
    y = torch.arange(H, device=device).float()
    x = torch.arange(W, device=device).float()
    Y, X = torch.meshgrid(y, x, indexing='ij')
    r = torch.sqrt((Y - H / 2) ** 2 + (X - W / 2) ** 2)

    # radial bins
    r_max = min(H, W) // 2
    n_bins = r_max
    r = r.flatten().long()
    r = torch.clamp(r, 0, n_bins - 1)

    # radial average (accumulate on the last dim via scatter)
    power_flat = power.reshape(B, C, -1)  # (B, C, H*W)
    E_k = torch.zeros(B, C, n_bins, device=device)
    count = torch.zeros(n_bins, device=device)

    for k in range(n_bins):
        mask = (r == k)
        if mask.any():
            E_k[:, :, k] = power_flat[:, :, mask].mean(dim=-1)
            count[k] = mask.sum().float()

    # keep only non-zero bins
    valid = count > 0
    return E_k, valid


def spectral_loss(pred, target, eps=1e-8):
    """
    Energy-spectrum constraint (ESC) loss.

    L = ||log(1 + E_pred(k)) - log(1 + E_true(k))||^2

    log(1+x) avoids log(0) and regularizes the low-energy region.
    """
    E_pred, valid = compute_radial_spectrum(pred)
    E_target, _ = compute_radial_spectrum(target)

    log_pred = torch.log(1.0 + E_pred[:, :, valid])
    log_target = torch.log(1.0 + E_target[:, :, valid])

    return torch.mean((log_pred - log_target) ** 2)


# ==============================================================================
# Training Epoch
# ==============================================================================

def train_epoch(model, loader, optimizer, device, config):
    """
    Single-epoch training.

    Loss = L1 + lambda_spec * L_spectral

    Residual reconstruction flow:
      bilinear = zoom(lr_patch, x2)     <- numpy (CPU), outside collate
      HR = bilinear + model(lr_patch)   <- residual learning
    """
    model.train()
    t_cfg = config.training

    total_loss = 0.0
    total_l1 = 0.0
    total_spec = 0.0
    n_batches = 0
    nan_count = 0

    for x, y, pos_lst in loader:
        # x: (B, 32, 32, 4) — LR patch
        # y: (B, 64, 64, 4) — residual target

        # dimension adaptation: (B,32,32,4) -> (B,1,32,32,1,4)
        x_model = x.unsqueeze(1).unsqueeze(4).to(device)
        y = y.to(device)
        pos_lst = [p.to(device) for p in pos_lst]

        # ---- NaN diagnostics: input (printed for the first batch only) ----
        if n_batches == 0:
            print(f"  [Diag] x_model NaN={torch.isnan(x_model).any().item()}, "
                  f"range=[{x_model.min():.4f},{x_model.max():.4f}]")
            print(f"  [Diag] y NaN={torch.isnan(y).any().item()}, "
                  f"range=[{y.min():.4f},{y.max():.4f}]")

        # forward: the model outputs the residual
        y_pred = model(x_model, pos_lst)  # (B, 64, 64, 4)

        # ---- NaN detection: model output ----
        if torch.isnan(y_pred).any():
            nan_count += 1
            if nan_count <= 5:
                # diagnostic: check the input for outliers (without crashing)
                x_abs = x_model.abs()
                print(f"  [WARN] NaN batch #{n_batches} (total NaN batches so far: {nan_count})")
                print(f"         x max_abs={x_abs.max().item():.2f}, "
                      f"x channel max: {[f'{x_abs[0,:,:,c].max():.2f}' for c in range(4)]}")
            # skip this batch
            continue

        # primary L1 loss
        loss_l1 = torch.mean(torch.abs(y_pred - y))

        # energy-spectrum constraint
        spec_weight = getattr(t_cfg, 'spectral_weight', 0.1)
        if spec_weight > 0:
            loss_spec = spectral_loss(y_pred, y)
            train_loss = loss_l1 + spec_weight * loss_spec
        else:
            loss_spec = torch.tensor(0.0, device=device)
            train_loss = loss_l1

        optimizer.zero_grad()
        train_loss.backward()

        # gradient clipping
        grad_clip = getattr(t_cfg, 'grad_clip', 1.0)
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

        optimizer.step()

        total_loss += train_loss.item()
        total_l1 += loss_l1.item()
        total_spec += loss_spec.item()
        n_batches += 1

    return (total_loss / max(n_batches, 1),
            total_l1 / max(n_batches, 1),
            total_spec / max(n_batches, 1))


# ==============================================================================
# Validation
# ==============================================================================

@torch.no_grad()
def validate(model, loader, device, config):
    """Validation evaluation: L1 + optional spectral constraint."""
    model.eval()
    t_cfg = config.training

    total_l1 = 0.0
    total_spec = 0.0
    n_batches = 0

    for x, y, pos_lst in loader:
        x_model = x.unsqueeze(1).unsqueeze(4).to(device)
        y = y.to(device)
        pos_lst = [p.to(device) for p in pos_lst]

        y_pred = model(x_model, pos_lst)

        if torch.isnan(y_pred).any():
            continue

        loss_l1 = torch.mean(torch.abs(y_pred - y))
        total_l1 += loss_l1.item()

        spec_weight = getattr(t_cfg, 'spectral_weight', 0.1)
        if spec_weight > 0:
            loss_spec = spectral_loss(y_pred, y)
            total_spec += loss_spec.item()

        n_batches += 1

    return total_l1 / max(n_batches, 1), total_spec / max(n_batches, 1)


# ==============================================================================
# Test (full evaluation)
# ==============================================================================

@torch.no_grad()
def evaluate_test(model, loader, device, config, channel_names=None):
    """
    Full test-set evaluation — residual metrics + full-HR metrics.

    Residual metrics: compare the model's residual output directly.
    HR metrics: bilinear(LR) + model residual -> reconstructed full HR, compared with the truth.
    """
    model.eval()

    # upsampling factor (s=2/4/8), read from config.model.upscale to avoid hard-coding x2
    up = getattr(config.model, 'upscale', 2)

    # residual-level metrics
    total_l1_res = 0.0
    total_mse_res = 0.0
    channel_l1_res = [0.0, 0.0, 0.0, 0.0]

    # full-HR-level metrics
    total_l1_hr = 0.0
    total_mse_hr = 0.0
    channel_l1_hr = [0.0, 0.0, 0.0, 0.0]

    if channel_names is None:
        channel_names = ['U', 'V', 'W', 'P_HYD']  # HK12 default; AtmospAIr passes ['T2','U10','V10','Z']
    n_batches = 0

    for x, y_res, pos_lst in loader:
        # x: (B, 32, 32, 4) — LR patch
        # y_res: (B, 64, 64, 4) — residual target

        x_model = x.unsqueeze(1).unsqueeze(4).to(device)
        y_res = y_res.to(device)
        pos_lst = [p.to(device) for p in pos_lst]

        y_pred = model(x_model, pos_lst)  # (B, 64, 64, 4) — residual prediction

        # ---- residual level ----
        total_l1_res += torch.mean(torch.abs(y_pred - y_res)).item()
        total_mse_res += torch.mean((y_pred - y_res) ** 2).item()

        for c in range(4):
            channel_l1_res[c] += torch.mean(
                torch.abs(y_pred[..., c] - y_res[..., c])
            ).item()

        # ---- full-HR level: reconstruct bilinear(LR) + residual ----
        x_np = x.cpu().numpy()
        bilinear_hr = np.stack([
            zoom(x_np[i], (up, up, 1), order=1) for i in range(x_np.shape[0])
        ], axis=0)  # (B, ps*up, ps*up, 4)
        bilinear_hr = torch.from_numpy(bilinear_hr).float().to(device)

        # note: residual target y_res = HR - bilinear(LR), so HR = bilinear + y_res
        hr_pred = bilinear_hr + y_pred     # reconstructed full HR
        hr_true = bilinear_hr + y_res      # true full HR

        total_l1_hr += torch.mean(torch.abs(hr_pred - hr_true)).item()
        total_mse_hr += torch.mean((hr_pred - hr_true) ** 2).item()

        for c in range(4):
            channel_l1_hr[c] += torch.mean(
                torch.abs(hr_pred[..., c] - hr_true[..., c])
            ).item()

        n_batches += 1

    results = {
        # residual metrics
        'L1_residual': total_l1_res / n_batches,
        'MSE_residual': total_mse_res / n_batches,
        # full-HR metrics (the key metrics in the paper)
        'L1_fullHR': total_l1_hr / n_batches,
        'MSE_fullHR': total_mse_hr / n_batches,
    }
    for c, name in enumerate(channel_names):
        results[f'L1_res_{name}'] = channel_l1_res[c] / n_batches
        results[f'L1_HR_{name}']  = channel_l1_hr[c] / n_batches
    return results


# ==============================================================================
# Main
# ==============================================================================

def main():
    set_random_seed(1234)

    # --- Load config ---
    config_path = os.path.join('configs', 'IFactFormer_recon.yml')
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    config = dict2namespace(config)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # --- Save directory ---
    save_dir = build_save_dir(config)
    print(f"Save dir: {save_dir}")

    import shutil
    shutil.copyfile(config_path, os.path.join(save_dir, 'IFactFormer_recon.yml'))

    # ================================================================
    # Data Pipeline
    # ================================================================
    print("\n" + "=" * 60)
    print("Creating WRF Reconstruction Data Pipeline")
    print("=" * 60)

    wd = config.wrf_data
    train_loader, val_loader, test_loader, norm_stats, geo = \
        create_recon_dataloaders(
            nc_path=wd.nc_path,
            base_downsample=wd.base_downsample,
            sub_factor=wd.sub_factor,
            vertical_levels=wd.vertical_levels,
            patch_size_lr=wd.patch_size_lr,
            stride_lr=wd.stride_lr,
            residual_learning=True,
            pixelwise_channels=wd.pixelwise_channels,
            train_time_range=tuple(wd.train_time_range),
            val_time_range=tuple(wd.val_time_range),
            test_time_range=tuple(wd.test_time_range),
            batch_size=config.training.batch_size,
            num_workers=0,
        )

    # ================================================================
    # Model
    # ================================================================
    print("\n" + "=" * 60)
    print("Instantiating IFactFormer-m ReconModel")
    print("=" * 60)

    model = ReconModel(config.model).to(device)
    n_params = count_params(model)
    print(f"Parameters: {n_params:,}")

    # per-module statistics
    enc_p = sum(p.numel() for n, p in model.named_parameters()
                if 'decoder' not in n)
    dec_p = sum(p.numel() for n, p in model.named_parameters()
                if 'decoder' in n)
    print(f"  Encoder: {enc_p:,} ({enc_p / n_params * 100:.1f}%)")
    print(f"  Decoder: {dec_p:,} ({dec_p / n_params * 100:.1f}%)")

    # ================================================================
    # Optimizer & Scheduler (ReduceLROnPlateau)
    # ================================================================
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.training.lr)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=config.training.scheduler_factor,
        patience=config.training.scheduler_patience,
        verbose=True,
    )

    early_stopper = EarlyStopper(patience=30)

    # ================================================================
    # Training Loop
    # ================================================================
    print("\n" + "=" * 60)
    print("Training (L1 + spectral constraint)")
    print("=" * 60)

    log_path = os.path.join(save_dir, 'training_log.txt')
    header = (
        f"Model:       IFactFormer-m ReconModel\n"
        f"Parameters:  {n_params:,}\n"
        f"Train:       {len(train_loader.dataset)} samples\n"
        f"Val:         {len(val_loader.dataset)} samples\n"
        f"Batch size:  {config.training.batch_size}\n"
        f"LR:          {config.training.lr}\n"
        f"Scheduler:   ReduceLROnPlateau (patience="
        f"{config.training.scheduler_patience})\n"
        f"Loss:        L1 + {config.training.spectral_weight}*L_spectral\n"
        f"Grad clip:   {config.training.grad_clip}\n"
        f"{'-' * 50}\n"
    )
    with open(log_path, 'a') as f:
        f.write(header)

    min_val_l1 = float('inf')
    t0 = default_timer()

    for epoch in range(config.training.epochs):
        t_epoch_start = default_timer()

        # train
        train_loss, train_l1, train_spec = train_epoch(
            model, train_loader, optimizer, device, config
        )

        # validate
        val_l1, val_spec = validate(model, val_loader, device, config)

        # learning-rate scheduling
        scheduler.step(val_l1)
        current_lr = optimizer.param_groups[0]['lr']

        t_epoch = default_timer() - t_epoch_start

        # log
        spec_str = f"| spec: {train_spec:.6f}" if train_spec > 1e-8 else ""
        log_line = (
            f"Epoch {epoch:3d}/{config.training.epochs} | "
            f"time: {t_epoch:5.1f}s | "
            f"train: {train_loss:.2e} (L1={train_l1:.2e}){spec_str} | "
            f"val_L1: {val_l1:.2e} | "
            f"lr: {current_lr:.2e}"
        )
        print(log_line)

        with open(log_path, 'a') as f:
            f.write(log_line + '\n')

        # save the best model
        if val_l1 < min_val_l1:
            min_val_l1 = val_l1
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_l1': val_l1,
                'norm_stats': norm_stats,
            }, os.path.join(save_dir, 'checkpoint_best.pth'))
            print(f"  -> Best model (val_L1={val_l1:.6f})")

        # periodic save
        if (epoch + 1) % 20 == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
            }, os.path.join(save_dir, f'checkpoint_{epoch:03d}.pth'))

        # early stopping
        if early_stopper(val_l1):
            print(f"\n  Early stopping at epoch {epoch} "
                  f"(patience={early_stopper.patience})")
            break

    # ================================================================
    # Final Evaluation
    # ================================================================
    t_total = default_timer() - t0
    print(f"\n{'=' * 60}")
    print(f"Training complete!")
    print(f"Total time: {t_total:.1f}s ({t_total / 60:.1f}min)")
    print(f"Best val L1: {min_val_l1:.6f}")
    print(f"Model saved: {save_dir}/checkpoint_best.pth")
    print(f"{'=' * 60}")

    # load the best model for test-set evaluation
    print(f"\nLoading best model for test evaluation...")
    try:
        checkpoint = torch.load(
            os.path.join(save_dir, 'checkpoint_best.pth'),
            map_location=device, weights_only=False
        )
    except TypeError:
        checkpoint = torch.load(
            os.path.join(save_dir, 'checkpoint_best.pth'),
            map_location=device
        )
    model.load_state_dict(checkpoint['model_state_dict'])

    print(f"Testing on held-out data...")
    test_results = evaluate_test(model, test_loader, device, config)

    print(f"\n--- Test Results ---")
    print(f"  Residual metrics (model output quality):")
    print(f"    L1  total: {test_results['L1_residual']:.6f}")
    print(f"    MSE total: {test_results['MSE_residual']:.6f}")
    for c in ['U', 'V', 'W', 'P_HYD']:
        print(f"    L1 {c:6s}: {test_results[f'L1_res_{c}']:.6f}")
    print(f"  Full HR metrics (reconstructed field quality):")
    print(f"    L1  total: {test_results['L1_fullHR']:.6f}")
    print(f"    MSE total: {test_results['MSE_fullHR']:.6f}")
    for c in ['U', 'V', 'W', 'P_HYD']:
        print(f"    L1 {c:6s}: {test_results[f'L1_HR_{c}']:.6f}")

    with open(log_path, 'a') as f:
        f.write(f"\n--- Final Test Results ---\n")
        for k, v in test_results.items():
            f.write(f"  {k}: {v:.6f}\n")

    print(f"\n{'=' * 60}")
    print(f"Done!")
    print(f"{'=' * 60}")


# ==============================================================================
# Quick CPU test
# ==============================================================================

if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--quick', action='store_true',
                   help='Run quick 3-epoch test with synthetic data (no GPU needed)')
    p.add_argument('--epochs', type=int, default=3,
                   help='Quick test epochs')
    args = p.parse_args()

    if args.quick:
        print("=" * 60)
        print("Quick CPU Test — Synthetic Data")
        print("=" * 60)

        import numpy as np
        from types import SimpleNamespace
        from scipy.ndimage import uniform_filter

        # synthetic data — uses grid sizes consistent with the real WRF to ensure patchability
        T, Z, Y_hr, X_hr, C = 4, 1, 180, 128, 4
        np.random.seed(42)
        xg = np.linspace(0, 4 * np.pi, X_hr)
        yg = np.linspace(0, 3 * np.pi, Y_hr)
        Xm, Ym = np.meshgrid(xg, yg)
        fhr = np.zeros((T, Z, Y_hr, X_hr, C), dtype=np.float32)
        fhr[..., 0] = 5 * np.sin(Xm) * np.cos(Ym / 1.5)
        fhr[..., 1] = 3 * np.cos(Xm / 1.3) * np.sin(Ym)
        fhr[..., 2] = 0.5 * np.sin(2 * Xm) * np.cos(2 * Ym)
        fhr[..., 3] = 1e5 + 5000 * np.cos(Xm / 3) * np.cos(Ym / 2)
        for t in range(T):
            fhr[t, 0] += 0.1 * t * np.random.randn(Y_hr, X_hr, C)
        fhr_s = uniform_filter(fhr, size=(1, 1, 2, 2, 1), mode='reflect')
        flr = fhr_s[:, :, ::2, ::2].astype(np.float32)
        Y_lr, X_lr = flr.shape[2:4]
        # correctly construct 2D lat/lon (rather than 1D broadcast)
        lat = np.arange(Y_lr, dtype=np.float32).reshape(-1, 1).repeat(X_lr, axis=1) * 0.01 + 22.0
        lon = np.arange(X_lr, dtype=np.float32).reshape(1, -1).repeat(Y_lr, axis=0) * 0.01 + 113.5

        from wrf_data_loader_recon import (
            compute_normalization, normalize_fields, WRFReconDataset
        )
        np2 = compute_normalization(fhr, time_indices=[0, 1],
                                     pixelwise_channels=[0, 1])
        fn_lr = normalize_fields(flr, np2)
        fn_hr = normalize_fields(fhr, np2)

        ds_train = WRFReconDataset(fn_lr[:2], fn_hr[:2], lat, lon,
                                    patch_size_lr=32, stride_lr=16,
                                    upscale=2, residual_learning=True)
        loader = torch.utils.data.DataLoader(
            ds_train, batch_size=4, shuffle=True,
            collate_fn=WRFReconDataset.collate_fn
        )

        # model
        model_cfg = SimpleNamespace(
            in_dim=4, out_dim=4, in_time_window=1,
            dim=32, dim_head=32, heads=4,  # smaller dim to speed up the test
            depth=1, n_layer=4, model='IFactFormer_m',
            upscale=2, n_res_blocks=4,
            decoder_hidden_dim=32, use_norm=True,
        )
        train_cfg = SimpleNamespace(
            lr=0.001, spectral_weight=0.1, grad_clip=1.0,
        )
        config = SimpleNamespace(model=model_cfg, training=train_cfg)

        device = torch.device("cpu")
        model = ReconModel(model_cfg).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)

        print(f"Model params: {count_params(model):,}")
        print(f"Dataset:      {len(ds_train)} samples")
        print(f"Training {args.epochs} epochs on CPU...")

        for epoch in range(args.epochs):
            tl, tl1, ts = train_epoch(model, loader, optimizer, device, config)
            print(f"  Epoch {epoch + 1}: loss={tl:.4f} (L1={tl1:.4f}, "
                  f"spec={ts:.4f})")

        print("\nQuick test passed!")
    else:
        main()
