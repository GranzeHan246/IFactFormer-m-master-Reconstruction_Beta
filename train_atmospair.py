"""
train_atmospair.py — AtmospAIr training entry point for the reconstruction model.

Shares the core training logic with train_recon.py; only the data source differs.

Usage:
  python train_atmospair.py /path/to/atmospair.zarr

Key parameters:
  - the constants at the top of the script can be edited directly (MODEL_TYPE / SUB_FACTOR / MODEL_FNO_MODES etc.)
  - or overridden via CLI: --model-type --sub-factor --fno-modes --fno-layers
    --epochs --max-train-samples --resume
  max_train_samples: max training samples per epoch (None=all, 30000 for the formal comparison)
  stride_lr:        patch sliding-window stride (auto-derived: s=2:16 -> s=4:8 -> s=8:4, keeping 50% overlap)
"""

import os, sys
import yaml
import torch
import numpy as np
from timeit import default_timer

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from atmospair_data_loader import create_atmospair_dataloaders
from libs.model_baselines import build_model, count_params_real
from train_recon import (train_epoch, validate, evaluate_test,
                          EarlyStopper, set_random_seed)


# ======================================================================
# Edit the AtmospAIr training parameters below
# ======================================================================

# --- data pipeline ---
MAX_TRAIN_SAMPLES = 30000    # max samples per epoch (formal comparison: 30K; None=all)
STRIDE_LR         = 16       # s=2 sliding-window stride (50% overlap); auto-derived: s=4 -> 8, s=8 -> 4
# HR patch is always 64x64 = PATCH_SIZE_LR x SUB_FACTOR
#   s=2 (LR32 -> HR64): PATCH_SIZE_LR=32, SUB_FACTOR=2
#   s=4 (LR16 -> HR64): PATCH_SIZE_LR=16, SUB_FACTOR=4
#   s=8 (LR8  -> HR64): PATCH_SIZE_LR=8,  SUB_FACTOR=8  <- change both together
PATCH_SIZE_LR     = 32
SUB_FACTOR        = 2
BATCH_SIZE        = 16
CACHE_DIR         = "./cache"  # cache directory: ~50min first run -> seconds afterwards (None=no cache)

# --- model type (comparison experiment: ifformer | cnn | fno) ---
MODEL_TYPE        = "ifformer"

# --- channel selection ---
# T2=0, U10=1, V10=2, Z_lowest=31
CHANNEL_INDICES   = [0, 1, 2, 31]

# --- model ---
MODEL_DIM         = 64         # 48 was unstable -> 64: consistent with the original IFactFormer paper, verified zero NaN
MODEL_N_LAYER     = 8          # IFactFormer factorized layers
MODEL_N_RESBLOCK  = 8          # decoder residual blocks (shared by all three architectures)
MODEL_N_CNNBLOCK  = 7          # CNN encoder residual blocks (aligned at ~515K params)
MODEL_FNO_MODES   = 4          # FNO spectral modes
MODEL_FNO_LAYERS  = 2          # FNO spectral-convolution layers

# --- training ---
EPOCHS            = 30
LR                = 0.0005
SPECTRAL_WEIGHT   = 0.1
GRAD_CLIP         = 1.0
SCHEDULER_PATIENCE = 10

# --- time split ---
TRAIN_YEARS       = (2007, 2014)
VAL_YEARS         = (2014, 2015)
TEST_YEARS        = (2015, 2016)


# ======================================================================
# Main
# ======================================================================

def build_save_dir(base="results"):
    tag = f"atmospair_{MODEL_TYPE}_s{SUB_FACTOR}_d{MODEL_DIM}"
    i = 0
    while True:
        d = os.path.join(base, f"{tag}_{i}")
        if not os.path.exists(d): break
        i += 1
    os.makedirs(d, exist_ok=True)
    return d


def _safe_load(path, device):
    """Load a checkpoint, compatible with torch 1.x (no weights_only) and 2.x."""
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def _save_checkpoint(save_dir, name, epoch, min_val_l1, model, optimizer,
                     scheduler, early_stopper, norm_params):
    """Save the full training state (model+optimizer+scheduler+early-stopper+normalization+arch config),
    for resuming training and final evaluation."""
    ckpt = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'min_val_l1': min_val_l1,
        'val_l1': min_val_l1,
        'early_stopper': {'best_loss': early_stopper.best_loss,
                          'counter': early_stopper.counter},
        'norm_params': norm_params,
        'model_type': MODEL_TYPE,
        'config': {
            'dim': MODEL_DIM, 'n_layer': MODEL_N_LAYER,
            'n_res_blocks': MODEL_N_RESBLOCK,
            'n_cnn_blocks': MODEL_N_CNNBLOCK,
            'fno_modes': MODEL_FNO_MODES, 'fno_layers': MODEL_FNO_LAYERS,
            'upscale': SUB_FACTOR,
        },
    }
    torch.save(ckpt, os.path.join(save_dir, name))


def main(zarr_path, resume_path=None):
    set_random_seed(1234)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # on resume, reuse the directory of the original checkpoint to keep logs and archives continuous
    if resume_path is not None:
        save_dir = os.path.dirname(os.path.abspath(resume_path))
    else:
        save_dir = build_save_dir()
    print(f"Save dir: {save_dir}")

    # ===== Resume config restoration (must precede the data pipeline to keep data/model/archive consistent) =====
    global MODEL_TYPE, SUB_FACTOR, PATCH_SIZE_LR
    global MODEL_DIM, MODEL_N_LAYER, MODEL_N_RESBLOCK
    global MODEL_N_CNNBLOCK, MODEL_FNO_MODES, MODEL_FNO_LAYERS
    resume_meta = None
    if resume_path is not None:
        resume_meta = _safe_load(resume_path, device)
        MODEL_TYPE = resume_meta.get('model_type', MODEL_TYPE)
        _c = resume_meta.get('config', {})
        if 'upscale' in _c:
            SUB_FACTOR = _c['upscale']
            PATCH_SIZE_LR = 64 // SUB_FACTOR
        MODEL_DIM = _c.get('dim', MODEL_DIM)
        MODEL_N_LAYER = _c.get('n_layer', MODEL_N_LAYER)
        MODEL_N_RESBLOCK = _c.get('n_res_blocks', MODEL_N_RESBLOCK)
        MODEL_N_CNNBLOCK = _c.get('n_cnn_blocks', MODEL_N_CNNBLOCK)
        MODEL_FNO_MODES = _c.get('fno_modes', MODEL_FNO_MODES)
        MODEL_FNO_LAYERS = _c.get('fno_layers', MODEL_FNO_LAYERS)
        print(f"  [Resume] arch={MODEL_TYPE}, upscale={SUB_FACTOR}, "
              f"dim={MODEL_DIM}, n_layer={MODEL_N_LAYER}, "
              f"n_res={MODEL_N_RESBLOCK}")

    # ===== Data =====
    print("\n" + "=" * 60)
    print("AtmospAIr Data Pipeline")
    print("=" * 60)

    # stride auto-derived: keep 50% overlap (s=2:16, s=4:8), consistent with compare_architectures.py
    stride_lr = STRIDE_LR // (SUB_FACTOR // 2)

    train_loader, val_loader, test_loader, norm_params = \
        create_atmospair_dataloaders(
            zarr_path=zarr_path,
            channel_indices=CHANNEL_INDICES,
            sub_factor=SUB_FACTOR,
            patch_size_lr=PATCH_SIZE_LR,
            stride_lr=stride_lr,
            residual_learning=True,
            train_years=TRAIN_YEARS,
            val_years=VAL_YEARS,
            test_years=TEST_YEARS,
            batch_size=BATCH_SIZE,
            max_train_samples=MAX_TRAIN_SAMPLES,
            num_workers=2,
            prefetch_factor=2,
            cache_dir=CACHE_DIR,
        )

    # ---- NaN diagnostics: check the first batch from the pipeline ----
    print("\n" + "=" * 60)
    print("NaN Diagnostics — Checking first batch")
    print("=" * 60)
    x_check, y_check, pos_check = next(iter(train_loader))
    for tag, arr in [("x (LR input)", x_check), ("y (target)", y_check)]:
        n_nan = torch.isnan(arr).sum().item()
        n_inf = torch.isinf(arr).sum().item()
        print(f"  {tag}: shape={list(arr.shape)}, "
              f"NaN={n_nan}, Inf={n_inf}, "
              f"min={arr.min().item():.4f}, max={arr.max().item():.4f}")
    for i, p in enumerate(pos_check):
        n_nan = torch.isnan(p).sum().item()
        print(f"  pos[{i}]: shape={list(p.shape)}, NaN={n_nan}, "
              f"min={p.min().item():.4f}, max={p.max().item():.4f}")
    any_bad = any(torch.isnan(arr).any() or torch.isinf(arr).any()
                  for arr in [x_check, y_check] + pos_check)
    if any_bad:
        raise RuntimeError("NaN/Inf detected in data pipeline output!")
    print("  OK: First batch clean\n")

    # ===== Model =====
    print("\n" + "=" * 60)
    print("Instantiating model")
    print("=" * 60)

    # on resume, read the architecture type from the checkpoint first to avoid building
    # the wrong model (which would cause state_dict key mismatches)
    from types import SimpleNamespace
    cfg = SimpleNamespace(
        in_dim=4, out_dim=4, in_time_window=1,
        dim=MODEL_DIM, dim_head=MODEL_DIM, heads=5,
        depth=1, n_layer=MODEL_N_LAYER, model='IFactFormer_m',
        upscale=SUB_FACTOR, n_res_blocks=MODEL_N_RESBLOCK,
        decoder_hidden_dim=MODEL_DIM, use_norm=True,
        n_cnn_blocks=MODEL_N_CNNBLOCK,
        fno_modes=MODEL_FNO_MODES, fno_layers=MODEL_FNO_LAYERS,
    )
    model = build_model(MODEL_TYPE, cfg).to(device)

    def _cnt(ps):
        # complex params counted 2x (real + imag), reflecting true capacity
        return sum(p.numel() * (2 if p.is_complex() else 1) for p in ps)

    n = count_params_real(model)
    enc = _cnt(p for name, p in model.named_parameters() if 'decoder' not in name)
    dec = _cnt(p for name, p in model.named_parameters() if 'decoder' in name)
    print(f"Model type: {MODEL_TYPE}")
    print(f"Params: {n:,} ({enc:,} enc + {dec:,} dec)")

    # ===== Optimizer =====
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5,
        patience=SCHEDULER_PATIENCE, verbose=True,
    )
    early_stopper = EarlyStopper(patience=30)

    # ===== Resume (checkpoint resumption) =====
    start_epoch = 0
    min_val_l1 = float('inf')
    if resume_meta is not None:
        ckpt = resume_meta
        model.load_state_dict(ckpt['model_state_dict'])
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        if 'scheduler_state_dict' in ckpt:
            scheduler.load_state_dict(ckpt['scheduler_state_dict'])
        start_epoch = ckpt.get('epoch', -1) + 1
        min_val_l1 = ckpt.get('min_val_l1', ckpt.get('val_l1', float('inf')))
        es = ckpt.get('early_stopper')
        if es:
            early_stopper.best_loss = es.get('best_loss', float('inf'))
            early_stopper.counter = es.get('counter', 0)
        print(f"  Resumed: last epoch={ckpt.get('epoch')}, "
              f"min_val_l1={min_val_l1:.6f}, continuing from epoch {start_epoch}")

    # ===== Training config =====
    train_cfg = SimpleNamespace(lr=LR, spectral_weight=SPECTRAL_WEIGHT,
                                 grad_clip=GRAD_CLIP)
    config = SimpleNamespace(model=cfg, training=train_cfg)

    # ===== Train =====
    print("\n" + "=" * 60)
    print(f"Training (L1 + {SPECTRAL_WEIGHT}*L_spectral)")
    print(f"Max samples/epoch: {MAX_TRAIN_SAMPLES or 'ALL'} | "
          f"Batches: {len(train_loader)}")
    print("=" * 60)

    # ---- NaN auto-detection ----
    torch.autograd.set_detect_anomaly(True)
    print("  PyTorch anomaly detection: ON\n")

    log_path = os.path.join(save_dir, 'training_log.txt')
    with open(log_path, 'a') as f:
        if resume_path is not None:
            f.write(f"\n{'=' * 50}\n")
            f.write(f"Resumed from {os.path.basename(resume_path)}, "
                    f"continuing at epoch {start_epoch}/{EPOCHS}\n")
            f.write(f"{'=' * 50}\n")
        else:
            f.write(f"Dataset:     AtmospAIr\n")
            f.write(f"Model type:  {MODEL_TYPE}\n")
            f.write(f"Sub factor:  {SUB_FACTOR}\n")
            f.write(f"Channels:    {norm_params['names']}\n")
            f.write(f"Params:      {n:,}\n")
            f.write(f"Train:       {len(train_loader.dataset):,} samples\n")
            f.write(f"Val:         {len(val_loader.dataset):,} samples\n")
            f.write(f"Batch size:  {BATCH_SIZE}\n")
            f.write(f"LR:          {LR}\n")
            f.write(f"Spectral w:  {SPECTRAL_WEIGHT}\n")
            f.write(f"Grad clip:   {GRAD_CLIP}\n")
            f.write(f"Max_train:   {MAX_TRAIN_SAMPLES or 'all'}\n")
            f.write(f"{'-' * 50}\n")

    t0 = default_timer()

    for epoch in range(start_epoch, EPOCHS):
        t_ep = default_timer()
        tl, tl1, ts = train_epoch(model, train_loader, optimizer,
                                   device, config)
        vl1, vs = validate(model, val_loader, device, config)
        scheduler.step(vl1)
        lr_now = optimizer.param_groups[0]['lr']
        dt = default_timer() - t_ep

        spec_s = f"| spec: {ts:.4f}" if ts > 1e-8 else ""
        line = (f"Ep {epoch:3d}/{EPOCHS} | {dt:4.1f}s | "
                f"tr={tl:.2e} (L1={tl1:.2e}){spec_s} | "
                f"vl={vl1:.2e} | lr={lr_now:.2e}")
        print(line)

        with open(log_path, 'a') as f:
            f.write(line + '\n')

        if vl1 < min_val_l1:
            min_val_l1 = vl1
            _save_checkpoint(save_dir, 'checkpoint_best.pth', epoch, min_val_l1,
                             model, optimizer, scheduler, early_stopper,
                             norm_params)
            print(f"  -> Best (vl={vl1:.6f})")

        # archive the full state every epoch, so training can resume from here after an interruption
        _save_checkpoint(save_dir, 'checkpoint_latest.pth', epoch, min_val_l1,
                         model, optimizer, scheduler, early_stopper,
                         norm_params)

        if (epoch + 1) % 20 == 0:
            torch.save({'epoch': epoch, 'model_state_dict': model.state_dict()},
                       os.path.join(save_dir, f'checkpoint_{epoch:03d}.pth'))

        if early_stopper(vl1):
            print(f"Early stop at epoch {epoch}")
            break

    # ===== Test =====
    print(f"\nTotal time: {default_timer()-t0:.0f}s | Best vl: {min_val_l1:.6f}")
    print(f"Loading best model...")
    ckpt_path = os.path.join(save_dir, 'checkpoint_best.pth')
    ckpt = _safe_load(ckpt_path, device)
    model.load_state_dict(ckpt['model_state_dict'])
    channel_names = norm_params['names']   # ['T2','U10','V10','Z']
    results = evaluate_test(model, test_loader, device, config, channel_names)
    print(f"\n--- Test ---")
    print(f"  Residual L1={results['L1_residual']:.6f} "
          f"MSE={results['MSE_residual']:.6f}")
    print(f"  Full HR  L1={results['L1_fullHR']:.6f} "
          f"MSE={results['MSE_fullHR']:.6f}")
    for c in channel_names:
        k = f'L1_res_{c}'
        if k in results:
            print(f"  {c:6s}: {results[k]:.6f}")

    with open(log_path, 'a') as f:
        f.write(f"\n--- Test ---\n")
        for k,v in results.items():
            f.write(f"  {k}: {v:.6f}\n")
    print("Done!")


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('zarr_path', help='Path to atmospair.zarr')
    p.add_argument('--model-type', choices=['ifformer', 'cnn', 'fno'],
                   default=None, help='override MODEL_TYPE')
    p.add_argument('--sub-factor', type=int, choices=[2, 4, 8], default=None,
                   help='override SUB_FACTOR (downsampling factor)')
    p.add_argument('--patch-size-lr', type=int, default=None,
                   help='override PATCH_SIZE_LR (auto-derived as 64//SUB_FACTOR by default)')
    p.add_argument('--epochs', type=int, default=None,
                   help='override EPOCHS (for quick smoke tests, e.g. 1)')
    p.add_argument('--max-train-samples', type=int, default=None,
                   help='override MAX_TRAIN_SAMPLES (for quick smoke tests, e.g. 2000)')
    p.add_argument('--resume', type=str, default=None,
                   help='resume from a checkpoint (e.g. results/xxx/checkpoint_latest.pth)')
    p.add_argument('--fno-modes', type=int, default=None,
                   help='override MODEL_FNO_MODES (FNO spectral modes, for modes-sweep)')
    p.add_argument('--fno-layers', type=int, default=None,
                   help='override MODEL_FNO_LAYERS (FNO spectral-convolution layers)')
    args = p.parse_args()

    if args.model_type is not None:
        MODEL_TYPE = args.model_type
    if args.sub_factor is not None:
        SUB_FACTOR = args.sub_factor
        if args.patch_size_lr is None:
            PATCH_SIZE_LR = 64 // SUB_FACTOR   # keep HR patch at 64
    if args.patch_size_lr is not None:
        PATCH_SIZE_LR = args.patch_size_lr
    if args.epochs is not None:
        EPOCHS = args.epochs
    if args.max_train_samples is not None:
        MAX_TRAIN_SAMPLES = args.max_train_samples
    if args.fno_modes is not None:
        MODEL_FNO_MODES = args.fno_modes
    if args.fno_layers is not None:
        MODEL_FNO_LAYERS = args.fno_layers

    # consistency check: HR patch = PATCH_SIZE_LR x SUB_FACTOR must equal 64
    assert PATCH_SIZE_LR * SUB_FACTOR == 64, \
        f"HR patch must be 64, got {PATCH_SIZE_LR}x{SUB_FACTOR}=" \
        f"{PATCH_SIZE_LR * SUB_FACTOR}"

    main(args.zarr_path, args.resume)
