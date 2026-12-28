"""
finetune_hk12.py — cross-region generalization validation.

Experiment design:
  A (baseline):  random initialization -> train on HK12.nc
  B (transfer):  load the AtmospAIr pretrained encoder -> fine-tune the decoder -> train on HK12.nc

Comparison metrics:
  convergence speed (epochs to reach the same val L1) and final accuracy.

Usage:
  python finetune_hk12.py --checkpoint results/atmospair_d64_s16_5/checkpoint_best.pth
"""

import os, sys, argparse, yaml
import numpy as np
import torch
import torch.nn as nn
from timeit import default_timer

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from wrf_data_loader_recon import create_recon_dataloaders
from libs.model_baselines import (
    build_model, load_model_from_checkpoint, count_params_real)
from train_recon import train_epoch, validate, evaluate_test


def _make_config(upscale=2):
    """Build the model config shared by all three architectures (SimpleNamespace)."""
    from types import SimpleNamespace
    return SimpleNamespace(
        in_dim=4, out_dim=4, in_time_window=1,
        dim=64, dim_head=64, heads=5,
        depth=1, n_layer=8, model='IFactFormer_m',
        upscale=upscale, n_res_blocks=8,
        decoder_hidden_dim=64, use_norm=True,
        n_cnn_blocks=7, fno_modes=4, fno_layers=2,
    )


def _config_dict(upscale=2):
    """Config dict for checkpoint archival (used by load_model_from_checkpoint to infer)."""
    return {
        'dim': 64, 'n_layer': 8, 'n_res_blocks': 8,
        'n_cnn_blocks': 7, 'fno_modes': 4, 'fno_layers': 2,
        'upscale': upscale,
    }


def build_model_from_scratch(device, model_type='ifformer', upscale=2):
    """Initialize from scratch (baseline), supporting multiple architectures and scales."""
    config = _make_config(upscale)
    model = build_model(model_type, config).to(device)
    n = count_params_real(model)
    print(f"  Model type: {model_type} (s={upscale}) | params: {n:,}")
    return model, config


def build_model_transfer(checkpoint_path, device, model_type='ifformer',
                         freeze_encoder=True, upscale=2):
    """Load the AtmospAIr pretrained encoder, randomly initialize the decoder (multi-architecture).

    The encoder key prefix is common to all three architectures: IFactFormer uses `to_in`/`encoder`,
    CNN/FNO use `encoder`. If the pretrained architecture/scale does not match the new model (e.g.
    different FNO modes), the corresponding keys are skipped due to shape mismatch and degrade to
    from-scratch initialization.
    """
    # --- load the pretrained model (auto-detect architecture), take its encoder weights ---
    pretrained, _p_cfg, p_type = load_model_from_checkpoint(checkpoint_path, device)
    pretrained_sd = pretrained.state_dict()

    # --- build a new HK12 model (same architecture) ---
    config = _make_config(upscale)
    model = build_model(model_type, config).to(device)
    model_sd = model.state_dict()

    # --- load encoder weights ---
    enc_keys = [k for k in pretrained_sd
                if k.startswith('to_in') or k.startswith('encoder')]
    transfer_info = []
    for k in enc_keys:
        if k in model_sd and model_sd[k].shape == pretrained_sd[k].shape:
            model_sd[k] = pretrained_sd[k]
            transfer_info.append(k)

    model.load_state_dict(model_sd)

    # --- freeze the encoder ---
    if freeze_encoder:
        for name, param in model.named_parameters():
            if any(name.startswith(p) for p in ['to_in', 'encoder']):
                param.requires_grad = False

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = count_params_real(model)

    print(f"  Transferred {len(transfer_info)} encoder params "
          f"(pretrained type={p_type})")
    print(f"  Freeze encoder: {freeze_encoder}")
    print(f"  Trainable: {trainable:,} / {total:,} ({trainable/total*100:.1f}%)")
    if len(transfer_info) == 0:
        print("  [WARN] 0 encoder params transferred — architecture/scale mismatch, "
              "degrading to from-scratch initialization")

    return model, config


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', default=None,
                   help='AtmospAIr checkpoint path (required in transfer mode, ignored in baseline mode)')
    p.add_argument('--nc', default=None,
                   help='HK12.nc path (default from config)')
    p.add_argument('--model-type', default='ifformer',
                   choices=['ifformer', 'cnn', 'fno'],
                   help='Model architecture (ifformer/cnn/fno)')
    p.add_argument('--levels', default='7',
                   help='Training level indices, comma-separated (e.g. 0,3,6,7,10,14 for multi-level)')
    p.add_argument('--sub-factor', type=int, default=2,
                   choices=[2, 4, 8],
                   help='Downsampling factor (LR->HR upsampling ratio, HR patch always 64x64)')
    p.add_argument('--freeze', type=int, default=1,
                   help='1=freeze encoder, 0=finetune all')
    p.add_argument('--epochs', type=int, default=30,
                   help='Training epochs')
    p.add_argument('--baseline', action='store_true',
                   help='Run from-scratch baseline instead of transfer')
    p.add_argument('--lr', type=float, default=0.0005)
    args = p.parse_args()

    if not args.baseline and not args.checkpoint:
        p.error('--checkpoint is required in transfer mode (or use --baseline)')

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # parse training levels (multi-level joint training)
    levels = [int(s) for s in args.levels.split(',')]
    print(f"Training levels: {levels} "
          f"({'multi-level' if len(levels) > 1 else 'single-level'})")

    # derive patch size (HR patch always 64x64 = patch_size_lr x sub_factor)
    patch_size_lr = 64 // args.sub_factor
    stride_lr = patch_size_lr // 2   # 50% overlap
    print(f"Sub factor: {args.sub_factor} | LR patch {patch_size_lr}x{patch_size_lr} "
          f"-> HR {64}x{64} (stride={stride_lr})")

    # ---- Data ----
    nc_path = args.nc or (yaml.safe_load(
        open('configs/IFactFormer_recon.yml'))['wrf_data']['nc_path'])
    print(f"\nLoading HK12.nc from {nc_path}...")
    train_loader, val_loader, test_loader, norm_stats, geo = \
        create_recon_dataloaders(
            nc_path=nc_path, base_downsample=5, sub_factor=args.sub_factor,
            vertical_levels=levels, patch_size_lr=patch_size_lr,
            stride_lr=stride_lr,
            residual_learning=True, pixelwise_channels=[0, 1],
            batch_size=8, train_time_range=(0,8),
            val_time_range=(8,9), test_time_range=(9,10),
        )

    # ---- Model ----
    suffix = (args.model_type
              + ('_multilevel' if len(levels) > 1 else '')
              + f'_s{args.sub_factor}')
    if args.baseline:
        print(f"\n{'='*60}")
        print(f"BASELINE: Train {args.model_type} (s={args.sub_factor}) "
              f"from scratch on HK12.nc")
        print(f"{'='*60}")
        model, config = build_model_from_scratch(
            device, args.model_type, upscale=args.sub_factor)
        save_dir = f'results/hk12_baseline_{suffix}'
    else:
        print(f"\n{'='*60}")
        print(f"TRANSFER: AtmospAIr {args.model_type} encoder -> HK12.nc decoder")
        print(f"{'='*60}")
        model, config = build_model_transfer(
            args.checkpoint, device, model_type=args.model_type,
            freeze_encoder=bool(args.freeze), upscale=args.sub_factor)
        save_dir = f'results/hk12_transfer_{suffix}'
    os.makedirs(save_dir, exist_ok=True)

    # ---- Optimizer ----
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=10, verbose=True)

    # ---- Training config ----
    from types import SimpleNamespace
    train_cfg = SimpleNamespace(lr=args.lr, spectral_weight=0.1, grad_clip=1.0)
    config = SimpleNamespace(model=config, training=train_cfg)

    # ---- Train ----
    print(f"\nTraining {args.epochs} epochs...")
    log_path = os.path.join(save_dir, 'training_log.txt')
    with open(log_path, 'a') as f:
        f.write(f"Mode: {'baseline' if args.baseline else 'transfer'}\n")
        f.write(f"Model type: {args.model_type}\n")
        f.write(f"Training levels: {levels}\n")
        f.write(f"Freeze encoder: {args.freeze}\n")
        f.write(f"Trainable params: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}\n\n")

    min_vl = float('inf')
    t0 = default_timer()

    for ep in range(args.epochs):
        te = default_timer()
        tl, tl1, ts = train_epoch(model, train_loader, optimizer, device, config)
        vl1, vs = validate(model, val_loader, device, config)
        scheduler.step(vl1)
        lr_now = optimizer.param_groups[0]['lr']

        line = (f"Ep {ep:3d}/{args.epochs} | {default_timer()-te:4.0f}s | "
                f"tr={tl:.2e} (L1={tl1:.2e}) | vl={vl1:.2e} | lr={lr_now:.2e}")
        print(line)

        with open(log_path, 'a') as f:
            f.write(line + '\n')

        if vl1 < min_vl:
            min_vl = vl1
            torch.save({
                'epoch': ep, 'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_l1': vl1,
                'model_type': args.model_type,
                'config': _config_dict(args.sub_factor),
                'vertical_levels': levels,
            }, os.path.join(save_dir, 'checkpoint_best.pth'))

    # ---- Test ----
    print(f"\nTotal time: {default_timer()-t0:.0f}s | Best vl: {min_vl:.6f}")
    ckpt = torch.load(os.path.join(save_dir, 'checkpoint_best.pth'),
                      map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    results = evaluate_test(model, test_loader, device, config)
    print(f"\nTest: L1={results['L1_residual']:.6f} MSE={results['MSE_residual']:.6f}")
    with open(log_path, 'a') as f:
        f.write(f"\nTest L1={results['L1_residual']:.6f}\n")

    print(f"\n{'='*60}")
    print(f"Done! Results: {save_dir}/")
    print(f"Compare:")
    print(f"  Baseline (from scratch): train_recon.py -> results/hk12_baseline/")
    print(f"  Transfer (pretrained):   results/hk12_transfer/")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
