"""
ablation.py — ablation study for IFactFormer-Recon.

==============================
Experiment design
==============================

Four ablation experiments, each changing one variable while keeping everything else identical to the baseline.

  Exp 0: Baseline   (current best config)
  Exp 1: -ESC       (SPECTRAL_WEIGHT=0, ablate the energy-spectrum constraint)
  Exp 2: -Residual  (residual_learning=False, ablate residual learning)
  Exp 3: -ResBlocks (n_res_blocks=4, ablate decoder depth)
  Exp 4: -n_layer   (n_layer=4, ablate implicit-iteration depth)

All experiments share: dim=64, epochs=20, max_samples=20000, batch=16

==============================
Scientific questions
==============================

Exp 1 — energy-spectrum constraint (ESC) ablation:
  "Does the frequency-domain constraint improve the physical consistency of the turbulence spectrum?
   L1 already guarantees pixel accuracy; does ESC provide regularization in the spectral domain that
   pixel loss cannot?"
  Metrics: test L1 + spectral error L_spec

Exp 2 — residual-learning ablation:
  "Does learning only the high-frequency detail (residual), instead of all physical quantities, reduce
   the learning difficulty? Does the bilinear baseline already capture enough large-scale information?"
  Metrics: test L1 + convergence speed (val drop rate over the first 5 epochs)

Exp 3 — decoder-depth ablation:
  "Do 8 residual blocks bring a significant improvement over 4? Jha 2025 reports a 5.23 dB PSNR gain,
   but does our meteorological SR task benefit equally from a deeper decoder?"
  Metrics: test L1 + parameter efficiency (L1/params)

Exp 4 — implicit-iteration-depth ablation:
  "The implicit iteration (n_layer) is IFactFormer's core innovation — does fewer iterations equal a
   shallower model? How large is the gap between 4 and 8 iterations?"
  Metrics: test L1 (especially high-frequency detail recovery)

==============================
Usage
==============================

On a GPU server:

  # all experiments (~40 hours, single GPU)
  python ablation.py /path/to/atmospair.zarr --all

  # a single experiment
  python ablation.py /path/to/atmospair.zarr --exp 1

  # baseline only
  python ablation.py /path/to/atmospair.zarr --exp 0

Results are saved to:
  results/ablation/{exp_name}/
    |- checkpoint_best.pth
    |- training_log.txt
    `- config.txt           # experiment config snapshot
"""

import os, sys, json, time, argparse
import numpy as np
import torch
import torch.nn as nn
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from atmospair_data_loader import create_atmospair_dataloaders
from libs.model_recon import ReconModel
from train_recon import train_epoch, validate, evaluate_test


# ======================================================================
# Shared config (all experiments)
# ======================================================================
SHARED_CONFIG = dict(
    # data
    channel_indices=[0, 1, 2, 31],
    sub_factor=2,
    patch_size_lr=32,
    stride_lr=16,
    batch_size=16,
    max_train_samples=20000,
    train_years=(2007, 2014),
    val_years=(2014, 2015),
    test_years=(2015, 2016),
    cache_dir="./cache",

    # model (shared by all experiments)
    dim=64,
    dim_head=64,
    heads=5,
    depth=1,
    n_res_blocks=8,   # overridden by Exp 3
    n_layer=8,        # overridden by Exp 4
    use_norm=True,

    # training (shared by all experiments)
    epochs=20,
    lr=0.0005,
    grad_clip=1.0,
    spectral_weight=0.1,  # overridden by Exp 1
    scheduler_patience=10,
    residual_learning=True,  # overridden by Exp 2
)

# ======================================================================
# Experiment definitions
# ======================================================================
EXPERIMENTS = {
    0: {
        "name": "baseline",
        "desc": "Baseline: full config (L1+ESC, residual learning, 8 res_blocks, 8 n_layer)",
        "overrides": {},
    },
    1: {
        "name": "no_esc",
        "desc": "Ablate the energy-spectrum constraint: SPECTRAL_WEIGHT=0, pure L1 training",
        "overrides": {"spectral_weight": 0},
        "question": "Does ESC improve the physical consistency of the spectrum?",
    },
    2: {
        "name": "no_residual",
        "desc": "Ablate residual learning: the model predicts the full HR field directly (non-residual)",
        "overrides": {"residual_learning": False},
        "question": "Does residual learning reduce the model's learning difficulty?",
    },
    3: {
        "name": "few_blocks",
        "desc": "Ablate decoder depth: n_res_blocks=4 (originally 8)",
        "overrides": {"n_res_blocks": 4},
        "question": "How much do 8 residual blocks improve over 4?",
    },
    4: {
        "name": "few_layers",
        "desc": "Ablate implicit iteration: n_layer=4 (originally 8)",
        "overrides": {"n_layer": 4},
        "question": "Effect of implicit-iteration depth on reconstruction accuracy?",
    },
}


def run_experiment(exp_id, zarr_path, results_root="results/ablation"):
    """Run a single ablation experiment."""

    # ---- build config ----
    cfg = SHARED_CONFIG.copy()
    exp = EXPERIMENTS[exp_id]
    cfg.update(exp["overrides"])

    exp_dir = os.path.join(results_root, exp["name"])
    os.makedirs(exp_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---- log ----
    log = []
    def log_print(msg):
        print(msg)
        log.append(msg)

    log_print("=" * 60)
    log_print(f"Ablation experiment #{exp_id}: {exp['desc']}")
    if exp.get("question"):
        log_print(f"  Scientific question: {exp['question']}")
    log_print("=" * 60)

    # ---- data pipeline ----
    log_print(f"\n[Pipeline] Loading AtmospAIr...")
    train_loader, val_loader, test_loader, _ = create_atmospair_dataloaders(
        zarr_path=zarr_path,
        channel_indices=cfg["channel_indices"],
        sub_factor=cfg["sub_factor"],
        patch_size_lr=cfg["patch_size_lr"],
        stride_lr=cfg["stride_lr"],
        residual_learning=cfg["residual_learning"],
        train_years=cfg["train_years"],
        val_years=cfg["val_years"],
        test_years=cfg["test_years"],
        batch_size=cfg["batch_size"],
        max_train_samples=cfg["max_train_samples"],
        num_workers=2,
        prefetch_factor=2,
        cache_dir=cfg["cache_dir"],
    )
    log_print(f"  Train: {len(train_loader.dataset)} samples, "
              f"Val: {len(val_loader.dataset)}, Test: {len(test_loader.dataset)}")

    # ---- model ----
    model_cfg = SimpleNamespace(
        in_dim=4, out_dim=4, in_time_window=1,
        dim=cfg["dim"], dim_head=cfg["dim_head"],
        heads=cfg["heads"], depth=cfg["depth"],
        n_layer=cfg["n_layer"], model="IFactFormer_m",
        upscale=2, n_res_blocks=cfg["n_res_blocks"],
        decoder_hidden_dim=cfg["dim"],
        use_norm=cfg.get("use_norm", True),
    )
    train_cfg = SimpleNamespace(
        lr=cfg["lr"],
        spectral_weight=cfg["spectral_weight"],
        grad_clip=cfg["grad_clip"],
    )
    config = SimpleNamespace(model=model_cfg, training=train_cfg)

    model = ReconModel(model_cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    enc = sum(p.numel() for n, p in model.named_parameters() if "decoder" not in n)
    dec = sum(p.numel() for n, p in model.named_parameters() if "decoder" in n)
    log_print(f"\n[Model] {n_params:,} params (enc={enc:,}, dec={dec:,})")

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5,
        patience=cfg["scheduler_patience"]
    )

    # ---- training ----
    log_print(f"\n[Training] {cfg['epochs']} epochs, "
              f"L1 + {cfg['spectral_weight']}*L_spec, "
              f"residual={cfg['residual_learning']}, "
              f"n_layer={cfg['n_layer']}, n_res={cfg['n_res_blocks']}")
    log_print(f"{'Ep':>4s} | {'time':>8s} | {'train_L1':>10s} | "
              f"{'val_L1':>10s} | {'spec':>8s} | {'lr':>8s}")
    log_print("-" * 60)

    best_vl = float("inf")
    best_ep = 0
    t0 = time.time()

    for ep in range(cfg["epochs"]):
        ep_t0 = time.time()
        tl, tl1, ts = train_epoch(model, train_loader, optimizer, device, config)
        vl1, vs = validate(model, val_loader, device, config)
        ep_t = time.time() - ep_t0

        scheduler.step(vl1)

        log_print(f"Ep {ep:3d} | {ep_t:7.1f}s | {tl1:10.5f} | "
                  f"{vl1:10.5f} | {ts:8.4f} | {optimizer.param_groups[0]['lr']:8.1e}")

        if vl1 < best_vl - 1e-8:
            best_vl = vl1
            best_ep = ep
            torch.save({
                "epoch": ep,
                "val_l1": vl1,
                "model_state_dict": model.state_dict(),
                "config": {
                    "dim": cfg["dim"], "n_layer": cfg["n_layer"],
                    "n_res_blocks": cfg["n_res_blocks"],
                    "spectral_weight": cfg["spectral_weight"],
                    "residual_learning": cfg["residual_learning"],
                }
            }, os.path.join(exp_dir, "checkpoint_best.pth"))
            log_print(f"  -> Best (vl={best_vl:.6f})")

    total_t = time.time() - t0
    log_print(f"\nTotal time: {total_t:.0f}s | Best: ep={best_ep}, vl={best_vl:.6f}")

    # ---- test-set evaluation ----
    log_print(f"\n[Test] Loading best model...")
    ckpt = torch.load(os.path.join(exp_dir, "checkpoint_best.pth"),
                      map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])

    results = evaluate_test(model, test_loader, device, config)
    log_print(f"  Residual L1: {results.get('L1_residual', 'N/A')}")
    log_print(f"  Full HR L1:  {results.get('L1_fullHR', 'N/A')}")

    # ---- save log ----
    with open(os.path.join(exp_dir, "training_log.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(log))

    # ---- save config snapshot ----
    with open(os.path.join(exp_dir, "config.txt"), "w", encoding="utf-8") as f:
        f.write(f"Experiment: {exp['name']}\n")
        f.write(f"Description: {exp['desc']}\n")
        if exp.get("question"):
            f.write(f"Question: {exp['question']}\n")
        f.write(f"\n--- Overrides ---\n")
        for k, v in exp["overrides"].items():
            f.write(f"  {k}: {v}\n")
        f.write(f"\n--- Full Config ---\n")
        for k, v in cfg.items():
            f.write(f"  {k}: {v}\n")

    log_print(f"\nDone! Results saved to {exp_dir}/")
    return best_vl, results


def print_summary(all_results):
    """Print a summary comparison table across all experiments."""
    print("\n" + "=" * 80)
    print("Ablation Study Summary")
    print("=" * 80)
    print(f"{'Experiment':20s} | {'best val L1':12s} | {'test L1':10s} | {'test MSE':10s} | {'rel. change':10s}")
    print("-" * 80)

    baseline_vl = all_results[0]["val_l1"] if 0 in all_results else None

    for exp_id, data in sorted(all_results.items()):
        exp = EXPERIMENTS[exp_id]
        vl1 = data["val_l1"]
        tl1 = data.get("test_l1", float("nan"))
        tmse = data.get("test_mse", float("nan"))

        if baseline_vl and exp_id != 0:
            delta = (vl1 - baseline_vl) / (baseline_vl + 1e-8) * 100
            delta_s = f"{delta:+.1f}%"
        else:
            delta_s = "—"

        print(f"{exp['name']:20s} | {vl1:12.6f} | {tl1:10.4f} | {tmse:10.6f} | {delta_s:10s}")

    print("=" * 80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="IFactFormer-Recon ablation study")
    parser.add_argument("zarr_path", help="Path to the AtmospAIr zarr")
    parser.add_argument("--exp", type=int, default=None,
                        help="Single experiment id (0-4); unspecified = all")
    parser.add_argument("--all", action="store_true",
                        help="Run all 5 experiments")
    args = parser.parse_args()

    if args.all:
        exp_ids = sorted(EXPERIMENTS.keys())
    elif args.exp is not None:
        exp_ids = [args.exp]
    else:
        print("Please specify --exp N or --all")
        names = [f"{k}: {v['name']}" for k, v in EXPERIMENTS.items()]
        print(f"Available experiments: {names}")
        sys.exit(1)

    print(f"Will run {len(exp_ids)} experiments: "
          f"{[EXPERIMENTS[e]['name'] for e in exp_ids]}")
    print(f"Estimated total time: ~{len(exp_ids) * 7:.0f} hours\n")

    all_results = {}
    for exp_id in exp_ids:
        vl1, test_results = run_experiment(exp_id, args.zarr_path)
        all_results[exp_id] = {
            "val_l1": vl1,
            "test_l1": test_results.get("L1_residual", float("nan")),
            "test_mse": test_results.get("MSE_residual", float("nan")),
        }

    # print summary
    if len(exp_ids) > 1:
        print_summary(all_results)

    print("\nAll experiment results are saved to: results/ablation/")
