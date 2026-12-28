*This project is under construction.
# IFactFormer-Recon

Super-resolution reconstruction of atmospheric turbulence fields using an implicit factorized Transformer, with parameter-matched CNN and FNO baselines for controlled comparison.

---

## Overview

IFactFormer-Recon reconstructs a high-resolution (HR) turbulent flow field from a low-resolution (LR) input. Instead of predicting the full field, the model learns the **residual** between the true HR field and a bilinear upsampling of the LR input:

```
HR = bilinear(LR) + model(LR)
```

Three encoder architectures are provided and trained under an identical protocol — they share the same decoder, have aligned parameter counts, and use the same loss and hyper-parameters — so that differences in reconstruction quality can be attributed to the encoder alone.

| Architecture | Description |
|---|---|
| `IFactFormer` | Implicit factorized attention (the proposed model) |
| `CNN` | EDSR-style residual blocks |
| `FNO` | Fourier spectral convolution |

## Key design choices

- **Residual learning.** The network outputs only the high-frequency detail (`HR − bilinear(LR)`); the smooth large-scale part is carried by the bilinear baseline.
- **L1 loss + energy-spectrum constraint.** Mean absolute error produces sharper fields than MSE; an additional term penalizes the log-scale error of the radially averaged power spectrum, which helps preserve the turbulence inertial-range slope.
- **Multi-scale super-resolution.** Upsampling ratios `s = 2 / 4 / 8` are supported; the HR patch is always `64×64`, so the LR patch is `32×32 / 16×16 / 8×8`.
- **Fixed 4-channel I/O.** The model reads and writes exactly 4 channels (`in_dim = out_dim = 4`).
- **Implicit iterations.** The factorized-attention block is applied repeatedly with shared parameters (a fixed-point / implicit-depth scheme).

## Repository structure

```
IFactFormer-Recon/
├── configs/
│   ├── IFactFormer_recon.yml      # WRF training config
│   └── wrf_data_template.yml      # template for importing your own WRF data
├── docs/
│   └── import_wrf_data.md         # guide to importing custom WRF data
├── libs/
│   ├── model_recon.py             # IFactFormer reconstruction model
│   ├── model_baselines.py         # CNN / FNO baselines + shared decoder
│   ├── factorization_module.py    # factorized-attention blocks
│   ├── attention.py               # low-rank attention kernels
│   ├── basics.py                  # low-level building blocks
│   ├── positional_encoding_module.py
│   └── utils.py
├── atmospair_data_loader.py       # AtmospAIr (Zarr) data pipeline
├── wrf_data_loader_recon.py       # raw WRF (NetCDF) data pipeline + CLI
├── train_recon.py                 # train on WRF data (HK12.nc)
├── train_atmospair.py             # train on AtmospAIr
├── evaluate_recon.py              # multi-metric evaluation on AtmospAIr
├── evaluate_by_level.py           # per-level zero-shot evaluation on WRF
├── ablation.py                    # ablation experiments
├── finetune_hk12.py               # cross-domain transfer (AtmospAIr -> HK12)
├── compare_architectures.py       # IFactFormer vs CNN vs FNO comparison
├── noise_robustness.py            # noise-injection robustness curves
├── noise_recon_maps.py            # noisy-input reconstruction maps
├── plot_recon_six.py              # multi-scale reconstruction / error maps
├── spectrum_compare.py            # baseline vs no-ESC energy spectra
├── visualize_structure.py         # high-level structure distortion check
├── results/                       # training checkpoints and generated figures
└── _legacy/                       # archived files from the original codebase
```

## Requirements

- Python 3.8+
- PyTorch
- NumPy, SciPy
- PyYAML
- einops
- matplotlib (visualization)
- xarray (AtmospAIr Zarr)
- netCDF4 (raw WRF NetCDF)

## Data

Two datasets are used. Both provide 4 channels.

### 1. AtmospAIr (public)

A public paired dataset of atmospheric fields. The reconstruction pipeline reads it as a Zarr store through `xarray`. Channels used here: `T2`, `U10`, `V10`, `Z` (geopotential height).

> **Download:** https://huggingface.co/datasets/era5wrf/atmospair

### 2. HK12.nc (WRF output)

A raw WRF NetCDF file (Hong Kong region). Placed in a `Dataset` folder **sibling** to this repository:

```
../
├── IFactFormer-Recon/     # this repository
└── Dataset/
    └── HK12.nc            # raw WRF NetCDF
```

The WRF pipeline destaggers the Arakawa-C grid, downsamples, normalizes, and pairs LR–HR patches. Channels: `U`, `V`, `W`, `P_HYD` (full pressure, `P + PB`).

## Quick start

### 1. Install dependencies

```bash
pip install torch numpy scipy pyyaml einops matplotlib xarray netCDF4
```

### 2. Smoke test (no GPU / no data needed)

```bash
python train_recon.py --quick
```

This runs a few epochs on synthetic data to confirm the training loop and model are wired correctly.

### 3. Train on AtmospAIr

```bash
python train_atmospair.py /path/to/atmospair.zarr \
    --model-type ifformer --sub-factor 2
```

`--model-type` is one of `ifformer`, `cnn`, `fno`; `--sub-factor` is `2`, `4`, or `8`. Add `--resume results/.../checkpoint_latest.pth` to continue an interrupted run. Use `--epochs 1 --max-train-samples 2000` for a quick smoke run.

### 4. Train on your WRF data (HK12.nc)

Edit `configs/IFactFormer_recon.yml` (set `wrf_data.nc_path`), then:

```bash
python train_recon.py
```

### 5. Evaluate

```bash
python evaluate_recon.py results/<run>/checkpoint_best.pth /path/to/atmospair.zarr --out results/evaluation
```

The evaluator infers the architecture and upsampling factor from the checkpoint automatically, then reports per-channel and spectral metrics together with a bilinear baseline.

### 6. Import your own WRF data

See **[docs/import_wrf_data.md](docs/import_wrf_data.md)**. You can import a new WRF NetCDF file without editing any code — via CLI flags, a YAML config, or the Python API (`WRFDataSpec`).

## Analysis and visualization scripts

All comparison scripts load checkpoints by their `LABEL=PATH` convention and infer the architecture automatically.

| Script | Purpose |
|---|---|
| `compare_architectures.py` | Quantitative comparison of the three architectures across scales |
| `plot_recon_six.py` | Multi-scale reconstruction and error-field maps |
| `noise_robustness.py` | Robustness to injected input noise (σ scan) |
| `noise_recon_maps.py` | Reconstruction maps under white / low-frequency noise |
| `spectrum_compare.py` | Energy-spectrum comparison of baseline vs. no-ESC runs |
| `evaluate_by_level.py` | Per-vertical-level zero-shot evaluation on WRF |
| `visualize_structure.py` | High-level spatial-structure distortion check |
| `ablation.py` | Ablation experiments (`--exp N` or `--all`) |
| `finetune_hk12.py` | Cross-domain transfer: pretrain on AtmospAIr, fine-tune on HK12 |

## Notes and limitations

- **The model is fixed to 4 channels.** If you change the variable set, retrain with a matching `in_dim` / `out_dim`.
- **Data amount.** `HK12.nc` contains only a small number of time steps, which limits generalization; AtmospAIr is used for large-scale training and controlled comparisons.
- **Hardware.** The reference training protocol (30 epochs × up to 30k samples per epoch) is GPU-oriented. CPU training is only practical for the smoke test.

---

---

# IFactFormer-Recon（中文说明）

使用隐式因子分解 Transformer 对大气湍流场进行超分辨率重建，并提供参数量对齐的 CNN 与 FNO 基线，用于受控对比。

## 概述

IFactFormer-Recon 从低分辨率（LR）输入重建高分辨率（HR）湍流场。模型不直接预测完整场，而是学习真实 HR 场与 LR 双线性上采样之间的**残差**：

```
HR = bilinear(LR) + model(LR)
```

代码提供三种编码器架构，并在完全相同的协议下训练——它们共用同一个解码器、参数量对齐、使用相同的损失函数与超参数——从而把重建质量的差异唯一地归因于编码器本身。

| 架构 | 说明 |
|---|---|
| `IFactFormer` | 隐式因子分解注意力（本文提出的模型） |
| `CNN` | EDSR 风格残差块 |
| `FNO` | 傅里叶谱卷积 |

## 关键设计

- **残差学习。** 网络只输出高频细节（`HR − bilinear(LR)`），平滑的大尺度部分由双线性基线承担。
- **L1 损失 + 能谱约束。** 平均绝对误差（MAE）相比 MSE 能产生更清晰的预测；额外的约束项惩罚径向平均功率谱的对数误差，有助于保持湍流惯性区的谱斜率。
- **多尺度超分。** 支持上采样倍数 `s = 2 / 4 / 8`；HR patch 恒为 `64×64`，因此 LR patch 分别为 `32×32 / 16×16 / 8×8`。
- **固定 4 通道输入输出。** 模型恰好读写 4 个通道（`in_dim = out_dim = 4`）。
- **隐式迭代。** 因子分解注意力块以共享参数重复应用（定点 / 隐式深度方案）。

## 目录结构

```
IFactFormer-Recon/
├── configs/
│   ├── IFactFormer_recon.yml      # WRF 训练配置
│   └── wrf_data_template.yml      # 导入自有 WRF 数据的模板
├── docs/
│   └── import_wrf_data.md         # 导入自定义 WRF 数据指南
├── libs/
│   ├── model_recon.py             # IFactFormer 重建模型
│   ├── model_baselines.py         # CNN / FNO 基线 + 共享解码器
│   ├── factorization_module.py    # 因子分解注意力块
│   ├── attention.py               # 低秩注意力核
│   ├── basics.py                  # 底层构建模块
│   ├── positional_encoding_module.py
│   └── utils.py
├── atmospair_data_loader.py       # AtmospAIr（Zarr）数据管线
├── wrf_data_loader_recon.py       # 原始 WRF（NetCDF）数据管线 + 命令行入口
├── train_recon.py                 # 在 WRF 数据（HK12.nc）上训练
├── train_atmospair.py             # 在 AtmospAIr 上训练
├── evaluate_recon.py              # AtmospAIr 上的多指标评估
├── evaluate_by_level.py           # WRF 上的逐层零样本评估
├── ablation.py                    # 消融实验
├── finetune_hk12.py               # 跨域迁移（AtmospAIr -> HK12）
├── compare_architectures.py       # IFactFormer / CNN / FNO 对比
├── noise_robustness.py            # 注入噪声的抗噪曲线
├── noise_recon_maps.py            # 噪声输入下的重建场图
├── plot_recon_six.py              # 多尺度重建 / 误差场图
├── spectrum_compare.py            # 基线 vs 无 ESC 的能谱对比
├── visualize_structure.py         # 高层空间结构失真检查
├── results/                       # 训练检查点与生成图像
└── _legacy/                       # 原始代码库归档文件
```

## 依赖

- Python 3.8+
- PyTorch
- NumPy、SciPy
- PyYAML
- einops
- matplotlib（可视化）
- xarray（AtmospAIr Zarr）
- netCDF4（原始 WRF NetCDF）

## 数据

使用两个数据集，均提供 4 个通道。

### 1. AtmospAIr（公开）

公开的大气配对数据集。重建管线通过 `xarray` 以 Zarr 存储读取。此处使用的通道：`T2`、`U10`、`V10`、`Z`（位势高度）。

> **下载：** https://huggingface.co/datasets/era5wrf/atmospair

### 2. HK12.nc（WRF 输出）

原始 WRF NetCDF 文件（香港区域）。其放在与本仓库**平行**的 `Dataset` 文件夹中：

```
../
├── IFactFormer-Recon/     # 本仓库
└── Dataset/
    └── HK12.nc            # 原始 WRF NetCDF
```

WRF 管线会进行 Arakawa-C 网格非交错化、降采样、标准化，并配对生成 LR–HR patch。通道：`U`、`V`、`W`、`P_HYD`（全压，`P + PB`）。

## 快速开始

### 1. 安装依赖

```bash
pip install torch numpy scipy pyyaml einops matplotlib xarray netCDF4
```

### 2. 冒烟测试（无需 GPU、无需数据）

```bash
python train_recon.py --quick
```

该命令在合成数据上跑几个 epoch，用于确认训练循环与模型连接正确。

### 3. 在 AtmospAIr 上训练

```bash
python train_atmospair.py /path/to/atmospair.zarr \
    --model-type ifformer --sub-factor 2
```

`--model-type` 可选 `ifformer`、`cnn`、`fno`；`--sub-factor` 可选 `2`、`4`、`8`。用 `--resume results/.../checkpoint_latest.pth` 续接中断的训练；用 `--epochs 1 --max-train-samples 2000` 做快速冒烟运行。

### 4. 在自己的 WRF 数据（HK12.nc）上训练

编辑 `configs/IFactFormer_recon.yml`（设置 `wrf_data.nc_path`），然后：

```bash
python train_recon.py
```

### 5. 评估

```bash
python evaluate_recon.py results/<run>/checkpoint_best.pth /path/to/atmospair.zarr --out results/evaluation
```

评估器会自动从检查点推断架构与上采样倍数，并报告逐通道指标、频谱指标以及双线性基线对比。

### 6. 导入自己的 WRF 数据

参见 **[docs/import_wrf_data.md](docs/import_wrf_data.md)**。无需修改任何代码即可导入新的 WRF NetCDF 文件——可通过命令行参数、YAML 配置或 Python API（`WRFDataSpec`）三种方式。

## 分析与可视化脚本

所有对比脚本均按 `LABEL=PATH` 约定加载检查点，并自动推断架构。

| 脚本 | 用途 |
|---|---|
| `compare_architectures.py` | 三种架构跨尺度的量化对比 |
| `plot_recon_six.py` | 多尺度重建与误差场图 |
| `noise_robustness.py` | 注入输入噪声的抗噪能力（σ 扫描） |
| `noise_recon_maps.py` | 白噪声 / 低频噪声下的重建场图 |
| `spectrum_compare.py` | 基线 vs 无 ESC 的能谱对比 |
| `evaluate_by_level.py` | WRF 上的逐垂直层零样本评估 |
| `visualize_structure.py` | 高层空间结构失真检查 |
| `ablation.py` | 消融实验（`--exp N` 或 `--all`） |
| `finetune_hk12.py` | 跨域迁移：AtmospAIr 预训练、HK12 微调 |

## 说明与限制

- **模型固定为 4 通道。** 若更换变量集合，需以匹配的 `in_dim` / `out_dim` 重新训练。
- **数据量。** `HK12.nc` 仅包含少量时间步，泛化能力受限；AtmospAIr 用于大规模训练与受控对比。
- **硬件。** 参考训练协议（30 epoch × 每 epoch 最多 3 万样本）面向 GPU；CPU 仅适用于冒烟测试。
- 
