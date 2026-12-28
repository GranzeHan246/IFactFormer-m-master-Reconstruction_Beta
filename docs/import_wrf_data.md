# Importing your own WRF data

The super-resolution reconstruction pipeline (`wrf_data_loader_recon.py`) reads raw
WRF NetCDF output and produces paired LR-HR training data. It was developed on a
single file (`HK12.nc`), but you can reuse it for other WRF output **without editing
any code** — you only need to *describe* your file.

> **One hard constraint up front:** the model is fixed to **4 channels**
> (`in_dim = out_dim = 4`). Your channel list must therefore contain exactly 4 entries.
> If you want a different number of variables, the model must be retrained with a
> matching `in_dim`/`out_dim`.

## What is actually configurable

| Concern | Default (HK12) | How to change it |
|---|---|---|
| Variable names in the file | `U/V/W/P/PB/XLAT/XLONG` | `var_names` mapping |
| Channels (and how to derive them) | `[U, V, W, P+PB]` | `channels` list (`+` = element-wise sum) |
| Time split | `train(0,8) / val(8,9) / test(9,10)` | explicit ranges, or `time_split_ratio` |
| Raw-grid downsampling | `base_downsample = 5` (900×645 → 180×128) | `base_downsample` |
| Upsampling ratio | `sub_factor = 2` | `sub_factor` |
| Vertical levels | mid level `[7]` | `vertical_levels` |
| Patch geometry | `patch_size_lr = 32`, `stride_lr = 16` | those fields |

The **grid size is not hard-coded** — the pipeline auto-crops to a multiple of
`sub_factor` and adapts to whatever shape it reads. Only the variable names, channels,
time split, and the downsampling/level defaults above are data-specific.

## Three ways to import your data

### 1. Command line (quick test)

```bash
python wrf_data_loader_recon.py --nc /path/to/wrfout.nc
```

Customize with flags (defaults reproduce HK12):

```bash
python wrf_data_loader_recon.py \
    --nc /path/to/wrfout.nc \
    --var U=U10 --var V=V10 \          # if your file names differ
    --channels U V W P+PB \
    --base-downsample 5 \
    --sub-factor 2 \
    --levels 7 \
    --train 0 8 --val 8 9 --test 9 10
```

Omit `--train/--val/--test` to auto-split by the 80/10/10 ratio.

### 2. YAML config (recommended for reuse)

Copy `configs/wrf_data_template.yml`, fill in your file's details, then:

```bash
python wrf_data_loader_recon.py --config my_wrf_config.yml --nc /path/to/wrfout.nc
```

### 3. Python API

```python
from wrf_data_loader_recon import WRFDataSpec, create_dataloaders_from_spec

spec = WRFDataSpec(
    var_names={'U': 'U10', 'V': 'V10', 'W': 'W10', 'P': 'P', 'PB': 'PB',
               'lat': 'XLAT', 'lon': 'XLONG'},
    channels=['U', 'V', 'W', 'P+PB'],
    vertical_levels=[7],
    train_time_range=(0, 8), val_time_range=(8, 9), test_time_range=(9, 10),
)

train, val, test, norm_stats, geo = create_dataloaders_from_spec(
    '/path/to/wrfout.nc', spec)
```

`create_dataloaders_from_spec` accepts a `WRFDataSpec` or a plain dict (e.g. parsed
YAML), so you can also drive it straight from your own config loader.

## Notes on the pipeline's assumptions

- **Staggered grid (Arakawa-C).** `U/V/W` are destaggered by simple arithmetic mean.
  If your data is already on a collocated grid, this destaggering still runs and will
  trim one grid point per axis — factor that into your `base_downsample` choice.
- **Pressure channel.** The default `P+PB` channel is full pressure
  (`P` perturbation + `PB` base state). If your file stores full pressure directly,
  use `channels: ["U", "V", "W", "P"]` instead.
- **Vertical levels.** Level indices are 0-based into the file's vertical dimension.
  `vertical_levels: null` falls back to the mid level `[7]`; pass an explicit list to
  train on several levels at once.
- **Time steps.** A train/val/test split needs at least 3 time steps. If you give
  explicit ranges, they must fit within the file's time dimension.

## Common pitfalls

1. `KeyError: 'U'` (or any variable name) → your file uses different names; set `var_names`.
2. `ValueError: only N time steps` → your file has fewer than 3 time steps, or your
   explicit `--train/--val/--test` exceed the time dimension.
3. `Y mismatch: HR=... != LR=...` → `base_downsample`/`sub_factor` leave a grid size
   that is not divisible by `sub_factor`; the auto-crop should handle this, so this
   usually means a custom `sub_factor` conflicts with the patch geometry.
4. Different channel count → the model is 4-channel fixed; retrain with matching
   `in_dim`/`out_dim` if you change the variable set.

---

---

# 导入你自己的 WRF 数据（中文说明）

超分辨率重建管线（`wrf_data_loader_recon.py`）读取原始 WRF NetCDF 输出，并生成配对的 LR–HR 训练数据。它最初是在单个文件（`HK12.nc`）上开发的，但你可以**无需修改任何代码**复用到其他 WRF 输出——只需*描述*你的文件即可。

> **开头的硬性约束：** 模型固定为 **4 通道**（`in_dim = out_dim = 4`）。因此你的通道列表必须恰好包含 4 项。若想使用不同数量的变量，需以匹配的 `in_dim`/`out_dim` 重新训练模型。

## 哪些内容真正可配置

| 关注点 | 默认值（HK12） | 如何修改 |
|---|---|---|
| 文件中的变量名 | `U/V/W/P/PB/XLAT/XLONG` | `var_names` 映射 |
| 通道（及如何派生） | `[U, V, W, P+PB]` | `channels` 列表（`+` 表示逐元素求和） |
| 时间切分 | `train(0,8) / val(8,9) / test(9,10)` | 显式区间，或 `time_split_ratio` |
| 原始网格降采样 | `base_downsample = 5`（900×645 → 180×128） | `base_downsample` |
| 上采样倍数 | `sub_factor = 2` | `sub_factor` |
| 垂直层 | 中层 `[7]` | `vertical_levels` |
| patch 几何 | `patch_size_lr = 32`、`stride_lr = 16` | 对应字段 |

**网格尺寸并未硬编码**——管线会自动裁剪到 `sub_factor` 的倍数，并自适应其读到的任意形状。只有变量名、通道、时间切分以及上述降采样 / 层默认值是数据相关的。

## 导入数据的三种方式

### 1. 命令行（快速测试）

```bash
python wrf_data_loader_recon.py --nc /path/to/wrfout.nc
```

用参数自定义（默认值复现 HK12）：

```bash
python wrf_data_loader_recon.py \
    --nc /path/to/wrfout.nc \
    --var U=U10 --var V=V10 \          # 若你的文件名不同
    --channels U V W P+PB \
    --base-downsample 5 \
    --sub-factor 2 \
    --levels 7 \
    --train 0 8 --val 8 9 --test 9 10
```

省略 `--train/--val/--test` 则按 80/10/10 比例自动切分。

### 2. YAML 配置（推荐复用）

复制 `configs/wrf_data_template.yml`，填入你文件的细节，然后：

```bash
python wrf_data_loader_recon.py --config my_wrf_config.yml --nc /path/to/wrfout.nc
```

### 3. Python API

```python
from wrf_data_loader_recon import WRFDataSpec, create_dataloaders_from_spec

spec = WRFDataSpec(
    var_names={'U': 'U10', 'V': 'V10', 'W': 'W10', 'P': 'P', 'PB': 'PB',
               'lat': 'XLAT', 'lon': 'XLONG'},
    channels=['U', 'V', 'W', 'P+PB'],
    vertical_levels=[7],
    train_time_range=(0, 8), val_time_range=(8, 9), test_time_range=(9, 10),
)

train, val, test, norm_stats, geo = create_dataloaders_from_spec(
    '/path/to/wrfout.nc', spec)
```

`create_dataloaders_from_spec` 接受 `WRFDataSpec` 或普通 dict（例如解析后的 YAML），因此你也可以直接用自己的配置加载器驱动它。

## 管线假设说明

- **交错网格（Arakawa-C）。** `U/V/W` 通过简单算术平均进行非交错化。若你的数据已在同位网格上，该非交错化仍会运行，并会在每个轴上裁掉一个格点——请在 `base_downsample` 的选择中计入这一点。
- **气压通道。** 默认的 `P+PB` 通道是全压（`P` 扰动 + `PB` 基态）。若你的文件直接存储全压，改用 `channels: ["U", "V", "W", "P"]`。
- **垂直层。** 层索引从 0 开始，对应文件垂直维度的索引。`vertical_levels: null` 回退到中层 `[7]`；传入显式列表可同时在多个层上训练。
- **时间步。** train/val/test 切分至少需要 3 个时间步。若给定显式区间，必须落在文件的时间维度范围内。

## 常见问题排查

1. `KeyError: 'U'`（或任意变量名）→ 你的文件使用了不同的名称；设置 `var_names`。
2. `ValueError: only N time steps` → 你的文件少于 3 个时间步，或显式的 `--train/--val/--test` 超出时间维度。
3. `Y mismatch: HR=... != LR=...` → `base_downsample`/`sub_factor` 导致网格尺寸无法被 `sub_factor` 整除；自动裁剪通常能处理，所以这往往意味着自定义的 `sub_factor` 与 patch 几何冲突。
4. 通道数不同 → 模型固定为 4 通道；若更换变量集合，需以匹配的 `in_dim`/`out_dim` 重新训练。
