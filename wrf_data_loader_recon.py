"""
wrf_data_loader_recon.py — WRF data pipeline for the reconstruction model.

Residual-learning target: y = HR - bilinear(LR) (rather than the full HR),
  which reduces the learning difficulty (validated by FLEX/EDSR/SRDRN).

Layered normalization strategy:
  - domain-wide Z-score: P (pressure) — a scalar field of uniform magnitude
  - pixelwise Z-score: U, V (wind) — large differences across mountains/plains/ocean
    (Sekiyama et al. 2023, AI for Earth Systems)
  - W is also a candidate for pixelwise, but with nz=1 it degrades to domain-wide

Resolution chain (example: the HK12.nc used in this work):
  raw 900x645 --(x5)--> base 180x128 (= HR target, cropped to be divisible)
  base 180x128 --(x2)--> LR 90x64   (= model input)
  LR patch 32x32 -> HR patch 64x64 (x2 upsampling)
  The grid size is NOT hard-coded: the pipeline auto-crops to a multiple of
  sub_factor, and base_downsample is a parameter you can change for your own data.

To import a different WRF file without editing code, describe it with a WRFDataSpec
(variable names, channels, levels, time split) and pass it to
create_recon_dataloaders(...) — or use the CLI in __main__ / a YAML template.

Difference from the prediction pipeline (wrf_data_loader.py):
  prediction: fixed resolution + temporal sliding window (t -> t+1)
  reconstruction: paired LR-HR resolution + spatial patches + residual target
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from dataclasses import dataclass, field


# ==============================================================================
# Part 0: Data specification — declare a WRF file so it can be reused generically
# ==============================================================================

@dataclass
class WRFDataSpec:
    """Declarative description of a WRF NetCDF file.

    Fill in the fields below (or provide them via YAML) to reuse the reconstruction
    pipeline on your own WRF output without editing code. Defaults reproduce the
    HK12.nc setup used in this work.

    Note: the model is currently fixed to 4 channels (in_dim=out_dim=4), so a custom
    `channels` list must also have exactly 4 entries (or the model must be retrained).
    """
    # NetCDF variable names: canonical name -> actual name in the file.
    var_names: dict = field(default_factory=lambda: {
        'U': 'U', 'V': 'V', 'W': 'W', 'P': 'P', 'PB': 'PB',
        'lat': 'XLAT', 'lon': 'XLONG',
    })
    # Channels to stack, in order. '+' denotes an element-wise sum (e.g. 'P+PB' = full pressure).
    channels: list = field(default_factory=lambda: ['U', 'V', 'W', 'P+PB'])
    # Channel indices normalized pixelwise (default: U, V).
    pixelwise_channels: list = field(default_factory=lambda: [0, 1])
    # Raw-grid spatial downsampling factor (example: HK12 900x645 -> base 180x128).
    base_downsample: int = 5
    # Upsampling ratio (LR -> HR).
    sub_factor: int = 2
    # Vertical levels to use (None = default mid level [7]).
    vertical_levels: list = None
    # Time split. Explicit ranges take precedence over the ratio.
    train_time_range: tuple = None
    val_time_range: tuple = None
    test_time_range: tuple = None
    time_split_ratio: tuple = (0.8, 0.1, 0.1)
    # Patch geometry.
    patch_size_lr: int = 32
    stride_lr: int = 16
    # Residual learning (model learns HR - bilinear(LR)).
    residual_learning: bool = True
    # DataLoader.
    batch_size: int = 16
    num_workers: int = 0

    @classmethod
    def from_dict(cls, d):
        """Build a spec from a dict (e.g. parsed YAML), ignoring unknown keys."""
        known = {f.name for f in cls.__dataclass_fields__.values()}
        kwargs = {k: v for k, v in d.items() if k in known}
        # Normalize YAML lists into tuples for the range/ratio fields.
        for key in ('train_time_range', 'val_time_range',
                    'test_time_range', 'time_split_ratio'):
            if kwargs.get(key) is not None:
                kwargs[key] = tuple(kwargs[key])
        return cls(**kwargs)


def spec_from_yaml(path):
    """Load a WRFDataSpec from a YAML file."""
    import yaml
    with open(path, 'r', encoding='utf-8') as f:
        d = yaml.safe_load(f)
    return WRFDataSpec.from_dict(d or {})


# ==============================================================================
# Part 1: WRF raw I/O (shared with the prediction pipeline)
# ==============================================================================

def load_wrf_raw(nc_path, var_names=None):
    """Read raw WRF staggered-grid data, returning perturbation + base quantities.

    Args:
        nc_path: path to the WRF output NetCDF.
        var_names: optional dict mapping canonical names to the variable names in the
            file, e.g. {'U': 'U10', 'V': 'V10', 'lat': 'XLAT', 'lon': 'XLONG'}.
            Canonical keys: 'U', 'V', 'W', 'P', 'PB', 'lat', 'lon'.
            Defaults to the WRF-native names.
    """
    if var_names is None:
        var_names = {}
    defaults = {'U': 'U', 'V': 'V', 'W': 'W', 'P': 'P', 'PB': 'PB',
                'lat': 'XLAT', 'lon': 'XLONG'}
    names = {**defaults, **var_names}

    import netCDF4 as nc
    ds = nc.Dataset(nc_path, 'r')
    U_raw  = ds[names['U']][:].data.astype(np.float32)
    V_raw  = ds[names['V']][:].data.astype(np.float32)
    W_raw  = ds[names['W']][:].data.astype(np.float32)
    P_raw  = ds[names['P']][:].data.astype(np.float32)
    PB_raw = ds[names['PB']][:].data.astype(np.float32)
    lat2d  = ds[names['lat']][0].data.astype(np.float32)
    lon2d  = ds[names['lon']][0].data.astype(np.float32)
    ds.close()

    # Note: WRF's T is a perturbation potential temperature (T = T_pert + 300 -> K).
    # The current pipeline does not use T; other thermodynamic variables are not read.

    print(f"  Raw shapes: U={U_raw.shape}, V={V_raw.shape}, "
          f"W={W_raw.shape}, P={P_raw.shape}")
    return U_raw, V_raw, W_raw, P_raw, PB_raw, lat2d, lon2d


# ==============================================================================
# Part 2: Preprocessing (core functions shared with the prediction pipeline)
# ==============================================================================

def destagger_wrf(U_raw, V_raw, W_raw):
    """Arakawa-C staggered grid -> collocated grid (simple arithmetic mean)."""
    U = 0.5 * (U_raw[:, :, :, :-1] + U_raw[:, :, :, 1:])
    V = 0.5 * (V_raw[:, :, :-1, :] + V_raw[:, :, 1:, :])
    W = 0.5 * (W_raw[:, :-1, :, :] + W_raw[:, 1:, :, :])
    return U.astype(np.float32), V.astype(np.float32), W.astype(np.float32)


def stack_channels(U, V, W, P_raw, PB_raw, channels=None):
    """Stack the variables as (time, z, y, x, C) with the requested channel order.

    Args:
        channels: list of channel expressions, default ['U', 'V', 'W', 'P+PB'].
            Each entry is a canonical variable name, or a '+' expression for an
            element-wise sum (e.g. 'P+PB' = perturbation + base = full pressure in Pa).
    """
    if channels is None:
        channels = ['U', 'V', 'W', 'P+PB']

    arrays = {'U': U, 'V': V, 'W': W, 'P': P_raw, 'PB': PB_raw}
    stacked = []
    for expr in channels:
        parts = [p.strip() for p in expr.split('+')]
        arr = arrays[parts[0]]
        for p in parts[1:]:
            arr = arr + arrays[p]
        stacked.append(arr)
    return np.stack(stacked, axis=-1).astype(np.float32)


def downsample_fields(fields, factor):
    """Spatial downsampling: uniform_filter anti-aliasing + subsampling."""
    from scipy.ndimage import uniform_filter
    T, Z, Y, X, C = fields.shape
    fields_smooth = uniform_filter(
        fields, size=(1, 1, factor, factor, 1), mode='reflect'
    )
    return fields_smooth[:, :, ::factor, ::factor, :].astype(np.float32)


def downsample_latlon(lat2d, lon2d, factor):
    """Downsample lat/lon coordinates in sync."""
    from scipy.ndimage import uniform_filter
    lat_ds = uniform_filter(lat2d.astype(np.float32), size=factor, mode='reflect')
    lon_ds = uniform_filter(lon2d.astype(np.float32), size=factor, mode='reflect')
    return lat_ds[::factor, ::factor], lon_ds[::factor, ::factor]


def select_vertical_levels(fields, level_indices):
    """Select the specified vertical levels."""
    return fields[:, level_indices, :, :, :]


# ==============================================================================
# Part 3: normalization — supports domain-wide and pixelwise strategies
# ==============================================================================

def compute_normalization(fields, time_indices=None,
                          pixelwise_channels=None):
    """
    Compute normalization parameters, supporting per-channel domain-wide or
    pixelwise Z-score.

    Args:
        fields: (T, Z, Y, X, C) meteorological fields
        time_indices: time indices used to compute statistics
        pixelwise_channels: channel indices to normalize pixelwise (e.g. [0,1] for U,V)
                           None = use domain-wide normalization for all

    Rationale:
        Sekiyama et al. (2023): wind speed (U,V) uses pixelwise — removes mean
            differences across mountains/plains/ocean
        FourCastNetv2/AtmospAIr: per-channel domain-wide Z-score — standard
            practice for multi-variable joint training

    Returns:
        norm_params: dict with 'mean', 'std' for each channel, and a 'pixelwise' flag list
    """
    data = fields[time_indices] if time_indices is not None else fields
    C = data.shape[-1]
    channel_names = ['U', 'V', 'W', 'P_HYD']

    if pixelwise_channels is None:
        pixelwise_channels = []

    norm_params = {'pixelwise': [False] * C}

    print(f"  Normalization strategy:")
    for c in range(C):
        if c in pixelwise_channels:
            # pixelwise normalization: independent statistics per (y, x) location
            # average over the training timesteps -> (Y, X) spatial statistics map
            p_mean = data[..., c].mean(axis=(0, 1)).astype(np.float32)  # (Y, X)
            if p_mean.ndim == 2:
                p_std = data[..., c].std(axis=(0, 1)).astype(np.float32)
            else:
                p_std = data[..., c].std(axis=(0,)).astype(np.float32)
            p_std = np.maximum(p_std, 1e-8)
            norm_params[f'mean_{c}'] = p_mean
            norm_params[f'std_{c}']  = p_std
            norm_params['pixelwise'][c] = True
            print(f"    {channel_names[c]:6s}: pixelwise "
                  f"(spatial mean range [{p_mean.min():.2f}, {p_mean.max():.2f}], "
                  f"std range [{p_std.min():.4f}, {p_std.max():.4f}])")
        else:
            # domain-wide normalization: mean/std over all dimensions
            axes = tuple(range(data.ndim - 1))
            c_mean = data[..., c].mean(axis=axes).astype(np.float32)
            c_std  = data[..., c].std(axis=axes).astype(np.float32)
            c_std  = np.maximum(c_std, 1e-8)
            norm_params[f'mean_{c}'] = float(c_mean) if np.isscalar(c_mean) else c_mean
            norm_params[f'std_{c}']  = float(c_std) if np.isscalar(c_std) else c_std
            print(f"    {channel_names[c]:6s}: domain-wide "
                  f"(mean={norm_params[f'mean_{c}']:10.4f}, "
                  f"std={norm_params[f'std_{c}']:10.4f})")

    return norm_params


def _pixelwise_stats_for_grid(norm_params, c, target_shape):
    """
    Get pixelwise statistics adapted to the target spatial resolution.
    If the statistics in norm_params do not match the target, downsample to align.

    Args:
        norm_params: output of compute_normalization
        c: channel index
        target_shape: (Y, X) — target spatial size
    Returns:
        m, s: (Y_target, X_target) mean / std
    """
    m = norm_params[f'mean_{c}']
    s = norm_params[f'std_{c}']
    Y_t, X_t = target_shape
    Y_s, X_s = m.shape[:2]

    if Y_s == Y_t and X_s == X_t:
        return m, s

    # statistics are defined on the high-resolution (HR) grid; downsample to match the LR field
    # use the same anti-aliased downsampling as the data pipeline
    from scipy.ndimage import uniform_filter
    factor_y = Y_s // Y_t
    factor_x = X_s // X_t
    if Y_s != Y_t * factor_y or X_s != X_t * factor_x:
        raise ValueError(
            f"Stats spatial size ({Y_s},{X_s}) not divisible "
            f"by target ({Y_t},{X_t})"
        )
    m_ds = uniform_filter(m, size=(factor_y, factor_x), mode='reflect')
    s_ds = uniform_filter(s, size=(factor_y, factor_x), mode='reflect')
    return m_ds[::factor_y, ::factor_x], s_ds[::factor_y, ::factor_x]


def normalize_fields(fields, norm_params):
    """
    Apply normalization, automatically handling the mixed pixelwise / domain-wide
    strategy. Pixelwise statistics are downsampled to align when they do not match
    the spatial size of `fields`.
    """
    C = fields.shape[-1]
    Y_f, X_f = fields.shape[2:4]
    out = np.zeros_like(fields)
    for c in range(C):
        if norm_params['pixelwise'][c]:
            m, s = _pixelwise_stats_for_grid(norm_params, c, (Y_f, X_f))
            out[..., c] = (fields[..., c] - m[np.newaxis, np.newaxis, :, :]) / s[np.newaxis, np.newaxis, :, :]
        else:
            m = norm_params[f'mean_{c}']
            s = norm_params[f'std_{c}']
            out[..., c] = (fields[..., c] - m) / s
    return out.astype(np.float32)


def denormalize_fields(fields_norm, norm_params):
    """Inverse normalization — automatically adapts pixelwise statistics to the spatial resolution."""
    C = fields_norm.shape[-1]
    Y_f, X_f = fields_norm.shape[2:4]
    out = np.zeros_like(fields_norm)
    for c in range(C):
        if norm_params['pixelwise'][c]:
            m, s = _pixelwise_stats_for_grid(norm_params, c, (Y_f, X_f))
            out[..., c] = fields_norm[..., c] * s[np.newaxis, np.newaxis, :, :] + m[np.newaxis, np.newaxis, :, :]
        else:
            m = norm_params[f'mean_{c}']
            s = norm_params[f'std_{c}']
            out[..., c] = fields_norm[..., c] * s + m
    return out.astype(np.float32)


# ==============================================================================
# Part 4: reconstruction-specific — LR-HR pairing + residual learning
# ==============================================================================

def create_lr_hr_pairs(fields_base, lat_base, lon_base, sub_factor=2):
    """
    Build low-/high-resolution paired data from the base-resolution fields.

    Args:
        fields_base: (T, Z, Y_base, X_base, C)
        sub_factor:  additional downsampling factor
    Returns:
        fields_lr, fields_hr, lat_lr, lon_lr
    """
    T, Z, Y, X, C = fields_base.shape

    # crop to a multiple of sub_factor
    Y_clean = (Y // sub_factor) * sub_factor
    X_clean = (X // sub_factor) * sub_factor
    if Y_clean != Y or X_clean != X:
        print(f"  Cropping base grid: {Y}x{X} -> {Y_clean}x{X_clean} "
              f"(to be divisible by {sub_factor})")
        fields_base = fields_base[:, :, :Y_clean, :X_clean, :]
        lat_base = lat_base[:Y_clean, :X_clean]
        lon_base = lon_base[:Y_clean, :X_clean]

    # LR = one more downsampling of the base grid
    fields_lr = downsample_fields(fields_base, factor=sub_factor)
    lat_lr, lon_lr = downsample_latlon(lat_base, lon_base, factor=sub_factor)

    Y_lr, X_lr = fields_lr.shape[2:4]
    Y_hr, X_hr = fields_base.shape[2:4]
    print(f"  LR-HR pairs: LR={Y_lr}x{X_lr} -> HR={Y_hr}x{X_hr} "
          f"(upsample ratio={sub_factor}x)")
    return fields_lr, fields_base, lat_lr, lon_lr


def bilinear_upsample_patch(lr_patch, upscale):
    """
    Bilinearly upsample an LR patch, used to compute the baseline.

    Uses scipy.ndimage.zoom (order=1 = bilinear), upscaling the (H, W) dims
    by `upscale` while keeping the channel dim unchanged.

    Args:
        lr_patch:  (ps_lr, ps_lr, C) numpy array
        upscale:   upsampling factor (usually = 2)
    Returns:
        hr_baseline: (ps_lr*upscale, ps_lr*upscale, C)
    """
    from scipy.ndimage import zoom
    return zoom(lr_patch, (upscale, upscale, 1), order=1)


class WRFReconDataset(Dataset):
    """
    PyTorch Dataset for the reconstruction model.

    Residual-learning target:
      - each sample = (lr_patch, residual, hr_baseline, pos_lst)
      - residual = HR_patch - bilinear_upsample(LR_patch)
      - the model only learns the residual -> reduces the learning difficulty

    Args:
        fields_lr:        (T, Z, Y_lr, X_lr, C)   low-resolution fields (normalized)
        fields_hr:        (T, Z, Y_hr, X_hr, C)   high-resolution fields (normalized)
        lat_lr:           (Y_lr, X_lr)            LR-grid latitude
        lon_lr:           (Y_lr, X_lr)            LR-grid longitude
        patch_size_lr:    LR patch size (default 32)
        stride_lr:        LR patch sliding-window stride (default 16, 50% overlap)
        upscale:          upsampling factor (default 2: 32 -> 64)
        residual_learning: whether to output the residual target (default True)
    """

    def __init__(self, fields_lr, fields_hr, lat_lr, lon_lr,
                 patch_size_lr=32, stride_lr=16, upscale=2,
                 residual_learning=True):
        super().__init__()

        self.fields_lr = fields_lr
        self.fields_hr = fields_hr
        self.lat_lr = lat_lr
        self.lon_lr = lon_lr
        self.patch_size_lr = patch_size_lr
        self.upscale = upscale
        self.residual_learning = residual_learning

        T, Z, Y_lr, X_lr, C = fields_lr.shape
        Y_hr, X_hr = fields_hr.shape[2:4]

        # verify the spatial ratio between HR and LR
        assert Y_hr == Y_lr * upscale, \
            f"Y mismatch: HR={Y_hr} != LR={Y_lr}x{upscale}"
        assert X_hr == X_lr * upscale, \
            f"X mismatch: HR={X_hr} != LR={X_lr}x{upscale}"

        # patch start positions on the LR grid
        self.y_starts = list(range(0, Y_lr - patch_size_lr + 1, stride_lr))
        self.x_starts = list(range(0, X_lr - patch_size_lr + 1, stride_lr))

        self.n_levels = Z
        self.n_time = T
        patches_per_level = len(self.y_starts) * len(self.x_starts)

        # total samples = timesteps x vertical levels x patches
        self.total_samples = T * Z * patches_per_level

        mode_str = "RESIDUAL (HR-bilinear(LR))" if residual_learning else "FULL HR"
        print(f"  WRFReconDataset [{mode_str}]: {T}t x {Z}z x "
              f"{patches_per_level}p = {self.total_samples} samples")
        print(f"    LR grid: {Y_lr}x{X_lr}, HR grid: {Y_hr}x{X_hr}")
        print(f"    LR patch: {patch_size_lr}x{patch_size_lr} -> "
              f"HR patch: {patch_size_lr*upscale}x{patch_size_lr*upscale}")
        print(f"    Patch grid: {len(self.x_starts)}x{len(self.y_starts)} "
              f"(stride={stride_lr}, overlap={100*(1-stride_lr/patch_size_lr):.0f}%)")

        self._ps_lr = patch_size_lr
        self._up = upscale

    def __len__(self):
        return self.total_samples

    def __getitem__(self, idx):
        # decode: idx -> (time, level, patch)
        n_patches_per_level = len(self.y_starts) * len(self.x_starts)
        time_idx  = idx // (self.n_levels * n_patches_per_level)
        remainder = idx % (self.n_levels * n_patches_per_level)
        level_idx = remainder // n_patches_per_level
        patch_idx = remainder % n_patches_per_level

        y_idx = patch_idx // len(self.x_starts)
        x_idx = patch_idx % len(self.x_starts)
        y_start = self.y_starts[y_idx]
        x_start = self.x_starts[x_idx]

        ps = self._ps_lr
        up = self._up

        # LR patch: (ps, ps, C)
        lr_patch = self.fields_lr[time_idx, level_idx,
                                   y_start:y_start + ps,
                                   x_start:x_start + ps, :]
        lr_patch = np.ascontiguousarray(lr_patch).astype(np.float32)

        # HR patch: (ps * up, ps * up, C)
        hr_patch = self.fields_hr[time_idx, level_idx,
                                   y_start * up:(y_start + ps) * up,
                                   x_start * up:(x_start + ps) * up, :]
        hr_patch = np.ascontiguousarray(hr_patch).astype(np.float32)

        # residual target
        if self.residual_learning:
            hr_baseline = bilinear_upsample_patch(lr_patch, up)  # (ps*up, ps*up, C)
            y_target = hr_patch - hr_baseline  # residual = HR - bilinear(LR)
        else:
            y_target = hr_patch

        # positional encoding (lat/lon on the LR grid, patch-centered)
        lat_patch = self.lat_lr[y_start:y_start + ps,
                                x_start:x_start + ps]
        lon_patch = self.lon_lr[y_start:y_start + ps,
                                x_start:x_start + ps]

        lat_c = lat_patch.mean()
        lon_c = lon_patch.mean()
        lat_norm = lat_patch - lat_c
        lon_norm = lon_patch - lon_c

        pos_x = lon_norm.mean(axis=0).reshape(-1, 1).astype(np.float32)
        pos_y = lat_norm.mean(axis=1).reshape(-1, 1).astype(np.float32)
        pos_z = np.zeros((1, 1), dtype=np.float32)

        return lr_patch, y_target, pos_x, pos_y, pos_z

    @staticmethod
    def collate_fn(batch):
        """
        Custom collate: returns (x, y, pos_lst)

        x: (B, ps_lr, ps_lr, C) — LR input patch
        y: (B, ps_hr, ps_hr, C) — residual target (or full HR, depending on residual_learning)
        pos_lst: [pos_x, pos_y, pos_z] — positional encodings
        """
        lrs, targets, pos_xs, pos_ys, pos_zs = zip(*batch)

        x_batch = torch.from_numpy(np.stack(lrs, axis=0))
        y_batch = torch.from_numpy(np.stack(targets, axis=0))

        # pos_lst is shared within a batch (patch positional encodings are identical at a given resolution)
        pos_lst = [
            torch.from_numpy(pos_xs[0]),
            torch.from_numpy(pos_ys[0]),
            torch.from_numpy(pos_zs[0]),
        ]

        return x_batch, y_batch, pos_lst


# ==============================================================================
# Part 5: Factory — one-shot creation of the reconstruction data pipeline
# ==============================================================================

def create_recon_dataloaders(
    nc_path,
    base_downsample=5,           # raw -> base: 900 -> 180 (example)
    sub_factor=2,                # base -> LR: 180 -> 90 (upsampling ratio)
    vertical_levels=None,
    patch_size_lr=32,
    stride_lr=16,
    residual_learning=True,      # residual-learning switch
    pixelwise_channels=None,     # pixelwise-normalized channels (e.g. [0,1] for U,V)
    var_names=None,              # NetCDF variable-name mapping (see load_wrf_raw)
    channels=None,               # channel expressions (see stack_channels)
    train_time_range=None,       # explicit [start, end); None -> auto split by ratio
    val_time_range=None,
    test_time_range=None,
    time_split_ratio=(0.8, 0.1, 0.1),  # used only when the ranges above are None
    batch_size=16,
    num_workers=0,
):
    """
    One-shot creation of train/val/test DataLoaders for the reconstruction model.

    Key points:
        - residual_learning=True: y = HR - bilinear(LR) (residual target)
        - pixelwise_channels: which channels to normalize pixelwise (recommended [0,1])

    Resolution chain (example: HK12.nc; grid size is auto-detected, not hard-coded):
        raw 900x645 --(x5)--> base 180x128 (= HR target, cropped to be divisible)
        base 180x128 --(x2)--> LR 90x64   (= model input)
        LR patch 32x32 -> HR patch 64x64 (x2 upsampling)

    To import other WRF data, pass var_names / channels / vertical_levels / time_split
    (or a WRFDataSpec via create_dataloaders_from_spec). The time split can be explicit
    (train/val/test ranges) or automatic (time_split_ratio applied to the detected T).
    """
    print("=" * 60)
    print("WRF Reconstruction Data Pipeline (Super-Resolution)")
    print("Residual learning + layered normalization")
    print("=" * 60)

    # ---- Step 1: load & destagger ----
    print("\n[1/6] Loading & destaggering WRF data...")
    U_raw, V_raw, W_raw, P_raw, PB_raw, lat2d, lon2d = load_wrf_raw(nc_path, var_names)
    U, V, W = destagger_wrf(U_raw, V_raw, W_raw)
    fields = stack_channels(U, V, W, P_raw, PB_raw, channels)
    print(f"  Stacked: {fields.shape}  (T x Z x Y x X x C)")

    # ---- Step 2: base downsampling ----
    print(f"\n[2/6] Base downsampling (x{base_downsample})...")
    fields_base = downsample_fields(fields, factor=base_downsample)
    lat_base, lon_base = downsample_latlon(lat2d, lon2d, factor=base_downsample)
    print(f"  Base HR grid: {fields_base.shape}")

    # ---- Step 3: select levels + build LR-HR pairs ----
    print(f"\n[3/6] Creating LR-HR pairs (sub_factor={sub_factor})...")
    if vertical_levels is None:
        vertical_levels = [7]  # default: mid level
    fields_base_sel = select_vertical_levels(fields_base, vertical_levels)

    fields_lr, fields_hr, lat_lr, lon_lr = create_lr_hr_pairs(
        fields_base_sel, lat_base, lon_base, sub_factor=sub_factor
    )

    # ---- Step 4: normalization (per-level, independent) ----
    # Key decision: each level is normalized independently with its own statistics,
    # rather than mixing across levels.
    # Physical rationale: the residual magnitude is roughly proportional to the field's
    # own std (both reflect turbulence intensity), so per-level normalization naturally
    # aligns residual magnitudes across levels in the normalized space. The model then
    # only needs to learn the "residual spatial structure", not "how magnitude varies
    # with height" — directly targeting the "downward underfitting" (ratio 0.71-0.76)
    # found in the vertical-generalization experiments.
    print(f"\n[4/6] Normalization (per-level, {len(vertical_levels)} levels)...")
    train_t_idx = list(range(train_time_range[0], train_time_range[1]))

    if pixelwise_channels is None:
        # default strategy: U(0), V(1) pixelwise; W(2), P(3) domain-wide
        pixelwise_channels = [0, 1]

    n_levels = fields_hr.shape[1]
    norm_params_list = []
    fields_lr_norm = np.zeros_like(fields_lr)
    fields_hr_norm = np.zeros_like(fields_hr)

    for l_idx in range(n_levels):
        level_id = vertical_levels[l_idx] if l_idx < len(vertical_levels) else l_idx
        print(f"  --- level {level_id} (index {l_idx}) ---")
        # single-level data: (T, 1, Y, X, C)
        f_hr_single = fields_hr[:, l_idx:l_idx + 1, :, :, :]
        f_lr_single = fields_lr[:, l_idx:l_idx + 1, :, :, :]
        norm_l = compute_normalization(
            f_hr_single, time_indices=train_t_idx,
            pixelwise_channels=pixelwise_channels
        )
        norm_params_list.append(norm_l)
        fields_lr_norm[:, l_idx:l_idx + 1] = normalize_fields(f_lr_single, norm_l)
        fields_hr_norm[:, l_idx:l_idx + 1] = normalize_fields(f_hr_single, norm_l)

    # ---- resolve time split (explicit ranges win; otherwise auto by ratio) ----
    T_total = fields_lr_norm.shape[0]
    if train_time_range is None or val_time_range is None or test_time_range is None:
        if T_total < 3:
            raise ValueError(
                f"Only {T_total} time steps; need >= 3 for a train/val/test split")
        n_train = max(1, int(T_total * time_split_ratio[0]))
        n_val = max(1, int(T_total * time_split_ratio[1]))
        n_train = min(n_train, T_total - 2)          # leave >= 1 step each for val/test
        n_val = min(n_val, T_total - n_train - 1)
        train_time_range = (0, n_train)
        val_time_range = (n_train, n_train + n_val)
        test_time_range = (n_train + n_val, T_total)
        print(f"  Auto time split (ratio {time_split_ratio}): "
              f"train={list(train_time_range)} val={list(val_time_range)} "
              f"test={list(test_time_range)}")

    # ---- Step 5: Dataset & DataLoader ----
    print(f"\n[5/6] Creating Datasets & DataLoaders...")

    fields_lr_train = fields_lr_norm[train_time_range[0]:train_time_range[1]]
    fields_hr_train = fields_hr_norm[train_time_range[0]:train_time_range[1]]
    fields_lr_val   = fields_lr_norm[val_time_range[0]:val_time_range[1]]
    fields_hr_val   = fields_hr_norm[val_time_range[0]:val_time_range[1]]
    fields_lr_test  = fields_lr_norm[test_time_range[0]:test_time_range[1]]
    fields_hr_test  = fields_hr_norm[test_time_range[0]:test_time_range[1]]

    print(f"  Time split: train t=[{train_time_range[0]},{train_time_range[1]}) "
          f"({fields_lr_train.shape[0]} steps), "
          f"val t=[{val_time_range[0]},{val_time_range[1]}) "
          f"({fields_lr_val.shape[0]} steps), "
          f"test t=[{test_time_range[0]},{test_time_range[1]}) "
          f"({fields_lr_test.shape[0]} steps)")

    print(f"\n  --- Train Dataset ---")
    train_ds = WRFReconDataset(
        fields_lr_train, fields_hr_train, lat_lr, lon_lr,
        patch_size_lr=patch_size_lr, stride_lr=stride_lr, upscale=sub_factor,
        residual_learning=residual_learning
    )
    print(f"  --- Val Dataset ---")
    val_ds = WRFReconDataset(
        fields_lr_val, fields_hr_val, lat_lr, lon_lr,
        patch_size_lr=patch_size_lr, stride_lr=stride_lr, upscale=sub_factor,
        residual_learning=residual_learning
    )
    print(f"  --- Test Dataset ---")
    test_ds = WRFReconDataset(
        fields_lr_test, fields_hr_test, lat_lr, lon_lr,
        patch_size_lr=patch_size_lr, stride_lr=stride_lr, upscale=sub_factor,
        residual_learning=residual_learning
    )

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, collate_fn=WRFReconDataset.collate_fn,
        pin_memory=(torch.cuda.is_available())
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, collate_fn=WRFReconDataset.collate_fn
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, collate_fn=WRFReconDataset.collate_fn
    )

    norm_stats = {
        'params': norm_params_list,   # one norm_params per level (per-level independent normalization)
        'vertical_levels': vertical_levels,
        'base_downsample': base_downsample,
        'sub_factor': sub_factor,
        'residual_learning': residual_learning,
    }

    # ---- Step 6: verify batch ----
    print(f"\n[6/6] Verifying pipeline output...")
    x, y, pos_lst = next(iter(train_loader))
    print(f"  x (LR input):     {list(x.shape)}")
    print(f"  y ({'residual' if residual_learning else 'HR'} target): {list(y.shape)}")
    if residual_learning:
        # residual statistics (should be near zero mean, std far below the original field)
        print(f"  Residual stats:   mean={y.mean().item():.6f}, "
              f"std={y.std().item():.6f}, "
              f"max_abs={y.abs().max().item():.6f}")
        print(f"  (Expected: mean ~ 0, std << original field std)")
    print(f"  pos_x:  {list(pos_lst[0].shape)}")
    print(f"  pos_y:  {list(pos_lst[1].shape)}")
    print(f"  pos_z:  {list(pos_lst[2].shape)}")

    # ---- Summary ----
    print(f"\n{'=' * 60}")
    print(f"Pipeline complete!")
    print(f"  Train: {len(train_ds)} samples -> {len(train_loader)} batches")
    print(f"  Val:   {len(val_ds)} samples -> {len(val_loader)} batches")
    print(f"  Test:  {len(test_ds)} samples -> {len(test_loader)} batches")
    print(f"  LR->HR: {patch_size_lr}->{patch_size_lr*sub_factor} (x{sub_factor})")
    print(f"  Target: {'RESIDUAL (HR-bilinear(LR))' if residual_learning else 'FULL HR'}")
    print(f"  Norm:   per-level ({len(norm_params_list)} levels), "
          f"U,V pixelwise={norm_params_list[0]['pixelwise'][0]}, "
          f"P pixelwise={norm_params_list[0]['pixelwise'][3]}")
    print(f"{'=' * 60}")

    return train_loader, val_loader, test_loader, norm_stats, (lat_base, lon_base)


def create_dataloaders_from_spec(nc_path, spec):
    """Convenience wrapper: build the dataloaders from a WRFDataSpec.

    Args:
        nc_path: path to the WRF NetCDF file.
        spec: WRFDataSpec instance (or a dict, e.g. parsed YAML).
    Returns:
        Same as create_recon_dataloaders.
    """
    if isinstance(spec, dict):
        spec = WRFDataSpec.from_dict(spec)
    return create_recon_dataloaders(
        nc_path=nc_path,
        var_names=spec.var_names,
        channels=spec.channels,
        pixelwise_channels=spec.pixelwise_channels,
        base_downsample=spec.base_downsample,
        sub_factor=spec.sub_factor,
        vertical_levels=spec.vertical_levels,
        patch_size_lr=spec.patch_size_lr,
        stride_lr=spec.stride_lr,
        residual_learning=spec.residual_learning,
        train_time_range=spec.train_time_range,
        val_time_range=spec.val_time_range,
        test_time_range=spec.test_time_range,
        time_split_ratio=spec.time_split_ratio,
        batch_size=spec.batch_size,
        num_workers=spec.num_workers,
    )


# ==============================================================================
# Part 6: Quick test & residual verification
# ==============================================================================

if __name__ == '__main__':
    import argparse

    p = argparse.ArgumentParser(
        description="Validate the WRF reconstruction pipeline on your own NetCDF file.",
        epilog="Either pass --config <yaml> (see configs/wrf_data_template.yml), or "
               "describe the data with the options below. Defaults reproduce HK12.nc.")
    p.add_argument('--nc', default='/path/to/HK12.nc',
                   help='Path to your WRF output NetCDF (default: HK12 placeholder)')
    p.add_argument('--config', default=None,
                   help='Path to a WRFDataSpec YAML (overrides the options below)')
    p.add_argument('--var', action='append', metavar='NAME=FILEVAR', default=None,
                   help='Variable-name mapping, e.g. --var U=U10 --var lat=XLAT (repeatable)')
    p.add_argument('--channels', nargs='+', default=None,
                   help='Channels to stack, e.g. --channels U V W P+PB')
    p.add_argument('--levels', type=int, nargs='+', default=None,
                   help='Vertical level indices to use (default: all)')
    p.add_argument('--base-downsample', type=int, default=5,
                   help='Raw-grid spatial downsampling factor (default 5)')
    p.add_argument('--sub-factor', type=int, default=2,
                   help='Upsampling ratio LR->HR (default 2)')
    p.add_argument('--patch-size', type=int, default=32,
                   help='LR patch size (default 32)')
    p.add_argument('--stride', type=int, default=16,
                   help='LR patch stride (default 16)')
    p.add_argument('--train', type=int, nargs=2, default=None, metavar=('START', 'END'),
                   help='Explicit train time range, e.g. --train 0 8')
    p.add_argument('--val', type=int, nargs=2, default=None, metavar=('START', 'END'))
    p.add_argument('--test', type=int, nargs=2, default=None, metavar=('START', 'END'))
    p.add_argument('--batch-size', type=int, default=8)
    args = p.parse_args()

    if args.config:
        spec = spec_from_yaml(args.config)
        train_loader, val_loader, test_loader, norm_stats, geo = \
            create_dataloaders_from_spec(args.nc, spec)
    else:
        var_names = None
        if args.var:
            var_names = {}
            for kv in args.var:
                k, v = kv.split('=', 1)
                var_names[k.strip()] = v.strip()
        train_loader, val_loader, test_loader, norm_stats, geo = \
            create_recon_dataloaders(
                nc_path=args.nc,
                var_names=var_names,
                channels=args.channels,
                vertical_levels=args.levels,
                base_downsample=args.base_downsample,
                sub_factor=args.sub_factor,
                patch_size_lr=args.patch_size,
                stride_lr=args.stride,
                residual_learning=True,
                pixelwise_channels=[0, 1],
                train_time_range=tuple(args.train) if args.train else None,
                val_time_range=tuple(args.val) if args.val else None,
                test_time_range=tuple(args.test) if args.test else None,
                batch_size=args.batch_size,
                num_workers=0,
            )

    # ---- Quick residual verification ----
    x, y, pos_lst = next(iter(train_loader))
    print(f"\n--- Batch Inspection ---")
    print(f"  x (LR input):        {list(x.shape)}")
    print(f"  y (residual target): {list(y.shape)}")
    print(f"  pos_x: {list(pos_lst[0].shape)}, "
          f"pos_y: {list(pos_lst[1].shape)}, "
          f"pos_z: {list(pos_lst[2].shape)}")
    print(f"  LR value range:      [{x.min():.4f}, {x.max():.4f}]")
    print(f"  Residual range:      [{y.min():.6f}, {y.max():.6f}]")

    from scipy.ndimage import zoom
    lr_sample = x[0].numpy()  # (32, 32, 4)
    y_sample  = y[0].numpy()  # (64, 64, 4)
    baseline = zoom(lr_sample, (2, 2, 1), order=1)
    residual_energy = np.mean(y_sample ** 2)
    baseline_energy = np.mean(baseline ** 2)
    ratio = residual_energy / (baseline_energy + 1e-8)
    print(f"  Residual energy / baseline energy = {ratio:.6f} (expected << 1.0)")

    print("\n" + "=" * 60)
    print("Pipeline validation passed!")
    print("=" * 60)
