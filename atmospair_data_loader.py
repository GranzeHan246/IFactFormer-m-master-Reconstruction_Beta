"""
atmospair_data_loader.py — data loader for the AtmospAIr dataset.

AtmospAIr: ERA5-to-WRF paired downscaling dataset (NeurIPS 2026)
  - 26296 timesteps, 2007-2015, 3-hourly
  - WRF: 112x112 grid, 49 channels
  - data stored as physical quantities with per-channel center/scale normalization parameters

Output format (compatible with the HK12.nc pipeline):
  Dataset.__getitem__ -> (lr_patch, residual_target, pos_x, pos_y, pos_z)
  collate_fn -> (x_batch, y_batch, pos_lst)
"""

import numpy as np
import xarray as xr
import torch
from torch.utils.data import Dataset, DataLoader


# ==============================================================================
# Part 1: data loading (select channels first to avoid memory blowup)
# ==============================================================================

def load_atmospair_wrf(zarr_path, channel_indices, time_slice=None,
                       cache_dir=None):
    """
    Load WRF fields from the AtmospAIr Zarr, selecting only the requested channels.
    Supports .npy caching: the first read from Zarr is saved to cache, and later
    runs load from cache in seconds.

    Zarr storage format: physical quantities (float32) with center/scale parameters,
      normalized = (x - center) / scale
    """
    import os as _os, pickle as _pickle

    # ---- return early on cache hit ----
    if cache_dir is not None:
        cache_key = f"wrf_phys_c{'_'.join(map(str, channel_indices))}.npy"
        cache_path = _os.path.join(cache_dir, cache_key)
        meta_path  = cache_path.replace('.npy', '_meta.pkl')
        if _os.path.exists(cache_path) and _os.path.exists(meta_path):
            print(f"  [Cache hit] Loading from {cache_path} ...")
            wrf_phys = np.load(cache_path, mmap_mode='r')
            with open(meta_path, 'rb') as f:
                meta = _pickle.load(f)
            return (wrf_phys, meta['center'], meta['scale'],
                    meta['variables'], meta['lat2d'], meta['lon2d'],
                    meta['time_vals'])

    # ---- first load: Zarr -> numpy ----
    print(f"  Reading from Zarr (this may take a while over network storage)...")
    ds = xr.open_zarr(zarr_path, consolidated=True)

    if time_slice is not None:
        ds = ds.sel(time=time_slice)

    wrf_phys = ds.wrf.isel(wrf_channel=channel_indices).values
    wrf_center = ds.wrf_center.values[channel_indices].astype(np.float32)
    wrf_scale  = ds.wrf_scale.values[channel_indices].astype(np.float32)
    variables  = [str(ds.wrf_variable.values[i]) for i in channel_indices]
    lat2d = ds.XLAT.values.astype(np.float32)
    lon2d = ds.XLONG.values.astype(np.float32)
    time_vals = ds.time.values  # full time axis
    ds.close()

    # ---- drop NaN timesteps ----
    t_nan = np.any(np.isnan(wrf_phys), axis=(1, 2, 3))
    n_bad = t_nan.sum()
    if n_bad > 0:
        print(f"  [warning] Dropping {n_bad} NaN timesteps "
              f"({n_bad/len(t_nan)*100:.2f}%)")
        wrf_phys  = wrf_phys[~t_nan]
        time_vals = time_vals[~t_nan]
    else:
        print(f"  OK: No NaN in data")

    # ---- save cache ----
    if cache_dir is not None:
        _os.makedirs(cache_dir, exist_ok=True)
        print(f"  Saving cache to {cache_path} ...")
        np.save(cache_path, wrf_phys)
        with open(meta_path, 'wb') as f:
            _pickle.dump(dict(center=wrf_center, scale=wrf_scale,
                              variables=variables, lat2d=lat2d,
                              lon2d=lon2d, time_vals=time_vals), f)

    return wrf_phys, wrf_center, wrf_scale, variables, lat2d, lon2d, time_vals


# ==============================================================================
# Part 2: normalization
# ==============================================================================

def normalize_channels(wrf_phys, wrf_center, wrf_scale, variables):
    """
    Per-channel Z-score normalization: (x - center) / scale.

    AtmospAIr's center/scale are the per-channel domain-wide mean/std.
    """
    C = wrf_phys.shape[1]
    fields_norm = np.zeros_like(wrf_phys)
    for c in range(C):
        fields_norm[:, c] = (wrf_phys[:, c] - wrf_center[c]) / \
                            np.maximum(wrf_scale[c], 1e-8)

    # (T, C, H, W) -> (T, H, W, C)  to match the pipeline layout
    fields_norm = np.transpose(fields_norm, (0, 2, 3, 1)).astype(np.float32)

    print(f"  Normalized {C} channels: {variables}")
    for c in range(C):
        print(f"    [{c}] {variables[c]:12s}: "
              f"center={wrf_center[c]:.4f}, scale={wrf_scale[c]:.4f}")

    norm_params = {
        'mean': wrf_center,
        'std':  wrf_scale,
        'pixelwise': [False] * C,
        'names': variables,
    }
    return fields_norm, norm_params


# ==============================================================================
# Part 3: LR-HR pairing
# ==============================================================================

def create_lr_hr_pairs(fields, sub_factor=2):
    """
    Build LR-HR pairs via anti-aliased downsampling.

    fields: (T, H, W, C)
    Returns: fields_lr (T, H/sub, W/sub, C), fields_hr (T, H, W, C)
    """
    from scipy.ndimage import uniform_filter
    T, H, W, C = fields.shape

    H_clean = (H // sub_factor) * sub_factor
    W_clean = (W // sub_factor) * sub_factor
    if H_clean != H or W_clean != W:
        print(f"  Cropping: {H}x{W} -> {H_clean}x{W_clean}")
        fields = fields[:, :H_clean, :W_clean, :]

    fields_smooth = uniform_filter(
        fields, size=(1, sub_factor, sub_factor, 1), mode='reflect')
    fields_lr = fields_smooth[:, ::sub_factor, ::sub_factor, :].astype(np.float32)

    H_lr, W_lr = fields_lr.shape[1:3]
    print(f"  LR-HR: LR={H_lr}x{W_lr} -> HR={H_clean}x{W_clean} (x{sub_factor})")
    return fields_lr, fields


def bilinear_upsample(lr_patch, upscale):
    """Bilinear upsampling."""
    from scipy.ndimage import zoom
    return zoom(lr_patch, (upscale, upscale, 1), order=1)


# ==============================================================================
# Part 4: Dataset
# ==============================================================================

class AtmospAIrReconDataset(Dataset):
    """
    Fully interface-compatible with WRFReconDataset.

    Output: (lr_patch, residual_or_full_hr, pos_x, pos_y, pos_z)
    """

    def __init__(self, fields_lr, fields_hr, lat2d=None, lon2d=None,
                 patch_size_lr=32, stride_lr=16, upscale=2,
                 residual_learning=True, max_samples=None):
        super().__init__()
        self.fields_lr = fields_lr
        self.fields_hr = fields_hr
        self.lat2d = lat2d
        self.lon2d = lon2d
        self.patch_size_lr = patch_size_lr
        self.upscale = upscale
        self.residual_learning = residual_learning

        T, H_lr, W_lr, C = fields_lr.shape
        H_hr, W_hr = fields_hr.shape[1:3]

        assert H_hr == H_lr * upscale
        assert W_hr == W_lr * upscale

        self.y_starts = list(range(0, H_lr - patch_size_lr + 1, stride_lr))
        self.x_starts = list(range(0, W_lr - patch_size_lr + 1, stride_lr))
        patches_per = len(self.y_starts) * len(self.x_starts)

        # optional: cap samples per epoch (controls training time on large datasets)
        total = T * patches_per
        self.total_samples = min(total, max_samples) if max_samples else total
        self._use_sampling = max_samples is not None and max_samples < total
        self._T = T
        self._pp = patches_per
        self._ps = patch_size_lr
        self._up = upscale

        mode = "RESIDUAL" if residual_learning else "FULL"
        limit_str = f" (capped to {self.total_samples:,})" if self._use_sampling else ""
        print(f"  AtmospAIrReconDataset [{mode}]: {T}t x {patches_per}p "
              f"= {total:,} samples{limit_str}")
        print(f"    LR: {H_lr}x{W_lr}, HR: {H_hr}x{W_hr}, "
              f"patch: {patch_size_lr}x{patch_size_lr}")
        if self._use_sampling:
            print(f"    Using random sampling (max_samples={max_samples:,})")

    def __len__(self):
        return self.total_samples

    def __getitem__(self, idx):
        if self._use_sampling:
            # random sampling: cover time and space uniformly
            time_idx = np.random.randint(0, self._T)
            y_idx = np.random.randint(0, len(self.y_starts))
            x_idx = np.random.randint(0, len(self.x_starts))
        else:
            time_idx = idx // self._pp
            remainder = idx % self._pp
            y_idx = remainder // len(self.x_starts)
            x_idx = remainder % len(self.x_starts)

        y_start = self.y_starts[y_idx]
        x_start = self.x_starts[x_idx]
        ps = self._ps
        up = self._up

        lr_patch = self.fields_lr[time_idx,
                                   y_start:y_start + ps,
                                   x_start:x_start + ps, :]
        lr_patch = np.ascontiguousarray(lr_patch).astype(np.float32)

        hr_patch = self.fields_hr[time_idx,
                                   y_start * up:(y_start + ps) * up,
                                   x_start * up:(x_start + ps) * up, :]
        hr_patch = np.ascontiguousarray(hr_patch).astype(np.float32)

        if self.residual_learning:
            hr_baseline = bilinear_upsample(lr_patch, up)
            y_target = hr_patch - hr_baseline
        else:
            y_target = hr_patch

        # positional encoding: prefer lat/lon, fall back to grid coordinates
        if self.lat2d is not None:
            # lat2d/lon2d are already downsampled to LR resolution in the factory; take the patch directly
            lat_patch = self.lat2d[y_start:y_start + ps, x_start:x_start + ps]
            lon_patch = self.lon2d[y_start:y_start + ps, x_start:x_start + ps]
            lat_c = lat_patch.mean()
            lon_c = lon_patch.mean()
            pos_x = ((lon_patch - lon_c).mean(axis=0)
                     .reshape(-1, 1).astype(np.float32))
            pos_y = ((lat_patch - lat_c).mean(axis=1)
                     .reshape(-1, 1).astype(np.float32))
        else:
            pos_x = np.linspace(0, 1, ps, dtype=np.float32).reshape(-1, 1)
            pos_y = np.linspace(0, 1, ps, dtype=np.float32).reshape(-1, 1)

        pos_z = np.zeros((1, 1), dtype=np.float32)
        return lr_patch, y_target, pos_x, pos_y, pos_z

    @staticmethod
    def collate_fn(batch):
        lrs, targets, pos_xs, pos_ys, pos_zs = zip(*batch)
        x_batch = torch.from_numpy(np.stack(lrs, axis=0))
        y_batch = torch.from_numpy(np.stack(targets, axis=0))
        pos_lst = [torch.from_numpy(pos_xs[0]),
                   torch.from_numpy(pos_ys[0]),
                   torch.from_numpy(pos_zs[0])]
        return x_batch, y_batch, pos_lst


# ==============================================================================
# Part 5: Factory
# ==============================================================================

def create_atmospair_dataloaders(
    zarr_path,
    channel_indices=None,
    sub_factor=2,
    patch_size_lr=32,
    stride_lr=16,
    residual_learning=True,
    train_years=(2007, 2014),
    val_years=(2014, 2015),
    test_years=(2015, 2016),
    batch_size=16,
    max_train_samples=None,
    num_workers=0,
    prefetch_factor=2,
    cache_dir=None,       # cache directory (e.g. "./cache") — slow first run, seconds afterwards
):
    """
    One-shot creation of AtmospAIr reconstruction DataLoaders.

    Args:
        zarr_path:          local path to the AtmospAIr Zarr
        channel_indices:    selected WRF channel indices
        sub_factor:         LR downsampling factor
        patch_size_lr:      LR patch size
        stride_lr:          sliding-window stride
        residual_learning:  residual mode
        train_years:        (start, end) training years
        val_years, test_years: same as above
        batch_size:         batch size
        max_train_samples:  max training samples per epoch (None = all)
        num_workers:        DataLoader workers
        prefetch_factor:    prefetch buffer size (in batches)
    """
    print("=" * 60)
    print("AtmospAIr Reconstruction Data Pipeline")
    print(f"Channels: {channel_indices}, sub={sub_factor}x, "
          f"patch={patch_size_lr}, stride={stride_lr}")
    print("=" * 60)

    if channel_indices is None:
        channel_indices = [0, 1, 2, 31]  # T2, U10, V10, Z_lowest

    # ---- [1/5] Load ----
    print(f"\n[1/5] Loading WRF channels {channel_indices} from {zarr_path}...")
    wrf_phys, center, scale, variables, lat2d, lon2d, time_vals = \
        load_atmospair_wrf(zarr_path, channel_indices, cache_dir=cache_dir)
    print(f"  Shape: {wrf_phys.shape}, "
          f"Channels: {variables}")

    # ---- [2/5] Normalize ----
    print(f"\n[2/5] Normalizing...")
    fields_all, norm_params = normalize_channels(
        wrf_phys, center, scale, variables
    )
    # fields_all: (T, H, W, C)
    del wrf_phys  # free the physical-quantity array

    # ---- [3/5] LR-HR pairing ----
    print(f"\n[3/5] Creating LR-HR pairs (sub_factor={sub_factor})...")
    fields_lr, fields_hr = create_lr_hr_pairs(fields_all, sub_factor)
    del fields_all

    # ---- [4/5] Time split ----
    print(f"\n[4/5] Time-based train/val/test split...")
    t = time_vals  # already synced to the NaN-filtered timesteps

    def _mask(y1, y2):
        return (t >= np.datetime64(f"{y1}-01-01")) & \
               (t < np.datetime64(f"{y2}-01-01"))

    t_mask = _mask(*train_years)
    v_mask = _mask(*val_years)
    e_mask = _mask(*test_years)

    print(f"  Train: {train_years[0]}-{train_years[1]-1} = {t_mask.sum():,} steps")
    print(f"  Val:   {val_years[0]}-{val_years[1]-1} = {v_mask.sum():,} steps")
    print(f"  Test:  {test_years[0]}-{test_years[1]-1} = {e_mask.sum():,} steps")

    f_lr_t = fields_lr[t_mask]; f_hr_t = fields_hr[t_mask]
    f_lr_v = fields_lr[v_mask]; f_hr_v = fields_hr[v_mask]
    f_lr_e = fields_lr[e_mask]; f_hr_e = fields_hr[e_mask]

    # lat/lon of the LR grid (downsampled)
    up = sub_factor
    lat_lr = lat2d[::up, ::up].astype(np.float32)
    lon_lr = lon2d[::up, ::up].astype(np.float32)

    # ---- [5/5] Datasets ----
    print(f"\n[5/5] Creating Datasets & DataLoaders...")
    ds_kw = dict(lat2d=lat_lr, lon2d=lon_lr, patch_size_lr=patch_size_lr,
                 stride_lr=stride_lr, upscale=sub_factor,
                 residual_learning=residual_learning)

    print("  --- Train ---")
    train_ds = AtmospAIrReconDataset(f_lr_t, f_hr_t,
                                      max_samples=max_train_samples, **ds_kw)
    print("  --- Val ---")
    val_ds = AtmospAIrReconDataset(f_lr_v, f_hr_v, **ds_kw)
    print("  --- Test ---")
    test_ds = AtmospAIrReconDataset(f_lr_e, f_hr_e, **ds_kw)

    dl_kw = dict(batch_size=batch_size, num_workers=num_workers,
                 collate_fn=AtmospAIrReconDataset.collate_fn,
                 pin_memory=torch.cuda.is_available(),
                 prefetch_factor=prefetch_factor if num_workers > 0 else None)

    train_loader = DataLoader(train_ds, shuffle=not train_ds._use_sampling,
                              **{k:v for k,v in dl_kw.items() if v is not None})
    val_loader   = DataLoader(val_ds, shuffle=False, **dl_kw)
    test_loader  = DataLoader(test_ds, shuffle=False, **dl_kw)

    n_batches = len(train_loader)
    batches_str = (f"{n_batches:,} batches/epoch"
                   if n_batches > 0 else "0 batches")

    print(f"\n{'=' * 60}")
    print(f"Pipeline complete!")
    print(f"  Channels: {norm_params['names']}")
    print(f"  Train: {len(train_ds):,} samples -> {batches_str}")
    print(f"  Val:   {len(val_ds):,} samples")
    print(f"  Test:  {len(test_ds):,} samples")
    print(f"{'=' * 60}")

    return train_loader, val_loader, test_loader, norm_params


# ==============================================================================
# Part 6: Quick test
# ==============================================================================

if __name__ == '__main__':
    import sys; zarr_path = sys.argv[1] if len(sys.argv) > 1 else None

    if zarr_path is None:
        print("Usage: python atmospair_data_loader.py <atmospair.zarr>\n")
        print("Running synthetic test...\n")
        T, H, W, C = 200, 112, 112, 4; np.random.seed(42)
        f = np.random.randn(T, H, W, C).astype(np.float32) * 0.5
        for t in range(T):
            f[t,:,:,0] += 0.3*np.sin(np.arange(H).reshape(-1,1)/10)
        Hc=(H//2)*2; Wc=(W//2)*2
        fhr=f[:,:Hc,:Wc]; fs=np.zeros_like(fhr)
        from scipy.ndimage import uniform_filter
        for c in range(C):
            fs[...,c]=uniform_filter(fhr[...,c],size=(2,2),mode='reflect')
        flr=fs[:,::2,::2]
        lat=np.arange(flr.shape[1],dtype=np.float32).reshape(-1,1).repeat(flr.shape[2],1)*0.01
        lon=np.arange(flr.shape[2],dtype=np.float32).reshape(1,-1).repeat(flr.shape[1],0)*0.01
        ds=AtmospAIrReconDataset(flr,fhr,lat,lon,32,16,2,True)
        lr,res,px,py,pz=ds[0]
        bl=bilinear_upsample(lr,2)
        r=np.mean(res**2)/(np.mean(bl**2)+1e-8)
        print(f"Samples: {len(ds)} | LR:{lr.shape} Res:{res.shape} | Ratio:{r:.6f}")
        assert r<0.5
        loader=DataLoader(ds,4,True,collate_fn=AtmospAIrReconDataset.collate_fn)
        xb,yb,pl=next(iter(loader))
        print(f"Batch: x{list(xb.shape)} y{list(yb.shape)}")
        print("Synthetic test PASSED")
    else:
        loaders = create_atmospair_dataloaders(zarr_path)
        x, y, pl = next(iter(loaders[0]))
        print(f"\nFirst batch: x={list(x.shape)}, y={list(y.shape)}")
