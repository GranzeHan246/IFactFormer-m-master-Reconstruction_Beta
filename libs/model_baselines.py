"""
model_baselines.py — baseline models for the architecture-comparison experiments.

Two baseline encoders compared against IFactFormer-Recon:
  1. CNNReconModel : pure CNN encoder (EDSR style) + shared ReconDecoder
  2. FNOReconModel : FNO spectral-domain encoder + shared ReconDecoder

Design principle (controlled comparison for clean attribution):
  - all three architectures share the same ReconDecoder (the only varying factor is the encoder)
  - the forward signature matches ReconModel exactly: forward(u, pos_lst)
  - encoder parameter counts are aligned at ~515K (dim=64), the decoder stays at 759K
  - residual-learning target, L1+ESC loss, and training protocol are identical to the baseline

Comparison dimensions:
  - pure CNN -> "convolution vs factorized attention"
  - FNO      -> "spectral operator vs spatial-domain low-rank kernel"
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from types import SimpleNamespace

from libs.model_recon import ReconDecoder, ReconResBlock, ReconModel


# ==============================================================================
# 1. Pure CNN encoder (EDSR style)
# ==============================================================================

class CNNEncoder(nn.Module):
    """Pure convolutional encoder — extracts features in LR space via stacked residual blocks.

    dim=64, n_blocks=7 -> ~520K parameters, aligned with the IFactFormer encoder (~515K).
    """
    def __init__(self, in_dim, dim, n_blocks=7):
        super().__init__()
        self.to_in = nn.Conv2d(in_dim, dim, 3, padding=1)
        self.blocks = nn.Sequential(
            *[ReconResBlock(dim) for _ in range(n_blocks)])

    def forward(self, x):
        # x: (B, C, nx, ny) -> (B, dim, nx, ny)
        return self.blocks(self.to_in(x))


# ==============================================================================
# 2. FNO encoder (spectral-domain operator)
# ==============================================================================

class FNOBlock(nn.Module):
    """Fourier Neural Operator spectral-convolution block (2D, real input via rfft2).

    Applies a learnable complex linear transform to the truncated modes in the
    frequency domain, then adds a spatial residual branch after the inverse
    transform. Based on the standard FNO2d implementation of Li et al. (ICLR 2021).
    """
    def __init__(self, channels, modes):
        super().__init__()
        self.modes = modes
        scale = 1.0 / (channels * channels)
        # one set of spectral weights for positive and negative frequencies each
        self.weights1 = nn.Parameter(
            scale * torch.rand(channels, channels, modes, modes,
                               dtype=torch.cfloat))
        self.weights2 = nn.Parameter(
            scale * torch.rand(channels, channels, modes, modes,
                               dtype=torch.cfloat))
        # spatial residual branch (1x1 convolution)
        self.w = nn.Conv2d(channels, channels, 1)

    @staticmethod
    def _mul(x, w):
        # (B, Cin, m, m) x (Cin, Cout, m, m) -> (B, Cout, m, m)
        return torch.einsum('bixy,ioxy->boxy', x, w)

    def forward(self, x):
        B, C, H, W = x.shape
        x_ft = torch.fft.rfft2(x, norm='ortho')      # (B, C, H, W//2+1)
        out_ft = torch.zeros_like(x_ft)
        m = self.modes
        out_ft[:, :, :m, :m] = self._mul(x_ft[:, :, :m, :m], self.weights1)
        out_ft[:, :, -m:, :m] = self._mul(x_ft[:, :, -m:, :m], self.weights2)
        x = torch.fft.irfft2(out_ft, s=(H, W), norm='ortho')
        return x + self.w(x)


class FNOEncoder(nn.Module):
    """FNO spectral-domain encoder — lifting followed by stacked FNOBlocks.

    dim=64, modes=4, n_layers=2 -> ~532K parameters, aligned with the baseline encoders.
    Note: `modes` is the spectral-truncation hyperparameter; the spectral weights grow
    with dim^2 * modes^2, so modes=4 is the default to keep parameter counts aligned
    and the comparison clean. The final value is determined by scanning --fno-modes
    (too small a value truncates low frequencies too aggressively and underfits, so a
    trade-off between accuracy and parameter count is required).
    """
    def __init__(self, in_dim, dim, modes=4, n_layers=2):
        super().__init__()
        self.lifting = nn.Conv2d(in_dim, dim, 1)
        self.blocks = nn.ModuleList(
            [FNOBlock(dim, modes) for _ in range(n_layers)])

    def forward(self, x):
        # x: (B, C, nx, ny) -> (B, dim, nx, ny)
        x = self.lifting(x)
        for blk in self.blocks:
            x = F.gelu(blk(x))
        return x


# ==============================================================================
# 3. Base class + two baseline models
# ==============================================================================

class _BaseReconModel(nn.Module):
    """Base class for baseline models: arbitrary encoder + shared ReconDecoder.

    Handles the same 6D input as ReconModel, (B, T=1, nx, ny, nz=1, C),
    and outputs the (B, nx*upscale, ny*upscale, C) residual.
    """
    def __init__(self, config, encoder):
        super().__init__()
        self.upscale = getattr(config, 'upscale', 2)
        self.encoder = encoder

        decoder_hidden = getattr(config, 'decoder_hidden_dim', config.dim)
        n_res_blocks = getattr(config, 'n_res_blocks', 8)
        use_norm = getattr(config, 'use_norm', True)

        self.decoder = ReconDecoder(
            in_dim=config.dim,
            out_dim=config.out_dim,
            hidden_dim=decoder_hidden,
            n_res_blocks=n_res_blocks,
            upscale=self.upscale,
            use_norm=use_norm,
        )

    def forward(self, u, pos_lst):
        b, t, nx, ny, nz, c = u.shape
        u = u[:, 0, :, :, 0, :]      # (B, nx, ny, C) — drop T and nz dims
        u = u.permute(0, 3, 1, 2)    # (B, C, nx, ny)
        u = self.encoder(u)          # (B, dim, nx, ny)
        u = self.decoder(u)          # (B, out_dim, nx*u, ny*u)
        return u.permute(0, 2, 3, 1)  # (B, nx*u, ny*u, out_dim)


class CNNReconModel(_BaseReconModel):
    def __init__(self, config):
        encoder = CNNEncoder(
            config.in_dim, config.dim,
            getattr(config, 'n_cnn_blocks', 7))
        super().__init__(config, encoder)


class FNOReconModel(_BaseReconModel):
    def __init__(self, config):
        encoder = FNOEncoder(
            config.in_dim, config.dim,
            getattr(config, 'fno_modes', 4),
            getattr(config, 'fno_layers', 2))
        super().__init__(config, encoder)


# ==============================================================================
# Quick verification
# ==============================================================================

def count_params_real(model):
    """Real parameter count: complex parameters counted as 2 (real + imag), reflecting true memory/capacity."""
    c = 0
    for p in model.parameters():
        n = p.numel()
        if p.is_complex():
            n *= 2
        c += n
    return c


def _split_params(model):
    enc = sum(count_params_real(m) for n, m in model.named_modules()
              if n == 'encoder')
    dec = sum(count_params_real(m) for n, m in model.named_modules()
              if n == 'decoder')
    return enc, dec


# ==============================================================================
# 4. Model factory + multi-architecture checkpoint loading (shared by train/eval scripts)
# ==============================================================================

MODEL_REGISTRY = {
    'ifformer': ReconModel,
    'cnn': CNNReconModel,
    'fno': FNOReconModel,
}


def build_model(model_type, config):
    """Instantiate a model by type, returning an nn.Module."""
    if model_type not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model_type={model_type!r}, "
            f"expected one of {list(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[model_type](config)


def _safe_torch_load(ckpt_path, device):
    """Load a checkpoint, compatible with torch 1.x (no weights_only) and 2.x."""
    try:
        return torch.load(ckpt_path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(ckpt_path, map_location=device)


def load_model_from_checkpoint(ckpt_path, device):
    """Load a model from a checkpoint, auto-detecting architecture and config (multi-architecture support).

    Supports two checkpoint kinds:
      - new: contains 'model_type' and 'config' (produced by the training scripts after the multi-architecture refactor)
      - old: missing those fields -> defaults to ifformer, infers dim from the state_dict
    Returns (model, model_cfg, model_type).
    """
    ckpt = _safe_torch_load(ckpt_path, device)
    state_dict = ckpt['model_state_dict']
    model_type = ckpt.get('model_type', 'ifformer')
    cfg = ckpt.get('config', {})

    dim = cfg.get('dim')
    if dim is None:
        # old checkpoint: infer dim from the state_dict keys
        if 'to_in.2.weight' in state_dict:
            dim = state_dict['to_in.2.weight'].shape[0]
        elif 'encoder.to_in.weight' in state_dict:
            dim = state_dict['encoder.to_in.weight'].shape[0]
        elif 'encoder.lifting.weight' in state_dict:
            dim = state_dict['encoder.lifting.weight'].shape[0]
        else:
            dim = 64

    n_layer = cfg.get('n_layer', 8)
    n_res = cfg.get('n_res_blocks', 8)
    upscale = cfg.get('upscale', 2)
    n_cnn_blocks = cfg.get('n_cnn_blocks', 7)
    fno_modes = cfg.get('fno_modes', 4)
    fno_layers = cfg.get('fno_layers', 2)

    model_cfg = SimpleNamespace(
        in_dim=4, out_dim=4, in_time_window=1,
        dim=dim, dim_head=dim, heads=5,
        depth=1, n_layer=n_layer, model='IFactFormer_m',
        upscale=upscale, n_res_blocks=n_res,
        decoder_hidden_dim=dim, use_norm=True,
        n_cnn_blocks=n_cnn_blocks, fno_modes=fno_modes, fno_layers=fno_layers,
    )
    model = build_model(model_type, model_cfg).to(device)
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    return model, model_cfg, model_type


if __name__ == '__main__':
    from types import SimpleNamespace
    from libs.model_recon import ReconModel

    base = dict(in_dim=4, out_dim=4, in_time_window=1,
                dim=64, dim_head=64, heads=5, depth=1,
                n_res_blocks=8, decoder_hidden_dim=64, use_norm=True)

    print("=" * 62)
    print("Baseline Models — parameter-count alignment check (complex weights counted 2x)")
    print("=" * 62)

    def report(name, model):
        enc, dec = _split_params(model)
        print(f"  {name:<18} total={count_params_real(model):>9,} "
              f"enc={enc:>9,}  dec={dec:>9,}")

    # baseline IFactFormer (reference)
    cfg = SimpleNamespace(**base, upscale=2, n_layer=8, model='IFactFormer_m')
    report("IFactFormer (s=2)", ReconModel(cfg))

    # pure CNN
    cfg = SimpleNamespace(**base, upscale=2, n_cnn_blocks=7)
    report("CNN (s=2)", CNNReconModel(cfg))

    # FNO
    cfg = SimpleNamespace(**base, upscale=2, fno_modes=4, fno_layers=2)
    report("FNO (s=2)", FNOReconModel(cfg))

    print("-" * 62)
    print("  Forward-shape verification (s=2 and s=4)")
    for up, nx in [(2, 32), (4, 16)]:
        for name, model in [
            ('CNN', CNNReconModel(SimpleNamespace(
                **base, upscale=up, n_cnn_blocks=7))),
            ('FNO', FNOReconModel(SimpleNamespace(
                **base, upscale=up, fno_modes=4, fno_layers=2))),
        ]:
            B, T, NZ, C = 2, 1, 1, 4
            u = torch.randn(B, T, nx, nx, NZ, C)
            pos_lst = [torch.randn(nx, 1), torch.randn(nx, 1),
                       torch.zeros(NZ, 1)]
            with torch.no_grad():
                out = model(u, pos_lst)
            exp = (B, nx * up, nx * up, C)
            assert out.shape == exp, f"{name} s={up}: {out.shape} != {exp}"
            print(f"    {name} s={up}: {tuple(u.shape)} -> {tuple(out.shape)} OK")

    print("\n  OK: All verification passed!")
