"""
model_recon.py — IFactFormer-m super-resolution reconstruction model.

Architecture: IFactFormer encoder + CNN upsampling decoder.

Design rationale:
  - Sekiyama et al. (2023): U-Net + residual + global skip connection, optimal for wind-field downscaling
  - Jha et al. (2025): EDSR residual blocks (>=16) outperform SRCNN by 5.23 dB in PSNR
  - Chen et al. (2025): PixelShuffle (SRGAN/SRDRNs) removes excessive blurring
  - Jiang et al. (2024): energy-spectrum constraint (ESC) suppresses non-physical features, applied in the loss
  - FLEX (2025): residual-space modeling + dual-conditioning mechanism, used as architectural reference

Key design choices:
  1. Residual learning: the model outputs the residual (high-frequency detail); HR = bilinear(LR) + output
  2. PixelShuffle upsampling: no checkerboard artifacts, efficient in LR space
  3. L1 loss: produces sharper predictions than MSE

Data flow:
  Input:  (B, 1, 32, 32, 1, 4)   <- LR patch (normalized, U/V pixelwise)
  Output: (B, 64, 64, 4)          <- residual (high-frequency patch)
  HR_final = bilinear(LR, x2) + output

Encoder (shares the original IFactFormer-m core):
  to_in -> FactorizedTransformer(depth x n_layer) -> LR features

Decoder (added for reconstruction):
  squeeze(nz) -> ResBlock x N -> PixelShuffle(x2) -> Conv2d -> residual output
"""

import torch
import torch.nn as nn
from einops import rearrange
from libs.factorization_module import FABlock3D_m, FABlock3D_o
from libs.positional_encoding_module import GaussianFourierFeatureTransform


# ==============================================================================
# Encoder: identical to the original IFactFormer-m core
# ==============================================================================

class FactorizedTransformer(nn.Module):
    """Factorized transformer encoder — original implementation, unchanged."""
    def __init__(self, dim, dim_head, heads, dim_out, depth,
                 n_layer, model, **kwargs):
        super().__init__()
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            layer = nn.ModuleList([])
            layer.append(nn.Sequential(
                GaussianFourierFeatureTransform(3, dim // 2, 8),
                nn.Linear(dim, dim)
            ))
            if model == "IFactFormer_o":
                layer.append(FABlock3D_o(
                    dim, dim_head, dim, heads, dim_out,
                    use_rope=True, **kwargs))
            elif model == "IFactFormer_m":
                layer.append(FABlock3D_m(
                    dim, dim_head, dim, heads, dim_out,
                    use_rope=True, **kwargs))
            self.layers.append(layer)
        self.n_layer = n_layer

    def forward(self, u, pos_lst):
        b, nx, ny, nz, c = u.shape
        nx, ny, nz = (pos_lst[0].shape[0], pos_lst[1].shape[0],
                       pos_lst[2].shape[0])
        pos = torch.stack(torch.meshgrid([
            pos_lst[0].squeeze(-1), pos_lst[1].squeeze(-1),
            pos_lst[2].squeeze(-1)]), dim=-1).reshape(-1, 3)

        for l, (pos_enc, attn_layer) in enumerate(self.layers):
            u += rearrange(pos_enc(pos),
                           '1 (nx ny nz) c -> 1 nx ny nz c',
                           nx=nx, ny=ny, nz=nz)
            for i in range(self.n_layer):
                u = u + attn_layer(u, pos_lst) / self.n_layer
        return u


# ==============================================================================
# Decoder: CNN upsampling module
# ==============================================================================

class ReconResBlock(nn.Module):
    """
    Residual block — uses GroupNorm instead of BatchNorm.

    GroupNorm advantages:
      - no running stats -> NaN does not propagate across batches
      - more robust to small batch sizes
      - does not depend on the within-batch statistics

    Jha 2025: EDSR residual blocks give +5.23 dB PSNR over SRCNN.
    """
    def __init__(self, channels, use_norm=True, num_groups=4):
        super().__init__()
        # ensure num_groups divides channels
        while num_groups > 1 and channels % num_groups != 0:
            num_groups -= 1
        layers = [
            nn.Conv2d(channels, channels, 3, padding=1),
        ]
        if use_norm:
            layers.append(nn.GroupNorm(num_groups, channels))
        layers.append(nn.GELU())
        layers.append(nn.Conv2d(channels, channels, 3, padding=1))
        if use_norm:
            layers.append(nn.GroupNorm(num_groups, channels))
        self.body = nn.Sequential(*layers)
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(self.body(x) + x)


class ReconDecoder(nn.Module):
    """
    CNN upsampling decoder.

    Architecture:
      Encoder features (B, dim, nx, ny)
      -> ResBlock x n_res_blocks          [feature refinement in LR space]
      -> Conv2d(dim, dim x upscale^2, 3)  [channel expansion]
      -> PixelShuffle(upscale)            [nx x ny -> (nx*up) x (ny*up)]
      -> Conv2d(dim, dim//2, 3) + GELU    [refinement]
      -> Conv2d(dim//2, out_dim, 3)       [match output channels]

    Why PixelShuffle over bilinear:
      - parameter-free learned upsampling (standard in CV super-resolution)
      - stores the upsampling information in the channel dim -> no information loss
      - no checkerboard artifacts (a common issue with transposed convolutions)
      - operates in LR space -> computationally efficient (FSRCNN, Dong et al., ECCV 2016)

    Args:
        in_dim:       input feature channels (= config.dim)
        out_dim:      output channels (= config.out_dim)
        hidden_dim:   decoder internal channels (default = in_dim)
        n_res_blocks: number of residual blocks (recommended >= 8, per EDSR)
        upscale:      upsampling factor (default 2: 32 -> 64)
        use_norm:     whether to use GroupNorm
    """
    def __init__(self, in_dim, out_dim, hidden_dim=None,
                 n_res_blocks=8, upscale=2, use_norm=True):
        super().__init__()
        if hidden_dim is None:
            hidden_dim = in_dim

        self.upscale = upscale
        self.out_dim = out_dim

        # ---- Stage 1: residual blocks in LR space ----
        res_blocks = [ReconResBlock(hidden_dim, use_norm=use_norm)
                      for _ in range(n_res_blocks)]
        # first layer: in_dim -> hidden_dim
        if in_dim != hidden_dim:
            self.head = nn.Conv2d(in_dim, hidden_dim, 3, padding=1)
        else:
            self.head = nn.Identity()
        self.res_blocks = nn.Sequential(*res_blocks)

        # ---- Stage 2: PixelShuffle upsampling ----
        # Cascaded: upscale=2 -> single x2; upscale=4 -> two x2; upscale=8 -> three x2.
        # Avoids the x16/x64 channel explosion (parameter/memory cost) of PixelShuffle(4/8).
        if upscale == 2:
            self.upsample = nn.Sequential(
                nn.Conv2d(hidden_dim, hidden_dim * 4,
                          3, padding=1, bias=False),
                nn.PixelShuffle(2),         # (B, C*4, H, W) -> (B, C, 2H, 2W)
                nn.GELU(),
            )
        elif upscale == 4:
            self.upsample = nn.Sequential(
                nn.Conv2d(hidden_dim, hidden_dim * 4,
                          3, padding=1, bias=False),
                nn.PixelShuffle(2),
                nn.GELU(),
                nn.Conv2d(hidden_dim, hidden_dim * 4,
                          3, padding=1, bias=False),
                nn.PixelShuffle(2),
                nn.GELU(),
            )
        elif upscale == 8:
            self.upsample = nn.Sequential(
                nn.Conv2d(hidden_dim, hidden_dim * 4,
                          3, padding=1, bias=False),
                nn.PixelShuffle(2),
                nn.GELU(),
                nn.Conv2d(hidden_dim, hidden_dim * 4,
                          3, padding=1, bias=False),
                nn.PixelShuffle(2),
                nn.GELU(),
                nn.Conv2d(hidden_dim, hidden_dim * 4,
                          3, padding=1, bias=False),
                nn.PixelShuffle(2),
                nn.GELU(),
            )
        else:
            raise ValueError(f"upscale only supports 2 / 4 / 8, got {upscale}")

        # ---- Stage 3: output layer ----
        self.to_out = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim // 2, 3, padding=1, bias=False),
            nn.GELU(),
            nn.Conv2d(hidden_dim // 2, out_dim, 3, padding=1, bias=True),
        )

    def forward(self, x):
        """
        Args:
            x: (B, in_dim, nx, ny) — 2D feature map from the encoder
        Returns:
            (B, out_dim, nx*upscale, ny*upscale) — HR residual
        """
        x = self.head(x)
        x = self.res_blocks(x)
        x = self.upsample(x)
        x = self.to_out(x)
        return x


# ==============================================================================
# Reconstruction model: encoder + decoder
# ==============================================================================

class ReconModel(nn.Module):
    """
    IFactFormer-m reconstruction model (super-resolution).

    Design:
      encoder = original IFactFormer-m core (feature extraction at LR resolution)
      decoder = ReconDecoder (PixelShuffle upsampling CNN)
      output  = residual (high-frequency patch); the training script adds bilinear(LR) to obtain the full HR

    Added config fields:
      config.upscale:            upsampling factor (default 2)
      config.n_res_blocks:       number of decoder residual blocks (default 8, per EDSR)
      config.decoder_hidden_dim: decoder internal channels (default = config.dim)
      config.use_norm:           whether to use GroupNorm (default True)

    Forward pass:
      Input:  (B, 1, 32, 32, 1, 4) -> encoder -> decoder
      Output: (B, 64, 64, 4)    residual
      HR = bilinear(LR, x2) + output
    """

    def __init__(self, config):
        super().__init__()
        self.upscale = getattr(config, 'upscale', 2)

        # ====== Encoder: same to_in + FactorizedTransformer as the original Model ======
        self.to_in = nn.Sequential(
            nn.Conv2d(config.in_dim, config.dim // 2,
                      kernel_size=1, padding=0, groups=config.in_dim),
            nn.GELU(),
            nn.Conv2d(config.dim // 2, config.dim,
                      kernel_size=(config.in_time_window, 1),
                      padding=0, bias=False),
        )

        self.encoder = FactorizedTransformer(
            config.dim, config.dim_head, config.heads,
            config.dim, config.depth, config.n_layer, config.model
        )

        # ====== Decoder: CNN upsampling (added) ======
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
        """
        Args:
            u:       (B, T=1, nx, ny, nz=1, C=4) — normalized LR patch
            pos_lst: [pos_x, pos_y, pos_z] — positional encodings
        Returns:
            residual: (B, nx*upscale, ny*upscale, C) — residual (high-frequency patch)
        """
        b, t, nx, ny, nz, c = u.shape

        # ---- Encoder (identical to the original Model) ----
        u = rearrange(u, 'b t nx ny nz c -> b c t (nx ny nz)')
        u = self.to_in(u)                                     # (B, dim, 1, nx*ny)
        u = rearrange(u, 'b c 1 (nx ny) -> b nx ny 1 c',
                      nx=nx, ny=ny)                            # (B, nx, ny, 1, dim)
        u = self.encoder(u, pos_lst)                          # (B, nx, ny, 1, dim)

        # ---- Decoder (added) ----
        u = u.squeeze(3)              # (B, nx, ny, dim) -> drop nz
        u = u.permute(0, 3, 1, 2)    # (B, dim, nx, ny) -> 2D CNN layout
        u = self.decoder(u)           # (B, out_dim, nx*upscale, ny*upscale)
        u = u.permute(0, 2, 3, 1)    # (B, nx*upscale, ny*upscale, out_dim)
        return u


# ==============================================================================
# Quick dimension verification
# ==============================================================================

if __name__ == '__main__':
    import sys
    from types import SimpleNamespace

    print("=" * 60)
    print("ReconModel Architecture Verification")
    print("=" * 60)

    # mock config
    config = SimpleNamespace(
        in_dim=4, out_dim=4, in_time_window=1,
        dim=64, dim_head=64, heads=5,
        depth=1, n_layer=8, model='IFactFormer_m',
        upscale=2, n_res_blocks=8,
        decoder_hidden_dim=64, use_norm=True,
    )

    model = ReconModel(config)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n  Total parameters: {n_params:,}")

    # parameter count per module
    enc_params = sum(p.numel() for n, p in model.named_parameters()
                     if 'decoder' not in n)
    dec_params = sum(p.numel() for n, p in model.named_parameters()
                     if 'decoder' in n)
    print(f"  Encoder (IFactFormer): {enc_params:,}")
    print(f"  Decoder (CNN):         {dec_params:,}")
    print(f"  Decoder ratio:         {dec_params / n_params * 100:.1f}%")

    # forward pass verification
    B, T, NX, NY, NZ, C = 4, 1, 32, 32, 1, 4
    dummy_input = torch.randn(B, T, NX, NY, NZ, C)
    pos_lst = [
        torch.randn(NX, 1),   # pos_x
        torch.randn(NY, 1),   # pos_y
        torch.zeros(NZ, 1),   # pos_z (nz=1)
    ]

    with torch.no_grad():
        output = model(dummy_input, pos_lst)

    expected_shape = (B, NX * config.upscale, NY * config.upscale, C)
    assert output.shape == expected_shape, \
        f"Shape mismatch: got {output.shape}, expected {expected_shape}"

    print(f"\n  Input:  {tuple(dummy_input.shape)}")
    print(f"  Output: {tuple(output.shape)}")
    print(f"  Upsampling: {NX}x{NY} -> {NX * config.upscale}x"
          f"{NY * config.upscale} (x{config.upscale})")

    # gradient flow verification
    loss = output.mean()
    loss.backward()
    grad_norms = {}
    for name, param in model.named_parameters():
        if param.grad is not None:
            grad_norms[name] = param.grad.norm().item()
    print(f"\n  Gradient norms (top 3):")
    for name, gn in sorted(grad_norms.items(),
                            key=lambda x: x[1], reverse=True)[:3]:
        print(f"    {name}: {gn:.6f}")

    zero_grad = sum(1 for p in model.parameters()
                    if p.grad is None or p.grad.norm() == 0)
    print(f"  Zero-grad params: {zero_grad}/{len(list(model.parameters()))}")
    assert zero_grad == 0, f"Gradient flow broken for {zero_grad} params!"

    print(f"\n  OK: All verification passed!")
