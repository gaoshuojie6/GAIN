"""
SiD2Unet V2 — 精细化 block 控制 + 可配置卷积核
=================================================
在原版 SiD2Unet 基础上，将 block 数量控制拆分为四个独立旋钮：

  enc_nblocks      (int | list[int])  — Encoder 每个 Stage 内的 block 数
  dec_nblocks      (int | list[int])  — Decoder 每个 Stage 内的 block 数
  mid_nblocks      (int)              — mid_block_left / mid_block_right 的 block 数
  bot_nblocks_per_stage(int)              — ConvBottleneck 内每个 Stage 的 block 数
  kernel_size     (int | tuple)      — 所有 ResidualUViTBlock 的卷积核大小

────────────────────────────────────────────────────────────────────
索引约定（重要！enc_nblocks / dec_nblocks 都按这个约定）
────────────────────────────────────────────────────────────────────
  list[0]  = level 0  = **最高分辨率层**（最靠近输入/输出，空间尺寸最大）
  list[-1] = level N-1 = **最深、最低分辨率层**（最靠近 bottleneck）
  索引越大 → level 越深 → 分辨率越低。
  encoder 与 decoder 用**同一套 level 编号**：dec_nblocks[i] 与 enc_nblocks[i]
  作用在同一个分辨率 level 上（详见 Decoder 构造处的注释）。

参数关系速查：
  Encoder level i 的 block 总数 = enc_nblocks[i] × 2 (block1 + block2)
  Decoder level i 的 block 总数 = dec_nblocks[i] × 2 (block1 + block2)
  mid_block_left/2 各自有 mid_nblocks 个 block
  ConvBottleneck 总 block 数    = bot_nstages × bot_nblocks_per_stage

配置示例（Flop-Heavy 风格，高分辨率多算力）：
  SiD2UnetV2(...,
      #                L0   L1   L2     ← list 索引 = level 编号
      #               (高)        (低)   ← L0=最高分辨率，L2=最低分辨率
      enc_nblocks      = [4, 2, 2],   # encoder：高分辨率端(4) → 低分辨率端(2)，算力堆在高分辨率
      dec_nblocks      = [4, 2, 2],   # decoder 与 encoder 对称：同样把算力堆在高分辨率端(L0=4)
      mid_nblocks      = 2,
      bot_nblocks_per_stage= 2,
      kernel_size     = (7, 11),     # 非对称大核
  )
  注：若想要“低分辨率端更重”的非对称沙漏，再把 dec_nblocks 改成 [2, 2, 4] 即可
     （此时 L2=最低分辨率层拿到 4 个 block）。

残差结构（注意换 block 时的冲突）
────────────────────────────────────────────────────────────────────
  默认 stage_residual=True：block 内部无残差，残差由 SiD2ResnetStage 统一在
  Stage 级别添加（h + proj(x)）。这是 SiD2 原版风格。
  若换入**自带残差**的 block（ConvNeXt / Mamba 等），请设 stage_residual=False，
  避免 block 内残差 + Stage 外残差形成双重残差。
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as ckpt_util
import collections.abc
from itertools import repeat


# =============================================================================
# Utilities
# =============================================================================
def _ntuple(n):
    def parse(x):
        if isinstance(x, collections.abc.Iterable) and not isinstance(x, str):
            return tuple(x)
        return tuple(repeat(x, n))
    return parse

to_2tuple = _ntuple(2)


def _to_list(v, n, name):
    """将 int 或 list 统一转为长度为 n 的 list，并做长度校验。"""
    if isinstance(v, int):
        return [v] * n
    v = list(v)
    assert len(v) == n, (
        f"{name} 长度应为 {n}（与 UNet level 数一致），实际为 {len(v)}"
    )
    return v


# =============================================================================
# DropBlock
# =============================================================================
class DropBlock(nn.Module):
    def __init__(self, block_size=4, p=0.1):
        super().__init__()
        self.block_size = block_size
        self.p = 1 - p

    def calculate_gamma(self, x):
        invalid = (1 - self.p) / (self.block_size ** 2)
        valid = (x.shape[-1] ** 2) / ((x.shape[-1] - self.block_size + 1) ** 2)
        return invalid * valid

    def forward(self, x):
        if self.training:
            gamma = self.calculate_gamma(x)
            mask = torch.bernoulli(torch.ones_like(x) * gamma)
            mask_block = 1 - F.max_pool2d(
                mask,
                kernel_size=(self.block_size, self.block_size),
                stride=(1, 1),
                padding=(self.block_size // 2, self.block_size // 2),
            )
            if mask_block.shape[-1] != x.shape[-1]:
                mask_block = mask_block[:, :, :x.shape[2], :x.shape[3]]
            x = mask_block * x * (mask_block.numel() / mask_block.sum().clamp_min(1.0))
        return x


# =============================================================================
# SkipScaling
# =============================================================================
class SkipScaling(nn.Module):
    def __init__(self, init_scale=0.7071):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(init_scale, dtype=torch.float32))

    def forward(self, skip_feat):
        return skip_feat * self.scale.clamp(0.0, 1.0)


# =============================================================================
# CConv2d — circular padding（经度方向）
# =============================================================================
class CConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, strides=(1, 1),
                 padding=0, dilation=1, groups=1, bias=True):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size,
            stride=strides[0] if isinstance(strides, (list, tuple)) else strides,
            padding=padding, dilation=dilation, groups=groups, bias=bias)
        self.strides = strides if isinstance(strides, (list, tuple)) else (strides, strides)
        self.kernel_size = kernel_size if isinstance(kernel_size, (list, tuple)) \
                           else (kernel_size, kernel_size)

    def forward(self, x):
        in_width = x.shape[-1]
        if in_width % self.strides[1] == 0:
            pad_w = max(self.kernel_size[1] - self.strides[1], 0)
        else:
            pad_w = max(self.kernel_size[1] - (in_width % self.strides[1]), 0)
        pad_left  = pad_w // 2
        pad_right = pad_w - pad_left
        if pad_left > 0 or pad_right > 0:
            lp = x[..., -pad_left:] if pad_left > 0 else torch.empty_like(x[..., :0])
            rp = x[..., :pad_right] if pad_right > 0 else torch.empty_like(x[..., :0])
            x  = torch.cat([lp, x, rp], dim=-1)
        return self.conv(x)


# =============================================================================
# Periodic Down / Up sampling —— 保持经度周期性的降/升采样
# =============================================================================
class PeriodicDownsample(nn.Module):
    """周期性 ÷scale 降采样。

    直接用带 stride 的 CConv2d：
      · 经度（W）方向 circular padding（CConv2d 自动处理）；
      · 纬度（H）方向 zero padding（lat_pad = (kH-1)//2）。
    输出空间尺寸与原先的 nn.Conv2d(kernel=3, stride=2, padding=1) **完全一致**
    （偶数边长时严格减半），因此可无缝替换、不影响 skip 对齐。
    """
    def __init__(self, ch_in, ch_out, scale=2, kernel_size=3):
        super().__init__()
        ks = to_2tuple(kernel_size)
        lat_pad = (ks[0] - 1) // 2
        # strides=(scale, scale)：H、W 同步下采样；W 的 pad 由 CConv2d 按 stride 动态算
        self.conv = CConv2d(ch_in, ch_out, ks, (scale, scale), [lat_pad, 0])

    def forward(self, x):
        return self.conv(x)


class PeriodicPixelShuffleUpsample(nn.Module):
    """周期性 ×scale 上采样。

    用 CConv2d(经度 circular) 把通道扩成 ch_out*scale²，再 PixelShuffle 重排空间。
    相比 nn.ConvTranspose2d：
      · 经度方向严格周期，没有 zero-pad 接缝；
      · PixelShuffle 仅是无重叠的 reshape，结构上避免 ConvTranspose 因 stride 重叠
        产生的棋盘格(checkerboard)伪影。
    输出严格 ×scale，与原 ConvTranspose2d(kernel=4, stride=2, padding=1) 尺寸一致。
    （若想进一步消除初始化阶段的不均匀，可对 self.expand.conv 做 ICNR 初始化，按需自取。）
    """
    def __init__(self, ch_in, ch_out, scale=2, kernel_size=3):
        super().__init__()
        ks = to_2tuple(kernel_size)
        lat_pad = (ks[0] - 1) // 2
        self.expand  = CConv2d(ch_in, ch_out * scale * scale, ks, (1, 1), [lat_pad, 0])
        self.shuffle = nn.PixelShuffle(scale)

    def forward(self, x):
        return self.shuffle(self.expand(x))


# =============================================================================
# Time Embedding
# =============================================================================
class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, d_t0):
        super().__init__()
        self.d_t0 = d_t0

    def forward(self, time):
        device   = time.device
        half_dim = self.d_t0 // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = time[:, None] * emb[None, :] * 1000.
        return torch.cat((emb.sin(), emb.cos()), dim=-1)


class TimeEmbed(nn.Module):
    def __init__(self, d_t0, d_t):
        super().__init__()
        self.sin_emb = SinusoidalPositionEmbeddings(d_t0)
        self.lin1 = nn.Linear(d_t0, d_t)
        self.act  = nn.SiLU()
        self.lin2 = nn.Linear(d_t, d_t)

    def forward(self, t):
        x = self.sin_emb(t)
        return self.lin2(self.act(self.lin1(x)))


# =============================================================================
# ResidualUViTBlock — 无内部残差，支持非对称 kernel
# =============================================================================
class ResidualUViTBlock(nn.Module):
    """
    SiD2 核心 block，无内部残差。
    kernel_size 支持 int 或 (kH, kW)。
      纬度（H）: zero padding
      经度（W）: circular padding（由 CConv2d 自动处理）
    """
    def __init__(self, dim_in, dim_out=None, kernel_size=3,
                 emb_dim=None, dropout=0.0, groups=8):
        super().__init__()
        dim_out = dim_out or dim_in
        ks      = to_2tuple(kernel_size)
        lat_pad = (ks[0] - 1) // 2      # 纬度 zero padding

        self.norm1   = nn.GroupNorm(min(groups, dim_in),  dim_in)
        self.act1    = nn.SiLU()
        self.conv1   = CConv2d(dim_in,  dim_out, ks, (1, 1), [lat_pad, 0])

        self.norm2   = nn.GroupNorm(min(groups, dim_out), dim_out)
        self.act2    = nn.SiLU()
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.conv2   = CConv2d(dim_out, dim_out, ks, (1, 1), [lat_pad, 0])

        self.emb_proj = None
        if emb_dim is not None:
            self.emb_proj = nn.Linear(emb_dim, dim_out * 2)

    def forward(self, x, emb=None):
        h = self.conv1(self.act1(self.norm1(x)))
        if emb is not None and self.emb_proj is not None:
            eo = self.emb_proj(emb)
            while eo.dim() < h.dim():
                eo = eo.unsqueeze(-1)
            scale, shift = eo.chunk(2, dim=1)
            h = h * (1 + scale) + shift
        h = self.conv2(self.dropout(self.act2(self.norm2(h))))
        return h    # 无内部残差


# =============================================================================
# SiD2ResnetStage — nblocks 可配置，Stage 级残差可选
# =============================================================================
class SiD2ResnetStage(nn.Module):
    """
    可配置 block 数量的 SiD2 Stage。
    结构：
      block_0 ... block_{n-2}: dim_in → dim_in  (无内部残差)
      block_{n-1}            : dim_in → dim_out  (最后一个负责通道变换)

    残差：
      stage_residual=True  (默认, SiD2 风格): 返回 h + proj(x)，残差由本 Stage 统一负责。
      stage_residual=False (换自带残差的 block, 如 ConvNeXt/Mamba): 直接返回 h，
                            避免与 block 内部残差冲突形成双重残差。

    注：当 stage_residual=False 时，proj 不会被构造（避免 dead 参数污染 state_dict）。
    """
    def __init__(self, dim_in, dim_out, *, time_emb_dim=None,
                 groups=8, block_size=20, p=0.0, kernel_size=3, nblocks=2,
                 stage_residual=True):
        super().__init__()
        assert nblocks >= 1
        self.stage_residual = stage_residual

        self.blocks = nn.ModuleList()
        for i in range(nblocks):
            d_out_i = dim_out if i == nblocks - 1 else dim_in
            self.blocks.append(ResidualUViTBlock(
                dim_in, d_out_i,
                kernel_size=kernel_size,
                emb_dim=time_emb_dim,
                groups=groups,
            ))

        # proj 仅在需要 Stage 级残差且通道发生变化时才构造
        if stage_residual and dim_in != dim_out:
            self.proj = CConv2d(dim_in, dim_out, (1, 1), (1, 1), 0)
        else:
            self.proj = nn.Identity()

        self.dropout = DropBlock(block_size=block_size, p=p) if p > 0 \
                       else nn.Identity()

    def forward(self, x, time_emb=None):
        h = x
        for block in self.blocks:
            h = block(h, emb=time_emb)
        h = self.dropout(h)
        if self.stage_residual:
            return h + self.proj(x)   # SiD2 风格：Stage 级外部残差
        else:
            return h                  # 换成自带残差的 block 时用这个，避免双重残差


# =============================================================================
# ConvBottleneck — bot_nblocks_per_stage 可配置
# =============================================================================
class ConvBottleneck(nn.Module):
    """
    纯 Conv Bottleneck。
    参数：
      depth            — Stage 数量（即原版 bot_nstages）
      nblocks_per_stage — 每个 Stage 内的 block 数
      stage_residual    — 透传给内部 SiD2ResnetStage（换自带残差 block 时设 False）
    """
    def __init__(self, dim, depth=4, time_emb_dim=None,
                 groups=8, kernel_size=3, nblocks_per_stage=2,
                 stage_residual=True):
        super().__init__()
        self.blocks = nn.ModuleList([
            SiD2ResnetStage(
                dim, dim,
                time_emb_dim=time_emb_dim,
                groups=groups,
                kernel_size=kernel_size,
                nblocks=nblocks_per_stage,
                stage_residual=stage_residual,
            )
            for _ in range(depth)
        ])

    def forward(self, x, time_emb=None, use_checkpoint=False):
        for block in self.blocks:
            if use_checkpoint and self.training:
                x = ckpt_util.checkpoint(block, x, time_emb, use_reentrant=False)
            else:
                x = block(x, time_emb)
        return x


# =============================================================================
# AdaLN-Zero + TransformerBlock + TransformerBottleneck
# =============================================================================
class AdaLayerNormZero(nn.Module):
    def __init__(self, dim, dim_cond):
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.proj = nn.Linear(dim_cond, dim * 3)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x, cond):
        scale, shift, gate = self.proj(cond).chunk(3, dim=-1)
        return self.norm(x) * (1 + scale[:, None, :]) + shift[:, None, :], \
               gate[:, None, :]


class TransformerBlock(nn.Module):
    def __init__(self, dim, dim_cond=None, num_heads=8, ffn_mult=4, dropout=0.0):
        super().__init__()
        self.has_cond = dim_cond is not None
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout,
                                          batch_first=True)
        self.ffn  = nn.Sequential(
            nn.Linear(dim, int(dim * ffn_mult)), nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(dim * ffn_mult), dim), nn.Dropout(dropout),
        )
        if self.has_cond:
            self.adaLN1 = AdaLayerNormZero(dim, dim_cond)
            self.adaLN2 = AdaLayerNormZero(dim, dim_cond)
        else:
            self.norm1 = nn.LayerNorm(dim)
            self.norm2 = nn.LayerNorm(dim)

    def forward(self, x, cond=None):
        if self.has_cond and cond is not None:
            h, gate = self.adaLN1(x, cond)
        else:
            h, gate = self.norm1(x), None
        h, _ = self.attn(h, h, h, need_weights=False)
        if gate is not None: h = h * gate
        x = x + h
        if self.has_cond and cond is not None:
            h, gate = self.adaLN2(x, cond)
        else:
            h, gate = self.norm2(x), None
        h = self.ffn(h)
        if gate is not None: h = h * gate
        return x + h


class TransformerBottleneck(nn.Module):
    def __init__(self, dim_feat, dim_model, patch_size=2, depth=6,
                 num_heads=8, ffn_mult=4, dropout=0.0, dim_cond=None):
        super().__init__()
        self.patch_size    = patch_size
        self.dim_model     = dim_model
        self.patch_embed   = nn.Conv2d(dim_feat, dim_model,
                                       kernel_size=patch_size, stride=patch_size)
        self.patch_unembed = nn.Linear(dim_model, dim_feat * patch_size * patch_size)
        self.layers = nn.ModuleList([
            TransformerBlock(dim_model, dim_cond=dim_cond,
                             num_heads=num_heads, ffn_mult=ffn_mult, dropout=dropout)
            for _ in range(depth)
        ])
        self.final_norm  = nn.LayerNorm(dim_model)
        self._pos_cache  = {}
        self.patch_smooth = (
            nn.Conv2d(dim_feat, dim_feat, kernel_size=3, padding=1, groups=dim_feat)
            if patch_size > 1 else nn.Identity()
        )

    def _sincos_pos(self, h, w, dim, device, dtype):
        key = (h, w, dim, str(device), str(dtype))
        if key in self._pos_cache: return self._pos_cache[key]
        half, quarter = dim // 2, dim // 4
        freqs   = 1.0 / (10000 ** (torch.arange(quarter, device=device).float() / quarter))
        angle_h = torch.arange(h, device=device).float()[:, None] * freqs[None]
        angle_w = torch.arange(w, device=device).float()[:, None] * freqs[None]
        emb_h   = torch.cat([angle_h.sin(), angle_h.cos()], dim=-1)
        emb_w   = torch.cat([angle_w.sin(), angle_w.cos()], dim=-1)
        emb = torch.cat([emb_h[:, None, :].expand(h, w, half),
                         emb_w[None, :, :].expand(h, w, half)],
                        dim=-1).reshape(h * w, dim).to(dtype)
        if len(self._pos_cache) < 16:
            self._pos_cache[key] = emb
        return emb

    def forward(self, x, cond=None, use_checkpoint=False):
        B, C, H, W = x.shape
        p        = self.patch_size
        shortcut = x
        pad_h = (p - H % p) % p
        pad_w = (p - W % p) % p
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode='reflect')
        Hp, Wp = x.shape[2], x.shape[3]
        x = self.patch_embed(x).flatten(2).transpose(1, 2)
        x = x + self._sincos_pos(Hp // p, Wp // p, self.dim_model,
                                  x.device, x.dtype)[None]
        for layer in self.layers:
            if use_checkpoint and self.training:
                x = ckpt_util.checkpoint(layer, x, cond, use_reentrant=False)
            else:
                x = layer(x, cond)
        x = self.final_norm(x)
        x = self.patch_unembed(x)
        x = x.reshape(B, Hp // p, Wp // p, C, p, p)
        x = x.permute(0, 3, 1, 4, 2, 5).contiguous().reshape(B, C, Hp, Wp)
        if pad_h or pad_w: x = x[:, :, :H, :W]
        x = self.patch_smooth(x)
        if shortcut.shape == x.shape: x = x + shortcut
        return x


# =============================================================================
# SiD2UnetV2 — 主模型
# =============================================================================
class SiD2UnetV2(nn.Module):
    """
    SiD2Unet V2：精细化 block 控制 + 可配置卷积核 + 周期性升降采样。

    Block 数量参数（四个独立旋钮）
    ─────────────────────────────
    索引约定: 对 enc_nblocks / dec_nblocks，list[0] = level 0 = 最高分辨率层，
              索引越大 = level 越深 = 分辨率越低。encoder/decoder 共用同一套 level 编号。

    enc_nblocks (int | list[int]):
        Encoder 每个 SiD2ResnetStage 内的 block 数。
        · int  → 所有 level 统一
        · list → 按 level 分别指定，长度 = len(c_mults)-1
        每个 encoder level 有 block1 + block2 共 2 个 Stage，
        各自拥有 enc_nblocks[i] 个 ResidualUViTBlock。

    dec_nblocks (int | list[int]):
        Decoder 每个 SiD2ResnetStage 内的 block 数，规则同上。
        · None → 自动与 enc_nblocks 对称（dec_nblocks[i] == enc_nblocks[i]，逐 level 相等）

    mid_nblocks (int):
        mid_block_left 和 mid_block_right 各自内部的 block 数。

    bot_nblocks_per_stage (int):
        ConvBottleneck 内每个 SiD2ResnetStage 的 block 数（仅 bot_type='conv' 生效）。

    卷积核参数
    ──────────
    kernel_size (int | tuple):
        所有 ResidualUViTBlock 的卷积核，支持 (kH, kW) 非对称大核。
        · 纬度（H）方向: zero padding
        · 经度（W）方向: circular padding

    残差开关
    ────────
    stage_residual (bool, 默认 True):
        透传给所有 SiD2ResnetStage / ConvBottleneck。
        · True : SiD2 原版风格，残差在 Stage 级（block 内部无残差）。
        · False: 换入自带残差的 block（ConvNeXt/Mamba 等）时使用，避免双重残差。

    周期性升降采样
    ──────────────
    所有改变分辨率的层都保持经度周期性：
        降采样: PeriodicDownsample      (circular pad + stride-2 conv)
        升采样: PeriodicPixelShuffleUpsample (circular pad conv + PixelShuffle)
        最深/最浅 level 的过渡层本就是 stride-1 的 CConv2d，已是周期性。
    """

    def __init__(
        self,
        dim_in, dim_out, c,
        c_mults              = (1, 2, 2, 4),
        resnet_block_groups  = 8,
        block_size           = 20,
        p                    = 0,
        bot_type             = 'transformer',
        bot_dim              = 512,
        bot_nstages            = 6,
        bot_head_dim         = 64,
        bot_patch_size       = 2,
        use_checkpoint       = False,
        # ── 四个 block 数量旋钮 ──
        enc_nblocks           = 2,
        dec_nblocks           = None,
        mid_nblocks           = 2,
        bot_nblocks_per_stage     = 2,
        # ── 卷积核 ──
        kernel_size          = 3,
        # ── 残差开关 ──
        stage_residual       = True,
        # ── Additive Skip (Residual U-ViT 风格) ──
        additive_skip        = True,
    ):
        super().__init__()
        self.use_checkpoint = use_checkpoint
        self.additive_skip = additive_skip

        self.init_conv = CConv2d(dim_in, c, (3, 3), (1, 1), [1, 0])

        dims     = [c * x for x in c_mults]
        in_out   = list(zip(dims[:-1], dims[1:]))
        nlevels = len(in_out)

        # 统一转 list，方便逐 level 读取（索引 0 = 最高分辨率层）
        enc_nblocks_list = _to_list(enc_nblocks, nlevels, "enc_nblocks")
        dec_nblocks_list = _to_list(
            dec_nblocks if dec_nblocks is not None else enc_nblocks,
            nlevels, "dec_nblocks"
        )

        time_dim      = c * 4
        self.time_mlp = TimeEmbed(d_t0=c, d_t=time_dim)

        # ── 统一的 Stage 构造函数（只绑定不变的超参）──
        def make_stage(d_in, d_out, nblk):
            return SiD2ResnetStage(
                d_in, d_out,
                time_emb_dim   = time_dim,
                groups         = resnet_block_groups,
                block_size     = block_size,
                p              = p,
                kernel_size    = kernel_size,
                nblocks       = nblk,
                stage_residual = stage_residual,
            )

        # ── Encoder ──
        # in_out 的索引 ind 即 level 编号：ind=0 是最高分辨率层，ind 越大越深(分辨率越低)。
        self.downs = nn.ModuleList()
        for ind, (d_in, d_out) in enumerate(in_out):
            is_last    = ind >= (nlevels - 1)     # 最深 level：过渡用 stride-1 CConv，不改分辨率
            nblk      = enc_nblocks_list[ind]     # 该 level 的 block 数（ind=0 → 最高分辨率）
            down_layer = (
                PeriodicDownsample(d_in, d_out, scale=2, kernel_size=3)  # 周期性 ÷2 降采样
                if not is_last else
                CConv2d(d_in, d_out, (3, 3), (1, 1), [1, 0])             # 最深 level 不降采样
            )
            self.downs.append(nn.ModuleList([
                make_stage(d_in, d_in, nblk),   # block1
                make_stage(d_in, d_in, nblk),   # block2
                down_layer,
            ]))

        # ── Bottleneck ──
        mid_dim = dims[-1]
        self.mid_block_left = make_stage(mid_dim, mid_dim, mid_nblocks)

        if bot_type == 'conv':
            self.mid_bottleneck = ConvBottleneck(
                mid_dim,
                depth              = bot_nstages,
                time_emb_dim       = time_dim,
                groups             = resnet_block_groups,
                kernel_size        = kernel_size,
                nblocks_per_stage = bot_nblocks_per_stage,
                stage_residual     = stage_residual,
            )
        elif bot_type == 'transformer':
            self.mid_bottleneck = TransformerBottleneck(
                dim_feat     = mid_dim,
                dim_model    = bot_dim,
                patch_size   = bot_patch_size,
                depth        = bot_nstages,
                num_heads    = bot_dim // bot_head_dim,
                ffn_mult     = 4,
                dim_cond     = time_dim,
            )
        else:
            raise ValueError(f"bot_type 必须是 'conv' 或 'transformer'，得到 {bot_type!r}")

        self.mid_block_right = make_stage(mid_dim, mid_dim, mid_nblocks)

        # ── Decoder ──
        # 遍历 reversed(in_out)：ind=0 对应**最深(最低分辨率)** level，ind 越大越浅(分辨率越高)。
        # 因此 level 编号 = nlevels-1-ind，dec_nblocks_list[level] 与 encoder 同 level 对齐：
        #   ind=0          → level=nlevels-1 (最低分辨率) → dec_nblocks_list[-1]
        #   ind=nlevels-1  → level=0         (最高分辨率) → dec_nblocks_list[0]
        self.ups         = nn.ModuleList()
        self.skip_scales = nn.ModuleList()
        self.skip_projs  = nn.ModuleList() if additive_skip else None
        for ind, (d_in, d_out) in enumerate(reversed(in_out)):
            level   = nlevels - 1 - ind            # 当前 decoder 段对应的 level 编号
            is_last = ind == (nlevels - 1)         # 最浅(最高分辨率) level：过渡用 stride-1 CConv
            nblk   = dec_nblocks_list[level]       # 该 level 的 block 数（level=0 → 最高分辨率）
            up_layer = (
                PeriodicPixelShuffleUpsample(d_out, d_in, scale=2, kernel_size=3)  # 周期性 ×2 升采样
                if not is_last else
                CConv2d(d_out, d_in, (3, 3), (1, 1), [1, 0])                       # 最浅 level 不升采样
            )
            if self.additive_skip:
                # Additive skip: x 初始通道 = d_out, skip 通道 = d_in, 需投影到 d_out
                self.ups.append(nn.ModuleList([
                    make_stage(d_out, d_out, nblk),   # block1: d_out → d_out
                    make_stage(d_out, d_out, nblk),   # block2: d_out → d_out
                    up_layer,
                ]))
                self.skip_projs.append(nn.ModuleList([
                    CConv2d(d_in, d_out, (1, 1), (1, 1), 0),   # skip1 投影
                    CConv2d(d_in, d_out, (1, 1), (1, 1), 0),   # skip2 投影
                ]))
            else:
                self.ups.append(nn.ModuleList([
                    make_stage(d_out + d_in, d_out, nblk),   # block1（cat skip 后维度）
                    make_stage(d_out + d_in, d_out, nblk),   # block2
                    up_layer,
                ]))
            self.skip_scales.append(SkipScaling(init_scale=0.7071))

        self.final_res_block = make_stage(c * 2, c, mid_nblocks)
        self.final_conv      = nn.Conv2d(c, dim_out, 1)
        nn.init.zeros_(self.final_conv.weight)
        nn.init.zeros_(self.final_conv.bias)

    def _run(self, block, x, t):
        if self.use_checkpoint and self.training:
            return ckpt_util.checkpoint(block, x, t, use_reentrant=False)
        return block(x, t)

    def forward(self, x, time, cond=None):
        if isinstance(x, dict):
            cond = x.get('cond', cond)
            x    = x['x']
        if cond is not None and cond.shape[1] > 0:
            x = torch.cat([x, cond], dim=1)

        x = self.init_conv(x)
        r = x.clone()
        t = self.time_mlp(time.flatten())
        h = []

        # Encoder
        for block1, block2, downsample in self.downs:
            x = self._run(block1, x, t); h.append(x)
            x = self._run(block2, x, t); h.append(x)
            x = downsample(x)

        # Bottleneck
        x = self._run(self.mid_block_left, x, t)
        if isinstance(self.mid_bottleneck, TransformerBottleneck):
            x = self.mid_bottleneck(x, cond=t,
                                    use_checkpoint=self.use_checkpoint)
        else:
            x = self.mid_bottleneck(x, time_emb=t,
                                    use_checkpoint=self.use_checkpoint)
        x = self._run(self.mid_block_right, x, t)

        # Decoder
        if self.additive_skip:
            for (block1, block2, upsample), skip_scale, skip_projs in zip(
                self.ups, self.skip_scales, self.skip_projs
            ):
                skip = skip_projs[0](skip_scale(h.pop()))
                if skip.shape[-2:] != x.shape[-2:]:
                    skip = F.interpolate(skip, size=x.shape[-2:], mode='nearest')
                x = x + skip
                x = self._run(block1, x, t)
                skip = skip_projs[1](skip_scale(h.pop()))
                if skip.shape[-2:] != x.shape[-2:]:
                    skip = F.interpolate(skip, size=x.shape[-2:], mode='nearest')
                x = x + skip
                x = self._run(block2, x, t)
                x = upsample(x)
        else:
            for (block1, block2, upsample), skip_scale in zip(self.ups, self.skip_scales):
                x = torch.cat((x, skip_scale(h.pop())), dim=1)
                x = self._run(block1, x, t)
                x = torch.cat((x, skip_scale(h.pop())), dim=1)
                x = self._run(block2, x, t)
                x = upsample(x)

        x = torch.cat((x, r), dim=1)
        x = self._run(self.final_res_block, x, t)
        return self.final_conv(x)


# =============================================================================
# 快速验证
# =============================================================================
if __name__ == "__main__":
    B, H, W = 1, 64, 128
    device  = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 60)
    print("配置 A — 原版等价")
    m = SiD2UnetV2(
        dim_in=70, dim_out=65, c=64, c_mults=(1,2,2,4),
        bot_type='conv', bot_nstages=4,
        enc_nblocks=2, dec_nblocks=None, mid_nblocks=2, bot_nblocks_per_stage=2,
        kernel_size=3,
    ).to(device)
    x   = torch.randn(B, 70, H, W, device=device)
    t   = torch.rand(B, device=device)
    out = m({'x': x[:,:65], 'cond': x[:,65:]}, t)
    print(f"  参数量: {sum(p.numel() for p in m.parameters())/1e6:.1f}M  输出: {tuple(out.shape)}")

    print("=" * 60)
    print("配置 B — Flop-Heavy 风格（高分辨率端多算力，enc/dec 对称）")
    m = SiD2UnetV2(
        dim_in=70, dim_out=65, c=64, c_mults=(1,2,2,4),
        bot_type='conv', bot_nstages=4,
        #            L0  L1  L2   (L0=最高分辨率, L2=最低分辨率)
        enc_nblocks=[4, 2, 2],    # 高分辨率端(4) → 低分辨率端(2)
        dec_nblocks=[4, 2, 2],    # 与 encoder 同 level 对齐，同样高分辨率端重
        mid_nblocks=1,
        bot_nblocks_per_stage=4,
        kernel_size=(7, 11),
    ).to(device)
    out = m({'x': x[:,:65], 'cond': x[:,65:]}, t)
    print(f"  参数量: {sum(p.numel() for p in m.parameters())/1e6:.1f}M  输出: {tuple(out.shape)}")

    print("=" * 60)
    print("配置 C — 非对称，bottleneck 很厚")
    m = SiD2UnetV2(
        dim_in=70, dim_out=65, c=64, c_mults=(1,2,2,4),
        bot_type='conv', bot_nstages=8,
        enc_nblocks=1, dec_nblocks=1,
        mid_nblocks=2, bot_nblocks_per_stage=4,
        kernel_size=3,
    ).to(device)
    out = m({'x': x[:,:65], 'cond': x[:,65:]}, t)
    print(f"  参数量: {sum(p.numel() for p in m.parameters())/1e6:.1f}M  输出: {tuple(out.shape)}")

    print("=" * 60)
    print("配置 D — stage_residual=False（为换入 ConvNeXt/Mamba 自带残差 block 预留）")
    m = SiD2UnetV2(
        dim_in=70, dim_out=65, c=64, c_mults=(1,2,2,4),
        bot_type='conv', bot_nstages=4,
        enc_nblocks=2, dec_nblocks=2, mid_nblocks=2, bot_nblocks_per_stage=2,
        kernel_size=3,
        stage_residual=False,
    ).to(device)
    out = m({'x': x[:,:65], 'cond': x[:,65:]}, t)
    print(f"  参数量: {sum(p.numel() for p in m.parameters())/1e6:.1f}M  输出: {tuple(out.shape)}")


# =============================================================================
# 预设架构配置 (Pre-defined Architectures)
# =============================================================================
# 以下 8 个配置均为 additive_skip=True (Residual U-ViT 风格加法 skip)，
# dim_in=141 / dim_out=136 场景下参数量约 360M~485M。
# 在 fp16 + gradient checkpointing 下，bs=1 预计占用 11~12GB 显存，
# 可在显存至少为 24GB 的兼容 GPU 上以 bs=2 训练。
#
# 使用方式:
#   from ddsa_shared.nnet.SID import SiD2UnetV2, SID_CONFIGS, PAPER_MODEL_PROFILE
#   model = SiD2UnetV2(dim_in=141, dim_out=136, **SID_CONFIGS[PAPER_MODEL_PROFILE])
# =============================================================================

PAPER_MODEL_PROFILE = "shallow_wide"

PAPER_MODEL_PROFILE = "shallow_wide"

SID_CONFIGS = {
    # 1. Baseline-Conv —— 标准 4-level Conv bottleneck，均衡配置
    # 参数量: ~484M
    "baseline_conv": dict(
        c=256, c_mults=(1, 2, 2, 4),
        bot_type='conv', bot_nstages=4, bot_nblocks_per_stage=2,
        enc_nblocks=2, dec_nblocks=2, mid_nblocks=2,
        kernel_size=3, additive_skip=False,
    ),

    # 2. Shallow-Wide —— 3-level，更少下采样，高分辨率层算力更集中
    # 参数量: ~468M
    "shallow_wide": dict(
        c=256, c_mults=(1, 2, 4),
        bot_type='conv', bot_nstages=5, bot_nblocks_per_stage=2,
        enc_nblocks=2, dec_nblocks=2, mid_nblocks=2,
        kernel_size=3, additive_skip=True,
    ),

    # 3. Deep-Conv —— 更深的 Conv bottleneck (5 stages)，感受野更大
    # 参数量: ~526M
    "deep_narrow": dict(
        c=256, c_mults=(1, 2, 2, 4),
        bot_type='conv', bot_nstages=5, bot_nblocks_per_stage=2,
        enc_nblocks=2, dec_nblocks=2, mid_nblocks=2,
        kernel_size=3, additive_skip=True,
    ),

    # 4. Decoder-Heavy —— Decoder 高分辨率层堆更多 block
    # 参数量: ~456M
    "decoder_heavy": dict(
        c=240, c_mults=(1, 2, 2, 4),
        bot_type='conv', bot_nstages=4, bot_nblocks_per_stage=2,
        enc_nblocks=[2, 2, 2], dec_nblocks=[4, 3, 2], mid_nblocks=2,
        kernel_size=3, additive_skip=True,
    ),

    # 5. Transformer-Wide —— 宽 Transformer bottleneck
    # 参数量: ~438M
    "transformer_wide": dict(
        c=256, c_mults=(1, 2, 2, 4),
        bot_type='transformer', bot_dim=1024, bot_nstages=6,
        enc_nblocks=2, dec_nblocks=2, mid_nblocks=2,
        kernel_size=3, additive_skip=True,
    ),

    # 6. Transformer-Deep —— 更深的 Transformer bottleneck
    # 参数量: ~441M
    "transformer_deep": dict(
        c=256, c_mults=(1, 2, 2, 4),
        bot_type='transformer', bot_dim=768, bot_nstages=10,
        enc_nblocks=2, dec_nblocks=2, mid_nblocks=2,
        kernel_size=3, additive_skip=True,
    ),

    # 7. Bottleneck-Heavy —— 很厚的 Conv bottleneck，全局信息处理强
    # 参数量: ~435M
    "bottleneck_heavy": dict(
        c=224, c_mults=(1, 2, 2, 4),
        bot_type='conv', bot_nstages=6, bot_nblocks_per_stage=2,
        enc_nblocks=2, dec_nblocks=2, mid_nblocks=2,
        kernel_size=3, additive_skip=True,
    ),

    # 8. Big-Kernel —— 非对称大卷积核 (7,11)，高分辨率细节与经度大尺度兼顾
    # 参数量: ~435M
    "big_kernel": dict(
        c=96, c_mults=(1, 2, 2, 4),
        bot_type='conv', bot_nstages=3, bot_nblocks_per_stage=2,
        enc_nblocks=2, dec_nblocks=2, mid_nblocks=2,
        kernel_size=(7, 11), additive_skip=True,
    ),
}
