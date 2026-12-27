"""
SiD2-style supervised forecast UNet.

This module keeps the shallow-wide SiD2 baseline shape but removes all
diffusion-time conditioning. It is intended for data-driven short-range
forecasting, e.g. x(t) + static/time condition channels -> x(t + 1h).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as ckpt_util

from ddsa_shared.nnet.SID import (
    CConv2d,
    ConvBottleneck,
    PeriodicDownsample,
    PeriodicPixelShuffleUpsample,
    SiD2ResnetStage,
    SkipScaling,
    TransformerBottleneck,
    _to_list,
)


class SiD2ForecastUnet(nn.Module):
    """
    Supervised SiD2 UNet without diffusion timestep embeddings.

    Forward accepts either:
        model({"x": x, "cond": cond})
        model(x, cond=cond)

    The input channels should match ``dim_in`` after concatenating ``x`` and
    ``cond``. For the default ERA5 surface setup from ``train_sid.py`` this is
    dim_in=141 and dim_out=136.
    """

    def __init__(
        self,
        dim_in,
        dim_out,
        c,
        c_mults=(1, 2, 4),
        resnet_block_groups=8,
        block_size=20,
        p=0,
        bot_type="conv",
        bot_dim=512,
        bot_nstages=5,
        bot_head_dim=64,
        bot_patch_size=2,
        use_checkpoint=False,
        enc_nblocks=2,
        dec_nblocks=None,
        mid_nblocks=2,
        bot_nblocks_per_stage=2,
        kernel_size=3,
        stage_residual=True,
        additive_skip=True,
    ):
        super().__init__()
        self.use_checkpoint = use_checkpoint
        self.additive_skip = additive_skip

        self.init_conv = CConv2d(dim_in, c, (3, 3), (1, 1), [1, 0])

        dims = [c * x for x in c_mults]
        in_out = list(zip(dims[:-1], dims[1:]))
        nlevels = len(in_out)

        enc_nblocks_list = _to_list(enc_nblocks, nlevels, "enc_nblocks")
        dec_nblocks_list = _to_list(
            dec_nblocks if dec_nblocks is not None else enc_nblocks,
            nlevels,
            "dec_nblocks",
        )

        def make_stage(d_in, d_out, nblk):
            return SiD2ResnetStage(
                d_in,
                d_out,
                time_emb_dim=None,
                groups=resnet_block_groups,
                block_size=block_size,
                p=p,
                kernel_size=kernel_size,
                nblocks=nblk,
                stage_residual=stage_residual,
            )

        self.downs = nn.ModuleList()
        for ind, (d_in, d_out) in enumerate(in_out):
            is_last = ind >= (nlevels - 1)
            nblk = enc_nblocks_list[ind]
            down_layer = (
                PeriodicDownsample(d_in, d_out, scale=2, kernel_size=3)
                if not is_last
                else CConv2d(d_in, d_out, (3, 3), (1, 1), [1, 0])
            )
            self.downs.append(nn.ModuleList([
                make_stage(d_in, d_in, nblk),
                make_stage(d_in, d_in, nblk),
                down_layer,
            ]))

        mid_dim = dims[-1]
        self.mid_block_left = make_stage(mid_dim, mid_dim, mid_nblocks)

        if bot_type == "conv":
            self.mid_bottleneck = ConvBottleneck(
                mid_dim,
                depth=bot_nstages,
                time_emb_dim=None,
                groups=resnet_block_groups,
                kernel_size=kernel_size,
                nblocks_per_stage=bot_nblocks_per_stage,
                stage_residual=stage_residual,
            )
        elif bot_type == "transformer":
            self.mid_bottleneck = TransformerBottleneck(
                dim_feat=mid_dim,
                dim_model=bot_dim,
                patch_size=bot_patch_size,
                depth=bot_nstages,
                num_heads=bot_dim // bot_head_dim,
                ffn_mult=4,
                dim_cond=None,
            )
        else:
            raise ValueError(f"bot_type must be 'conv' or 'transformer', got {bot_type!r}")

        self.mid_block_right = make_stage(mid_dim, mid_dim, mid_nblocks)

        self.ups = nn.ModuleList()
        self.skip_scales = nn.ModuleList()
        self.skip_projs = nn.ModuleList() if additive_skip else None
        for ind, (d_in, d_out) in enumerate(reversed(in_out)):
            level = nlevels - 1 - ind
            is_last = ind == (nlevels - 1)
            nblk = dec_nblocks_list[level]
            up_layer = (
                PeriodicPixelShuffleUpsample(d_out, d_in, scale=2, kernel_size=3)
                if not is_last
                else CConv2d(d_out, d_in, (3, 3), (1, 1), [1, 0])
            )
            if self.additive_skip:
                self.ups.append(nn.ModuleList([
                    make_stage(d_out, d_out, nblk),
                    make_stage(d_out, d_out, nblk),
                    up_layer,
                ]))
                self.skip_projs.append(nn.ModuleList([
                    CConv2d(d_in, d_out, (1, 1), (1, 1), 0),
                    CConv2d(d_in, d_out, (1, 1), (1, 1), 0),
                ]))
            else:
                self.ups.append(nn.ModuleList([
                    make_stage(d_out + d_in, d_out, nblk),
                    make_stage(d_out + d_in, d_out, nblk),
                    up_layer,
                ]))
            self.skip_scales.append(SkipScaling(init_scale=0.7071))

        self.final_res_block = make_stage(c * 2, c, mid_nblocks)
        self.final_conv = nn.Conv2d(c, dim_out, 1)
        nn.init.zeros_(self.final_conv.weight)
        nn.init.zeros_(self.final_conv.bias)

    def _run(self, block, x):
        if self.use_checkpoint and self.training:
            return ckpt_util.checkpoint(block, x, None, use_reentrant=False)
        return block(x, None)

    def forward(self, x, cond=None):
        if isinstance(x, dict):
            cond = x.get("cond", cond)
            x = x["x"]
        if cond is not None and cond.shape[1] > 0:
            x = torch.cat([x, cond], dim=1)

        x = self.init_conv(x)
        r = x.clone()
        h = []

        for block1, block2, downsample in self.downs:
            x = self._run(block1, x)
            h.append(x)
            x = self._run(block2, x)
            h.append(x)
            x = downsample(x)

        x = self._run(self.mid_block_left, x)
        if isinstance(self.mid_bottleneck, TransformerBottleneck):
            x = self.mid_bottleneck(x, cond=None, use_checkpoint=self.use_checkpoint)
        else:
            x = self.mid_bottleneck(x, time_emb=None, use_checkpoint=self.use_checkpoint)
        x = self._run(self.mid_block_right, x)

        if self.additive_skip:
            for (block1, block2, upsample), skip_scale, skip_projs in zip(
                self.ups, self.skip_scales, self.skip_projs
            ):
                skip = skip_projs[0](skip_scale(h.pop()))
                if skip.shape[-2:] != x.shape[-2:]:
                    skip = F.interpolate(skip, size=x.shape[-2:], mode="nearest")
                x = self._run(block1, x + skip)

                skip = skip_projs[1](skip_scale(h.pop()))
                if skip.shape[-2:] != x.shape[-2:]:
                    skip = F.interpolate(skip, size=x.shape[-2:], mode="nearest")
                x = self._run(block2, x + skip)
                x = upsample(x)
        else:
            for (block1, block2, upsample), skip_scale in zip(self.ups, self.skip_scales):
                x = self._run(block1, torch.cat((x, skip_scale(h.pop())), dim=1))
                x = self._run(block2, torch.cat((x, skip_scale(h.pop())), dim=1))
                x = upsample(x)

        x = torch.cat((x, r), dim=1)
        x = self._run(self.final_res_block, x)
        return self.final_conv(x)


SID_FORECAST_CONFIGS = {
    "shallow_wide": dict(
        c=256,
        c_mults=(1, 2, 4),
        bot_type="conv",
        bot_nstages=5,
        bot_nblocks_per_stage=2,
        enc_nblocks=2,
        dec_nblocks=2,
        mid_nblocks=2,
        kernel_size=3,
        additive_skip=True,
    ),
}


if __name__ == "__main__":
    model = SiD2ForecastUnet(dim_in=141, dim_out=136, **SID_FORECAST_CONFIGS["shallow_wide"])
    x = torch.randn(1, 136, 64, 128)
    cond = torch.randn(1, 5, 64, 128)
    y = model({"x": x, "cond": cond})
    print(f"params={sum(p.numel() for p in model.parameters()) / 1e6:.1f}M output={tuple(y.shape)}")
