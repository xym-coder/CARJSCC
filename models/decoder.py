import os
import time
import math
import copy
from functools import partial
from typing import Optional, Callable, Any
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import init
import torch.utils.checkpoint as checkpoint
from einops import rearrange, repeat
from timm.models.layers import DropPath, trunc_normal_
from fvcore.nn import FlopCountAnalysis, flop_count_str, flop_count, parameter_count
from models.vmamba import *


class Swish(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)


class SNR_embedding(nn.Module):
    def __init__(self, T, d_model, dim):
        assert d_model % 2 == 0
        super().__init__()
        emb = torch.arange(0, d_model, step=2) / d_model * math.log(10000)
        emb = torch.exp(-emb)
        pos = torch.arange(T).float()
        emb = pos[:, None] * emb[None, :]
        assert list(emb.shape) == [T, d_model // 2]
        emb = torch.stack([torch.sin(emb), torch.cos(emb)], dim=-1)
        assert list(emb.shape) == [T, d_model // 2, 2]
        emb = emb.view(T, d_model)

        self.SNRembedding = nn.Sequential(
            nn.Embedding.from_pretrained(emb),
            nn.Linear(d_model, dim),
            Swish(),
            nn.Linear(dim, dim),
        )
        self.initialize()

    def initialize(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                init.xavier_uniform_(module.weight)
                init.zeros_(module.bias)

    def forward(self, SNR):
        emb1 = self.SNRembedding(SNR)
        return emb1


class AdaptiveModulator(nn.Module):
    def __init__(self, M):
        super(AdaptiveModulator, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(1, M),
            nn.ReLU(),
            nn.Linear(M, M),
            nn.ReLU(),
            nn.Linear(M, M),
            nn.Sigmoid()
        )

    def forward(self, snr):
        return self.fc(snr)


class Mamba_decoder(nn.Module):
    def __init__(
        self,
        patch_size=2,
        in_chans=332,
        out_chans=36,
        depths=[2, 2, 9, 2],
        dims=[768, 384, 192, 96],
        ssm_d_state=16,
        ssm_ratio=2.0,
        ssm_rank_ratio=2.0,
        ssm_dt_rank="auto",
        ssm_act_layer="silu",
        ssm_conv=3,
        ssm_conv_bias=True,
        ssm_drop_rate=0.0,
        ssm_simple_init=False,
        forward_type="v2",
        mlp_ratio=4.0,
        mlp_act_layer="gelu",
        mlp_drop_rate=0.0,
        drop_path_rate=0.1,
        patch_norm=True,
        norm_layer="LN",
        sample_version: str = "v2",
        patchembed_version: str = "v1",
        use_checkpoint=False,
        channel_adaptive='CA',
        scan="cross",
        PE='no',
        img_resolution=256,
        scan_number=4,
        extent='no',
        channel_input='conv',
        **kwargs,
    ):
        super().__init__()

        depths = list(reversed(depths))
        self.num_layers = len(depths)
        dims = list(reversed(dims))
        print("decoder dims:", dims)
        self.num_features = dims[0]
        self.dims = dims
        self.channel_adaptive = channel_adaptive
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]

        _NORMLAYERS = dict(
            ln=nn.LayerNorm,
            bn=nn.BatchNorm2d,
        )

        _ACTLAYERS = dict(
            silu=nn.SiLU,
            gelu=nn.GELU,
            relu=nn.ReLU,
            sigmoid=nn.Sigmoid,
        )

        if norm_layer.lower() in ["ln"]:
            norm_layer: nn.Module = _NORMLAYERS[norm_layer.lower()]

        if ssm_act_layer.lower() in ["silu", "gelu", "relu"]:
            ssm_act_layer: nn.Module = _ACTLAYERS[ssm_act_layer.lower()]

        if mlp_act_layer.lower() in ["silu", "gelu", "relu"]:
            mlp_act_layer: nn.Module = _ACTLAYERS[mlp_act_layer.lower()]

        _make_upsample = dict(
            v1=PatchReverseMerging2D
        ).get(sample_version, None)

        if self.channel_adaptive == 'CA':
            self.SNR_embedding = SNR_embedding(25, dims[-1], dims[-1])
            self.proj_list = nn.ModuleList()
        elif self.channel_adaptive == 'attn':
            self.hidden_dim = int(self.dims[0] * 1.5)
            self.layer_num = layer_num = 7
            self.bm_list = nn.ModuleList()
            self.sm_list = nn.ModuleList()
            self.sm_list.append(nn.Linear(self.dims[0], self.hidden_dim))
            for i in range(layer_num):
                if i == layer_num - 1:
                    outdim = self.dims[0]
                else:
                    outdim = self.hidden_dim
                self.bm_list.append(AdaptiveModulator(self.hidden_dim))
                self.sm_list.append(nn.Linear(self.hidden_dim, outdim))

            self.sigmoid = nn.Sigmoid()
        elif self.channel_adaptive == 'ssm':
            pass
        elif self.channel_adaptive == 'no':
            pass
        else:
            raise ValueError("channel adaptive error")

        self.layers = nn.ModuleList()
        for i_layer in range(self.num_layers):
            upsample = _make_upsample(
                self.dims[i_layer],
                self.dims[i_layer + 1],
                norm_layer=norm_layer,
            ) if (i_layer < self.num_layers - 1) else _make_upsample(
                self.dims[-1],
                3,
                norm_layer=norm_layer,
            )

            enable_zamba = (i_layer < 2)
            enable_sp_prefix = (i_layer < 2)
            self.layers.append(self._make_layer(
                dim=self.dims[i_layer],
                global_anchor_dim=self.dims[0],
                drop_path=dpr[sum(depths[:i_layer]):sum(depths[:i_layer + 1])],
                use_checkpoint=use_checkpoint,
                norm_layer=norm_layer,
                upsample=upsample,
                ssm_d_state=ssm_d_state,
                ssm_ratio=ssm_ratio,
                ssm_rank_ratio=ssm_rank_ratio,
                ssm_dt_rank=ssm_dt_rank,
                ssm_act_layer=ssm_act_layer,
                ssm_conv=ssm_conv,
                ssm_conv_bias=ssm_conv_bias,
                ssm_drop_rate=ssm_drop_rate,
                ssm_simple_init=ssm_simple_init,
                forward_type=forward_type,
                mlp_ratio=mlp_ratio,
                mlp_act_layer=mlp_act_layer,
                mlp_drop_rate=mlp_drop_rate,
                SNR_dim=dims[-1],
                scan=scan,
                PE=PE,
                resolution=img_resolution // (2 ** (self.num_layers - i_layer)),
                scan_number=scan_number,
                extent=extent,
                use_zamba_fusion=enable_zamba,
                use_state_prior=enable_sp_prefix,
                is_first_stage=(i_layer == 0)
            ))

        self.channel_input = channel_input
        if channel_input == 'conv':
            self.head = nn.Conv2d(out_chans, dims[0], kernel_size=1, padding=0, stride=1)
        elif channel_input == 'fc':
            self.head = nn.Linear(out_chans, dims[0])
        elif channel_input in ['ssm', 'ssm_revise']:
            self.out_norm = nn.LayerNorm(out_chans)
            self.head = nn.Conv2d(out_chans, dims[0], kernel_size=1, padding=0, stride=1)
            self.K = self.K2 = 1
            d_inner = out_chans
            self.dt_scale = 1.0
            self.d_state = int((img_resolution // 2 ** 4) ** 2 // 4)
            self.dt_rank = int(self.d_state // 2)

            self.x_proj = [
                nn.Linear(d_inner, (self.dt_rank + self.d_state * 2), bias=False)
                for _ in range(self.K)
            ]
            self.out_norm = nn.LayerNorm(d_inner)
            self.x_proj_weight = nn.Parameter(torch.stack([t.weight for t in self.x_proj], dim=0))
            del self.x_proj

            self.dt_projs = [
                self.dt_init(self.dt_rank, d_inner, self.dt_scale, 'random', 0.001, 0.1, 1e-4)
                for _ in range(self.K)
            ]
            self.dt_projs_weight = nn.Parameter(torch.stack([t.weight for t in self.dt_projs], dim=0))
            self.dt_projs_bias = nn.Parameter(torch.stack([t.bias for t in self.dt_projs], dim=0))
            del self.dt_projs

            self.A_logs = self.A_log_init(self.d_state, d_inner, copies=self.K2, merge=True)
            self.Ds = self.D_init(d_inner, copies=self.K2, merge=True)

        self.apply(self._init_weights)

        for m in self.modules():
            if hasattr(m, 'fusion_gate'):
                nn.init.constant_(m.fusion_gate[-2].bias, -4.0)
                nn.init.zeros_(m.fusion_gate[-2].weight)
                nn.init.zeros_(m.x0_proj.weight)
                nn.init.zeros_(m.x0_proj.bias)

    def _init_weights(self, m: nn.Module):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def _make_layer(self,
                    dim=96,
                    global_anchor_dim=768,
                    drop_path=[0.1, 0.1],
                    use_checkpoint=False,
                    norm_layer=nn.LayerNorm,
                    upsample=nn.Identity(),
                    ssm_d_state=16,
                    ssm_ratio=2.0,
                    ssm_rank_ratio=2.0,
                    ssm_dt_rank="auto",
                    ssm_act_layer=nn.SiLU,
                    ssm_conv=3,
                    ssm_conv_bias=True,
                    ssm_drop_rate=0.0,
                    ssm_simple_init=False,
                    forward_type="v2",
                    mlp_ratio=4.0,
                    mlp_act_layer=nn.GELU,
                    mlp_drop_rate=0.0,
                    SNR_dim=96,
                    scan="cross",
                    PE='no',
                    resolution=128,
                    scan_number=4,
                    extent='no',
                    use_zamba_fusion=True,
                    use_state_prior=False,
                    **kwargs,
                    ):
        depth = len(drop_path)
        blocks = []

        if self.channel_adaptive == 'CA':
            self.proj_list.append(nn.Linear(SNR_dim, dim))

        for d in range(depth):
            blocks.append(VSSBlock(
                hidden_dim=dim,
                global_anchor_dim=global_anchor_dim,
                drop_path=drop_path[d],
                norm_layer=norm_layer,
                ssm_d_state=ssm_d_state,
                ssm_ratio=ssm_ratio,
                ssm_rank_ratio=ssm_rank_ratio,
                ssm_dt_rank=ssm_dt_rank,
                ssm_act_layer=ssm_act_layer,
                ssm_conv=ssm_conv,
                ssm_conv_bias=ssm_conv_bias,
                ssm_drop_rate=ssm_drop_rate,
                ssm_simple_init=ssm_simple_init,
                forward_type=forward_type,
                mlp_ratio=mlp_ratio,
                mlp_act_layer=mlp_act_layer,
                mlp_drop_rate=mlp_drop_rate,
                use_checkpoint=use_checkpoint,
                scan=scan,
                PE=PE,
                resolution=resolution,
                scan_number=scan_number,
                extent=extent,
                channel_adaptive=self.channel_adaptive,
                is_encoder=False,
                use_state_prior=use_state_prior,
                use_zamba_fusion=use_zamba_fusion
            ))

        return nn.Sequential(OrderedDict(
            blocks=nn.Sequential(*blocks, ),
            upsample=upsample,
        ))

    @staticmethod
    def dt_init(dt_rank, d_inner, dt_scale=1.0, dt_init="random", dt_min=0.001, dt_max=0.1, dt_init_floor=1e-4, **factory_kwargs):
        dt_proj = nn.Linear(dt_rank, d_inner, bias=True, **factory_kwargs)
        dt_init_std = dt_rank ** -0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(dt_proj.weight, dt_init_std)
        elif dt_init == "random":
            nn.init.uniform_(dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError

        dt = torch.exp(
            torch.rand(d_inner, **factory_kwargs) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            dt_proj.bias.copy_(inv_dt)
        return dt_proj

    @staticmethod
    def A_log_init(d_state, d_inner, copies=-1, device=None, merge=True):
        A = repeat(
            torch.arange(1, d_state + 1, dtype=torch.float32, device=device),
            "n -> d n",
            d=d_inner,
        ).contiguous()
        A_log = torch.log(A)

        if copies > 0:
            A_log = repeat(A_log, "d n -> r d n", r=copies)
            if merge:
                A_log = A_log.flatten(0, 1)
        A_log = nn.Parameter(A_log)
        A_log._no_weight_decay = True
        return A_log

    @staticmethod
    def D_init(d_inner, copies=-1, device=None, merge=True):
        D = torch.ones(d_inner, device=device)
        if copies > 0:
            D = repeat(D, "n1 -> r n1", r=copies)
            if merge:
                D = D.flatten(0, 1)
        D = nn.Parameter(D)
        D._no_weight_decay = True
        return D

    def forward(self, x: torch.Tensor, SNR):
        x = self.head(x)
        x = x.permute(0, 2, 3, 1)

        true_x0 = x.clone()

        if self.channel_adaptive == "CA":
            SNR_embed = x.new_ones([x.shape[0], ], dtype=torch.long) * SNR
            SNR_embedding = self.SNR_embedding(SNR_embed)
            for layer, proj in zip(self.layers, self.proj_list):
                emb = proj(SNR_embedding)[:, None, None, :]
                x = x + emb
                x = layer((x, SNR, true_x0))

        elif self.channel_adaptive == "attn":
            B, H, W, C = x.shape
            x = x.flatten(1, 2)
            snr_cuda = torch.tensor(SNR, dtype=torch.float).cuda()
            snr_batch = snr_cuda.unsqueeze(0).expand(B, -1)

            for i in range(self.layer_num):
                if i == 0:
                    temp = self.sm_list[i](x.detach())
                else:
                    temp = self.sm_list[i](temp)

                bm = self.bm_list[i](snr_batch).unsqueeze(1).expand(-1, H * W // (4 ** self.num_layers), -1)
                temp = temp * bm

            mod_val = self.sigmoid(self.sm_list[-1](temp))
            x = x * mod_val
            b, l, c = x.shape
            x = x.view(B, int(math.sqrt(l)), int(math.sqrt(l)), -1)

            x0 = x.clone()
            for layer in self.layers:
                x = layer((x, SNR, true_x0))
        else:
            for layer in self.layers:
                x = layer((x, SNR, true_x0))

        x = x.permute(0, 3, 1, 2)

        return x

    def flops(self, shape=(3, 224, 224)):
        supported_ops = {
            "aten::silu": None,
            "aten::neg": None,
            "aten::exp": None,
            "aten::flip": None,
            "prim::PythonOp.SelectiveScan": selective_scan_flop_jit,
        }

        model = copy.deepcopy(self)
        model.cuda().eval()

        input = torch.randn((1, *shape), device=next(model.parameters()).device)
        params = parameter_count(model)[""]

        Gflops, unsupported = flop_count(model=model, inputs=(input,), supported_ops=supported_ops)

        del model, input
        return sum(Gflops.values()) * 1e9


def create_decoder(config):
    decoder_kwargs = dict(
        patch_size=config.MODEL.VSSM.PATCH_SIZE,
        in_chans=config.MODEL.VSSM.IN_CHANS,
        out_chans=config.MODEL.VSSM.OUT_CHANS,
        depths=config.MODEL.VSSM.DEPTHS,
        dims=config.MODEL.VSSM.EMBED_DIM,
        ssm_d_state=config.MODEL.VSSM.SSM_D_STATE,
        ssm_ratio=2.0,
        ssm_rank_ratio=config.MODEL.VSSM.SSM_RANK_RATIO,
        ssm_dt_rank=("auto" if config.MODEL.VSSM.SSM_DT_RANK == "auto" else int(config.MODEL.VSSM.SSM_DT_RANK)),
        ssm_act_layer=config.MODEL.VSSM.SSM_ACT_LAYER,
        ssm_conv=config.MODEL.VSSM.SSM_CONV,
        ssm_conv_bias=config.MODEL.VSSM.SSM_CONV_BIAS,
        ssm_drop_rate=config.MODEL.VSSM.SSM_DROP_RATE,
        ssm_simple_init=config.MODEL.VSSM.SSM_SIMPLE_INIT,
        forward_type=config.MODEL.VSSM.SSM_FORWARDTYPE,
        mlp_ratio=config.MODEL.VSSM.MLP_RATIO,
        mlp_act_layer=config.MODEL.VSSM.MLP_ACT_LAYER,
        mlp_drop_rate=config.MODEL.VSSM.MLP_DROP_RATE,
        drop_path_rate=config.MODEL.DROP_PATH_RATE,
        patch_norm=config.MODEL.VSSM.PATCH_NORM,
        norm_layer=config.MODEL.VSSM.NORM_LAYER,
        sample_version=config.MODEL.VSSM.DOWNSAMPLE,
        patchembed_version=config.MODEL.VSSM.PATCHEMBED,
        use_checkpoint=config.TRAIN.USE_CHECKPOINT,
        channel_adaptive=config.CHANNEL.ADAPTIVE,
        scan=config.MODEL.VSSM.SCAN,
        PE=config.MODEL.VSSM.PE,
        img_resolution=config.DATA.IMG_SIZE,
        scan_number=config.MODEL.VSSM.SCAN_NUMBER,
        extent=config.MODEL.VSSM.Extent,
        channel_input=config.MODEL.VSSM.channel_input)

    model = Mamba_decoder(**decoder_kwargs)
    return model
