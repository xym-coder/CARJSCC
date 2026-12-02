import os
import time
import math
import copy
from functools import partial
from typing import Optional, Callable, Any
from collections import OrderedDict
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
from einops import rearrange, repeat
from timm.models.layers import DropPath, trunc_normal_
from fvcore.nn import FlopCountAnalysis, flop_count_str, flop_count, parameter_count

DropPath.__repr__ = lambda self: f"timm.DropPath({self.drop_prob})"

try:
    "sscore acts the same as mamba_ssm"
    SSMODE = "sscore"
    import adaptive_selective_scan_cuda_core
except Exception as e:
    print(e, flush=True)
    "you should install mamba_ssm to use this"
    SSMODE = "mamba_ssm"
    import selective_scan_cuda


class ChannelAwareStateInit(nn.Module):
    def __init__(self, dim, snr_dim=None):
        super().__init__()
        if snr_dim is None:
            snr_dim = dim
            
        self.snr_mlp = nn.Sequential(
            nn.Linear(1, snr_dim),
            nn.SiLU(),
            nn.Linear(snr_dim, dim)
        )
        self.init_mlp = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.SiLU(),
            nn.Linear(dim, dim)
        )
        
        nn.init.normal_(self.init_mlp[-1].weight, std=1e-3)
        nn.init.zeros_(self.init_mlp[-1].bias)
        self.state_scale = nn.Parameter(torch.tensor(0.001))
        self.last_prior_mean = 0.0
        self.last_prior_std = 0.0

    def forward(self, x, snr, mode='full'):
        visual_prior = x.mean(dim=(2, 3))
        snr_prior = self.snr_mlp(snr)
        
        if mode == 'visual_only':
            snr_prior = torch.zeros_like(snr_prior)
        elif mode == 'snr_only':
            visual_prior = torch.zeros_like(visual_prior)
        elif mode == 'baseline':
            return None
            
        raw_prior = self.init_mlp(torch.cat([visual_prior, snr_prior], dim=-1))
        prior = self.state_scale * raw_prior
        
        if self.training:
            self.last_prior_mean = prior.abs().mean().item()
            self.last_prior_std = prior.std().item()
            
        return prior


class LocalPriorModulator(nn.Module):
    def __init__(self, dim, window_size=16, reduction=4):
        super().__init__()

        self.window_size = window_size

        hidden_dim = max(dim // reduction, 1)

        self.attention = nn.Sequential(
            nn.Linear(dim + 1, hidden_dim, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, dim, bias=False),
            nn.Sigmoid()
        )

        self.alpha_logit = nn.Parameter(
            torch.zeros(1, dim, 1, 1)
        )

    def forward(self, x, snr):
        B, C, H, W = x.shape

        g = F.adaptive_avg_pool2d(x, 1).flatten(1)

        if not torch.is_tensor(snr):
            snr = torch.as_tensor(
                snr, device=x.device, dtype=x.dtype
            )
        else:
            snr = snr.to(device=x.device, dtype=x.dtype)

        snr = snr.reshape(-1)

        if snr.numel() == 1:
            snr = snr.expand(B)
        elif snr.numel() != B:
            raise ValueError(
                f"Expected SNR with 1 or {B} elements, "
                f"but got {snr.numel()}"
            )

        snr = snr.view(B, 1)

        snr_norm = snr / 10.0

        m = torch.cat([g, snr_norm], dim=1)

        w = self.attention(m).view(B, C, 1, 1)

        alpha = 0.1 * torch.sigmoid(self.alpha_logit)

        modulation = 1.0 + alpha * (2.0 * w - 1.0)

        return x * modulation


class Adaptive_SelectiveScan(torch.autograd.Function):
    @staticmethod
    @torch.cuda.amp.custom_fwd(cast_inputs=torch.float32)
    def forward(
        ctx, u, delta, A, B, C, D=None, delta_bias=None, delta_softplus=False, nrows=1, snr=10
    ):
        assert nrows in [1, 2, 3, 4], f"{nrows}"
        assert u.shape[1] % (B.shape[1] * nrows) == 0, f"{nrows}, {u.shape}, {B.shape}"
        ctx.delta_softplus = delta_softplus
        ctx.nrows = nrows
        if u.stride(-1) != 1:
            u = u.contiguous()
        if delta.stride(-1) != 1:
            delta = delta.contiguous()
        if D is not None:
            D = D.contiguous()
        if B.stride(-1) != 1:
            B = B.contiguous()
        if C.stride(-1) != 1:
            C = C.contiguous()
        if B.dim() == 3:
            B = B.unsqueeze(dim=1)
            ctx.squeeze_B = True
        if C.dim() == 3:
            C = C.unsqueeze(dim=1)
            ctx.squeeze_C = True
        if SSMODE == "mamba_ssm":
            out, x, *rest = selective_scan_cuda.fwd(
                u, delta, A, B, C, D, None, delta_bias, delta_softplus
            )
        else:
            out, x, *rest = adaptive_selective_scan_cuda_core.fwd(
                u, delta, A, B, C, D, delta_bias, delta_softplus, nrows, snr
            )
        ctx.save_for_backward(u, delta, A, B, C, D, delta_bias, x)

        return out

    @staticmethod
    @torch.cuda.amp.custom_bwd
    def backward(ctx, dout, *args):
        u, delta, A, B, C, D, delta_bias, x = ctx.saved_tensors
        flag = 0
        if dout.stride(-1) != 1:
            dout = dout.contiguous()

        if SSMODE == "mamba_ssm":
            du, ddelta, dA, dB, dC, dD, ddelta_bias, *rest = selective_scan_cuda.bwd(
                u,
                delta,
                A,
                B,
                C,
                D,
                None,
                delta_bias,
                dout,
                x,
                None,
                None,
                ctx.delta_softplus,
                False,
            )
        else:
            du, ddelta, dA, dB, dC, dD, ddelta_bias, *rest = adaptive_selective_scan_cuda_core.bwd(
                u,
                delta,
                A,
                B,
                C,
                D,
                delta_bias,
                dout,
                x,
                ctx.delta_softplus,
                1
            )
        dB = dB.squeeze(1) if getattr(ctx, "squeeze_B", False) else dB
        dC = dC.squeeze(1) if getattr(ctx, "squeeze_C", False) else dC

        return (du, ddelta, dA, dB, dC, dD, ddelta_bias, None, None, None)


class SelectiveScan(torch.autograd.Function):
    @staticmethod
    @torch.cuda.amp.custom_fwd(cast_inputs=torch.float32)
    def forward(ctx, u, delta, A, B, C, D=None, delta_bias=None, delta_softplus=False, nrows=1):
        assert nrows in [1, 2, 3, 4], f"{nrows}"
        assert u.shape[1] % (B.shape[1] * nrows) == 0, f"{nrows}, {u.shape}, {B.shape}"
        ctx.delta_softplus = delta_softplus
        ctx.nrows = nrows
        if u.stride(-1) != 1:
            u = u.contiguous()
        if delta.stride(-1) != 1:
            delta = delta.contiguous()
        if D is not None:
            D = D.contiguous()
        if B.stride(-1) != 1:
            B = B.contiguous()
        if C.stride(-1) != 1:
            C = C.contiguous()
        if B.dim() == 3:
            B = B.unsqueeze(dim=1)
            ctx.squeeze_B = True
        if C.dim() == 3:
            C = C.unsqueeze(dim=1)
            ctx.squeeze_C = True
        if SSMODE == "mamba_ssm":
            out, x, *rest = selective_scan_cuda.fwd(
                u, delta, A, B, C, D, None, delta_bias, delta_softplus
            )
        else:
            out, x, *rest = selective_scan_cuda_core.fwd(
                u, delta, A, B, C, D, delta_bias, delta_softplus, nrows
            )
        ctx.save_for_backward(u, delta, A, B, C, D, delta_bias, x)

        return out

    @staticmethod
    @torch.cuda.amp.custom_bwd
    def backward(ctx, dout, *args):
        u, delta, A, B, C, D, delta_bias, x = ctx.saved_tensors
        if dout.stride(-1) != 1:
            dout = dout.contiguous()

        if SSMODE == "mamba_ssm":
            du, ddelta, dA, dB, dC, dD, ddelta_bias, *rest = selective_scan_cuda.bwd(
                u,
                delta,
                A,
                B,
                C,
                D,
                None,
                delta_bias,
                dout,
                x,
                None,
                None,
                ctx.delta_softplus,
                False,
            )
        else:
            du, ddelta, dA, dB, dC, dD, ddelta_bias, *rest = selective_scan_cuda_core.bwd(
                u,
                delta,
                A,
                B,
                C,
                D,
                delta_bias,
                dout,
                x,
                ctx.delta_softplus,
                1
            )
        dB = dB.squeeze(1) if getattr(ctx, "squeeze_B", False) else dB
        dC = dC.squeeze(1) if getattr(ctx, "squeeze_C", False) else dC

        return (du, ddelta, dA, dB, dC, dD, ddelta_bias, None, None)


class CrossScan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor):
        B, C, H, W = x.shape
        ctx.shape = (B, C, H, W)

        xs = x.new_empty((B, 4, C, H * W))
        xs[:, 0] = x.flatten(2, 3)
        xs[:, 1] = x.transpose(dim0=2, dim1=3).flatten(2, 3)
        xs[:, 2:4] = torch.flip(xs[:, 0:2], dims=[-1])
        return xs

    @staticmethod
    def backward(ctx, ys: torch.Tensor):

        B, C, H, W = ctx.shape
        L = H * W
        ys = ys[:, 0:2] + ys[:, 2:4].flip(dims=[-1]).view(B, 2, -1, L)
        y = ys[:, 0] + ys[:, 1].view(B, -1, W, H).transpose(dim0=2, dim1=3).contiguous().view(
            B, -1, L
        )
        end = time.time()

        return y.view(B, -1, H, W)


class CrossMerge(torch.autograd.Function):
    @staticmethod
    def forward(ctx, ys: torch.Tensor):
        B, K, D, H, W = ys.shape
        ctx.shape = (H, W)
        ys = ys.view(B, K, D, -1)

        ys = ys[:, 0:2] + ys[:, 2:4].flip(dims=[-1]).view(B, 2, D, -1)
        y = ys[:, 0] + ys[:, 1].view(B, -1, W, H).transpose(dim0=2, dim1=3).contiguous().view(
            B, D, -1
        )

        return y

    @staticmethod
    def backward(ctx, x: torch.Tensor):

        H, W = ctx.shape
        B, C, L = x.shape
        xs = x.new_empty((B, 4, C, L))
        xs[:, 0] = x
        xs[:, 1] = x.view(B, C, H, W).transpose(dim0=2, dim1=3).flatten(2, 3)
        xs[:, 2:4] = torch.flip(xs[:, 0:2], dims=[-1])
        xs = xs.view(B, 4, C, H, W)
        return xs, None, None


class CrossScan2(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor):
        B, C, H, W = x.shape
        ctx.shape = (B, C, H, W)

        xs = x.new_empty((B, 2, C, H * W))
        xs[:, 0] = x.flatten(2, 3)

        xs[:, 1] = torch.flip(xs[:, 0], dims=[-1])
        return xs

    @staticmethod
    def backward(ctx, ys: torch.Tensor):
        B, C, H, W = ctx.shape
        L = H * W
        ys = ys[:, 0].view(B, 1, -1, L) + ys[:, 1].flip(dims=[-1]).view(B, 1, -1, L)

        end = time.time()

        return ys.view(B, -1, H, W)


class CrossMerge2(torch.autograd.Function):
    @staticmethod
    def forward(ctx, ys: torch.Tensor):
        B, K, D, H, W = ys.shape
        ctx.shape = (H, W)
        ys = ys.view(B, K, D, -1)
        ys = ys[:, 0].view(B, 1, D, -1) + ys[:, 1].flip(dims=[-1]).view(B, 1, D, -1)

        y = ys.view(B, D, -1)
        return y

    @staticmethod
    def backward(ctx, x: torch.Tensor):
        H, W = ctx.shape
        B, C, L = x.shape
        xs = x.new_empty((B, 2, C, L))
        xs[:, 0] = x

        xs[:, 1] = torch.flip(xs[:, 0], dims=[-1])

        xs = xs.view(B, 2, C, H, W)
        return xs, None, None


import torch
import torch.nn.functional as F

def cross_selective_scan(
    x: torch.Tensor = None,
    x_proj_weight: torch.Tensor = None,
    x_proj_bias: torch.Tensor = None,
    dt_projs_weight: torch.Tensor = None,
    dt_projs_bias: torch.Tensor = None,
    A_logs: torch.Tensor = None,
    Ds: torch.Tensor = None,
    out_norm: torch.nn.Module = None,
    nrows=-1,
    delta_softplus=True,
    to_dtype=True,
    scan="cross",
    conv_scan=None,
    conv_merge=None,
    scan_number=4,
    adaptive="no",
    snr=10,
    InvertScan=None,
    InvertMerge=None,
    delta_scale=None,
    delta_shift=None,
    prior_token=None,
):
    B, C, H, W = x.shape
    D, N = A_logs.shape
    K, D, R = dt_projs_weight.shape
    L = H * W
    
    if nrows < 1:
        if C % 4 == 0: nrows = 4
        elif C % 3 == 0: nrows = 3
        elif C % 2 == 0: nrows = 2
        else: nrows = 1

    if scan_number == 2:
        xs = CrossScan2.apply(x)
    elif scan_number == 4:
        xs = CrossScan.apply(x)
    else:
        raise ValueError("scan number error")

    L_new = L

    if prior_token is not None:
        p_token = prior_token.unsqueeze(1).unsqueeze(-1).expand(B, K, C, 1)
        xs = torch.cat([p_token, xs], dim=-1)
        L_new += 1

    x_dbl = torch.einsum("b k d l, k c d -> b k c l", xs, x_proj_weight)
    if x_proj_bias is not None:
        x_dbl = x_dbl + x_proj_bias.view(1, K, -1, 1)
        
    dts, Bs, Cs = torch.split(x_dbl, [R, N, N], dim=2)
    dts = torch.einsum("b k r l, k d r -> b k d l", dts, dt_projs_weight)
    
    if delta_scale is not None:
        safe_scale = torch.tanh(delta_scale)
        dts = dts * (1.0 + safe_scale)

    xs = xs.view(B, -1, L_new).to(torch.float)
    dts = dts.contiguous().view(B, -1, L_new).to(torch.float)
    As = -torch.exp(A_logs.to(torch.float))
    Bs = Bs.contiguous().to(torch.float)
    Cs = Cs.contiguous().to(torch.float)
    Ds = Ds.to(torch.float)
    delta_bias = dt_projs_bias.view(-1).to(torch.float)

    def selective_scan(u, delta, A, B, C, D=None, delta_bias=None, delta_softplus=True, nrows=1, adaptive="no", snr=10):
        if adaptive == "ssm":
            return Adaptive_SelectiveScan.apply(u, delta, A, B, C, D, delta_bias, delta_softplus, nrows, snr)
        else:
            return SelectiveScan.apply(u, delta, A, B, C, D, delta_bias, delta_softplus, nrows)

    ys: torch.Tensor = selective_scan(
        xs, dts, As, Bs, Cs, Ds, delta_bias, delta_softplus, nrows, adaptive, snr
    ).view(B, K, -1, L_new)

    if prior_token is not None:
        ys = ys[:, :, :, 1:]

    ys = ys.contiguous().view(B, K, -1, H, W)

    if scan_number == 2:
        y: torch.Tensor = CrossMerge2.apply(ys)
    elif scan_number == 4:
        y: torch.Tensor = CrossMerge.apply(ys)
    else:
        raise ValueError("scan number error")

    y = y.transpose(dim0=1, dim1=2).contiguous()
    if out_norm is not None:
        y = out_norm(y)
    y = y.view(B, H, W, -1)
    
    return y.to(x.dtype) if to_dtype else y

class PatchMerging2D(nn.Module):
    def __init__(self, dim, out_dim=-1, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.reduction = nn.Linear(4 * dim, (2 * dim) if out_dim < 0 else out_dim, bias=False)
        self.norm = norm_layer(4 * dim)

    @staticmethod
    def _patch_merging_pad(x: torch.Tensor):
        x = x[0]
        H, W, _ = x.shape[-3:]
        if (W % 2 != 0) or (H % 2 != 0):
            x = F.pad(x, (0, 0, 0, W % 2, 0, H % 2))
        x0 = x[..., 0::2, 0::2, :]
        x1 = x[..., 1::2, 0::2, :]
        x2 = x[..., 0::2, 1::2, :]
        x3 = x[..., 1::2, 1::2, :]
        x = torch.cat([x0, x1, x2, x3], -1)
        return x

    def forward(self, x):
        x = self._patch_merging_pad(x)
        x = self.norm(x)
        x = self.reduction(x)

        return x


class PatchReverseMerging2D(nn.Module):
    def __init__(self, dim, out_dim, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.out_dim = out_dim
        self.increment = nn.Linear(dim, out_dim * 4, bias=False)
        self.norm = norm_layer(dim)

    def forward(self, x):
        x = x[0]
        H, W, _ = x.shape[-3:]
        assert H % 2 == 0 and W % 2 == 0, f"x size ({H}*{W}) are not even."
        x = self.norm(x)
        x = self.increment(x)
        x = x.permute(0, 3, 1, 2)
        x = nn.PixelShuffle(2)(x)

        x = x.permute(0, 2, 3, 1)
        return x


class SS2D(nn.Module):
    def __init__(
        self,
        d_model=96,
        d_state=16,
        ssm_ratio=2.0,
        ssm_rank_ratio=2.0,
        dt_rank="auto",
        act_layer=nn.SiLU,
        d_conv=3,
        conv_bias=True,
        dropout=0.0,
        bias=False,
        dt_min=0.001,
        dt_max=0.1,
        dt_init="random",
        dt_scale=1.0,
        dt_init_floor=1e-4,
        simple_init=False,
        forward_type="v2",
        scan="cross",
        PE="no",
        resolution=128,
        scan_number=4,
        adaptive="no",
        use_csi=False,
        use_state_prior=False,
        **kwargs,
    ):
        self.adaptive = adaptive
        self.scan = scan
        self.PE = PE
        factory_kwargs = {"device": None, "dtype": None}
        super().__init__()
        
        d_expand = int(ssm_ratio * d_model)
        d_inner = int(min(ssm_rank_ratio, ssm_ratio) * d_model) if ssm_rank_ratio > 0 else d_expand
        self.dt_rank = math.ceil(d_model / 16) if dt_rank == "auto" else dt_rank
        self.d_state = math.ceil(d_model / 6) if d_state == "auto" else d_state
        self.d_conv = d_conv
        self.scan_number = scan_number
        
        self.disable_z_act = forward_type[-len("nozact") :] == "nozact"
        if self.disable_z_act:
            forward_type = forward_type[: -len("nozact")]

        if forward_type[-len("softmax") :] == "softmax":
            forward_type = forward_type[: -len("softmax")]
            self.out_norm = nn.Softmax(dim=1)
        elif forward_type[-len("sigmoid") :] == "sigmoid":
            forward_type = forward_type[: -len("sigmoid")]
            self.out_norm = nn.Sigmoid()
        else:
            self.out_norm = nn.LayerNorm(d_inner)

        self.forward_core = dict(
            v0=self.forward_corev0,
            v0_seq=self.forward_corev0_seq,
            v1=self.forward_corev2,
            v2=self.forward_corev2,
            share_ssm=self.forward_corev0_share_ssm,
            share_a=self.forward_corev0_share_a,
        ).get(forward_type, self.forward_corev2)
        
        self.K = scan_number if forward_type not in ["share_ssm"] else 1
        self.K2 = self.K if forward_type not in ["share_a"] else 1
        
        self.in_proj = nn.Linear(d_model, d_expand * 2, bias=bias, **factory_kwargs)
        self.act: nn.Module = act_layer()

        if self.d_conv > 1:
            self.conv2d = nn.Conv2d(
                in_channels=d_expand,
                out_channels=d_expand,
                groups=d_expand,
                bias=conv_bias,
                kernel_size=d_conv,
                padding=(d_conv - 1) // 2,
                **factory_kwargs,
            )
        if self.scan == "learning":
            self.conv_scan = conv_scan(d_expand, 32, 4, 4, 0)
            self.conv_merge = conv_merge(d_expand, 2, 3, 1, 1)
        else:
            self.scan_direction = None
            self.scan_direction_reverse = None

        self.ssm_low_rank = False
        if d_inner < d_expand:
            self.ssm_low_rank = True
            self.in_rank = nn.Conv2d(d_expand, d_inner, kernel_size=1, bias=False, **factory_kwargs)
            self.out_rank = nn.Linear(d_inner, d_expand, bias=False, **factory_kwargs)

        self.use_csi = use_csi
        if self.use_csi:
            self.csi_module = ChannelAwareStateInit(dim=d_inner)

        self.use_state_prior = use_state_prior
        if self.use_state_prior:
            self.sp_modulator = LocalPriorModulator(dim=d_inner, window_size=16)

        self.x_proj = [
            nn.Linear(d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs)
            for _ in range(self.K)
        ]
        self.x_proj_weight = nn.Parameter(torch.stack([t.weight for t in self.x_proj], dim=0))
        del self.x_proj
        
        self.dt_projs = [
            self.dt_init(self.dt_rank, d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor, **factory_kwargs)
            for _ in range(self.K)
        ]
        self.dt_projs_weight = nn.Parameter(torch.stack([t.weight for t in self.dt_projs], dim=0))
        self.dt_projs_bias = nn.Parameter(torch.stack([t.bias for t in self.dt_projs], dim=0))
        del self.dt_projs

        self.A_logs = self.A_log_init(self.d_state, d_inner, copies=self.K2, merge=True)
        self.Ds = self.D_init(d_inner, copies=self.K2, merge=True)

        self.out_proj = nn.Linear(d_expand, d_model, bias=bias, **factory_kwargs)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        
        self.delta_snr_mlp = nn.Sequential(
            nn.Linear(1, d_inner // 4 + 1),
            nn.SiLU(),
            nn.Linear(d_inner // 4 + 1, self.K * d_inner * 2)
        )
        nn.init.zeros_(self.delta_snr_mlp[-1].weight)
        nn.init.zeros_(self.delta_snr_mlp[-1].bias)

        if simple_init:
            self.Ds = nn.Parameter(torch.ones((self.K2 * d_inner)))
            self.A_logs = nn.Parameter(torch.randn((self.K2 * d_inner, self.d_state)))
            self.dt_projs_weight = nn.Parameter(torch.randn((self.K, d_inner, self.dt_rank)))
            self.dt_projs_bias = nn.Parameter(torch.randn((self.K, d_inner)))

    @staticmethod
    def dt_init(dt_rank, d_inner, dt_scale=1.0, dt_init="random", dt_min=0.001, dt_max=0.1, dt_init_floor=1e-4, **factory_kwargs):
        dt_proj = nn.Linear(dt_rank, d_inner, bias=True, **factory_kwargs)
        dt_init_std = dt_rank**-0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(dt_proj.weight, dt_init_std)
        elif dt_init == "random":
            nn.init.uniform_(dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError
        dt = torch.exp(torch.rand(d_inner, **factory_kwargs) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)).clamp(min=dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            dt_proj.bias.copy_(inv_dt)
        return dt_proj

    @staticmethod
    def A_log_init(d_state, d_inner, copies=-1, device=None, merge=True):
        A = repeat(torch.arange(1, d_state + 1, dtype=torch.float32, device=device), "n -> d n", d=d_inner).contiguous()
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

    def forward_corev0(self, x: torch.Tensor, to_dtype=False, channel_first=False):
        pass

    def forward_corev0_seq(self, x: torch.Tensor, to_dtype=False, channel_first=False):
        pass

    def forward_corev0_share_ssm(self, x: torch.Tensor, channel_first=False):
        pass

    def forward_corev0_share_a(self, x: torch.Tensor, channel_first=False):
        pass

    def forward_corev2(self, x: torch.Tensor, nrows=-1, SNR=10, channel_first=False):
        nrows = 1
        if not channel_first:
            x = x.permute(0, 3, 1, 2).contiguous()
        if self.ssm_low_rank:
            x = self.in_rank(x)
            
        B = x.shape[0]
        
        if isinstance(SNR, torch.Tensor):
            snr_val = SNR.float().view(B, 1)
        else:
            snr_val = torch.full((B, 1), float(SNR), dtype=torch.float32, device=x.device)

        prior_token = None
        if getattr(self, 'use_csi', False):
            prior_token = self.csi_module(x, snr_val, mode='full')

        if self.use_state_prior:
            x = self.sp_modulator(x, snr_val)
            
        snr_emb = self.delta_snr_mlp(snr_val)
        
        D_inner = self.dt_projs_weight.shape[1]
        snr_emb = snr_emb.view(B, self.K, D_inner, 2)
        delta_scale, delta_shift = snr_emb.chunk(2, dim=-1)
        delta_scale = delta_scale.squeeze(-1).unsqueeze(-1)
        delta_shift = delta_shift.squeeze(-1).unsqueeze(-1)

        x = cross_selective_scan(
            x,
            self.x_proj_weight,
            None,
            self.dt_projs_weight,
            self.dt_projs_bias,
            self.A_logs,
            self.Ds,
            getattr(self, "out_norm", None),
            nrows=nrows,
            delta_softplus=True,
            scan=self.scan,
            scan_number=self.scan_number,
            adaptive=self.adaptive,
            snr=SNR,
            delta_scale=delta_scale,
            delta_shift=delta_shift,
            prior_token=prior_token
        )

        if self.ssm_low_rank:
            x = self.out_rank(x)
        return x

    def forward(self, x: torch.Tensor, SNR, **kwargs):
        xz = self.in_proj(x)
        if self.d_conv > 1:
            x, z = xz.chunk(2, dim=-1)
            if not self.disable_z_act:
                z = self.act((z))
            x = x.permute(0, 3, 1, 2).contiguous()
            x = self.act((self.conv2d(x)))
        else:
            if self.disable_z_act:
                x, z = xz.chunk(2, dim=-1)
                x = self.act(x)
            else:
                xz = self.act(xz)
                x, z = xz.chunk(2, dim=-1)

        y = self.forward_core(x, channel_first=(self.d_conv > 1), SNR=SNR)

        y = y * z
        out = self.dropout(self.out_proj(y))
        return out

    def forward(self, x: torch.Tensor, SNR, **kwargs):
        xz = self.in_proj(x)
        if self.d_conv > 1:
            x, z = xz.chunk(2, dim=-1)
            if not self.disable_z_act:
                z = self.act((z))
            x = x.permute(0, 3, 1, 2).contiguous()
            x = self.act((self.conv2d(x)))
        else:
            if self.disable_z_act:
                x, z = xz.chunk(2, dim=-1)
                x = self.act(x)
            else:
                xz = self.act(xz)
                x, z = xz.chunk(2, dim=-1)

        y = self.forward_core(x, channel_first=(self.d_conv > 1), SNR=SNR)

        y = y * z
        out = self.dropout(self.out_proj(y))
        return out

class Permute(nn.Module):
    def __init__(self, *args):
        super().__init__()
        self.args = args

    def forward(self, x: torch.Tensor):
        return x.permute(*self.args)


class conv_scan(nn.Module):
    def __init__(self, C, num_expand, kernel=4, stride=4, padding=0):
        super().__init__()
        self.scan = nn.Conv2d(
            C, C * num_expand, kernel_size=kernel, stride=stride, padding=padding, groups=C
        )

    def forward(self, x):
        assert len(x.shape) == 4
        B, C, H, W = x.shape
        xs = x.new_empty(B, 4, C, H * W)
        xs[:, 0:2] = self.scan(x).view(B, 2, C, W * H)
        xs[:, 2:4] = xs[:, 0:2].flip(dims=[-1]).flip(dims=[-2])
        return xs


class conv_merge(nn.Module):
    def __init__(
        self,
        C,
        num_expand,
        kernel=3,
        stride=1,
        padding=1,
    ):
        super().__init__()
        self.merge = nn.Conv2d(
            C * num_expand, C, kernel_size=kernel, stride=stride, padding=padding, groups=C
        )

    def forward(self, x):
        assert len(x.shape) == 5
        B, D, C, H, W = x.shape
        xs = self.merge(x[:, 0:2].view(B, (D // 2) * C, H, W)).view(B, C, H * W)
        xs = self.merge(x[:, 2:4].flip(dims=[-1]).view(B, (D // 2) * C, H, W)).view(B, C, H * W)
        return xs


class Mlp(nn.Module):
    def __init__(
        self,
        in_features,
        hidden_features=None,
        out_features=None,
        act_layer=nn.GELU,
        drop=0.0,
        channels_first=False,
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features

        Linear = nn.Linear
        self.fc1 = Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class VSSBlock(nn.Module):
    def __init__(
        self,
        hidden_dim: int = 0,
        global_anchor_dim: int = 768,
        drop_path: float = 0,
        norm_layer: Callable[..., torch.nn.Module] = partial(nn.LayerNorm, eps=1e-6),
        ssm_d_state: int = 16,
        ssm_ratio=2.0,
        ssm_rank_ratio=2.0,
        ssm_dt_rank: Any = "auto",
        ssm_act_layer=nn.SiLU,
        ssm_conv: int = 3,
        ssm_conv_bias=True,
        ssm_drop_rate: float = 0,
        ssm_simple_init=False,
        forward_type="v2",
        mlp_ratio=4.0,
        mlp_act_layer=nn.GELU,
        mlp_drop_rate: float = 0.0,
        use_checkpoint: bool = False,
        scan="cross",
        PE="no",
        resolution=128,
        scan_number=4,
        extent="no",
        channel_adaptive="no",
        is_encoder=False,
        use_zamba_fusion=True,
        use_state_prior=False,
        **kwargs,
    ):
        super().__init__()
        self.ssm_branch = ssm_ratio > 0
        self.mlp_branch = mlp_ratio > 0
        self.use_checkpoint = use_checkpoint
        self.channel_adaptive = channel_adaptive
        self.is_encoder = is_encoder
        self.use_zamba_fusion = use_zamba_fusion

        if not self.is_encoder and self.use_zamba_fusion:
            self.global_anchor_dim = global_anchor_dim
            self.norm_x0 = norm_layer(self.global_anchor_dim)
            self.x0_proj = nn.Linear(self.global_anchor_dim, hidden_dim)
            
            self.fusion_gate = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim // 2),
                nn.SiLU(),
                nn.Linear(hidden_dim // 2, hidden_dim),
                nn.Sigmoid()
            )
            
            nn.init.constant_(self.fusion_gate[-2].bias, -4.0)
            nn.init.zeros_(self.x0_proj.weight)
            nn.init.zeros_(self.x0_proj.bias)

        if self.ssm_branch:
            self.norm = norm_layer(hidden_dim)
            self.op = SS2D(
                d_model=hidden_dim,
                d_state=ssm_d_state,
                ssm_ratio=ssm_ratio,
                ssm_rank_ratio=ssm_rank_ratio,
                dt_rank=ssm_dt_rank,
                act_layer=ssm_act_layer,
                d_conv=ssm_conv,
                conv_bias=ssm_conv_bias,
                dropout=ssm_drop_rate,
                simple_init=ssm_simple_init,
                forward_type=forward_type,
                scan=scan,
                PE=PE,
                resolution=resolution,
                scan_number=scan_number,
                adaptive=channel_adaptive,
                use_state_prior=use_state_prior,
            )
        self.extent_type = extent
        if extent == "no":
            pass
        elif extent == "MLP":
            self.norm_extent = norm_layer(hidden_dim)
            self.extent = Mlp(
                hidden_dim,
                hidden_dim,
                hidden_dim,
                act_layer=mlp_act_layer,
                drop=mlp_drop_rate,
                channels_first=False,
            )
        else:
            raise ValueError("extent method error")
        self.drop_path = DropPath(drop_path)

    def forward(self, y):
        x = y[0]
        SNR = y[1]
        B, H, W, C = x.shape
        
        if isinstance(SNR, torch.Tensor):
            snr_val = SNR.float().view(-1, 1)
            if snr_val.shape[0] == 1:
                snr_val = snr_val.expand(B, 1)
            snr_val = snr_val.to(x.device)
        else:
            snr_val = torch.full((B, 1), float(SNR), dtype=torch.float32, device=x.device)
            
        x_norm = self.norm(x)
        
        if len(y) > 2 and y[2] is not None:
            true_x0 = y[2]
            
            if not self.is_encoder and self.use_zamba_fusion:
                if true_x0.shape[1] != H or true_x0.shape[2] != W:
                    x0_spatial = true_x0.permute(0, 3, 1, 2).contiguous()
                    x0_spatial = F.interpolate(x0_spatial.float(), size=(H, W), mode='bilinear', align_corners=False).to(x.dtype)
                    x0_spatial = x0_spatial.permute(0, 2, 3, 1).contiguous()
                else:
                    x0_spatial = true_x0

                x0_norm = self.norm_x0(x0_spatial)
                x0_projected = self.x0_proj(x0_norm)
                
                SNR_MAX = 20.0
                snr_norm = (snr_val.view(B, 1, 1, 1) / SNR_MAX).clamp(0.0, 1.0).to(x.dtype)
                
                raw_gate = self.fusion_gate(torch.cat([x_norm, x0_projected], dim=-1))
                gate = raw_gate * snr_norm

                x_fused = x_norm + gate * x0_projected
                
                if self.use_checkpoint:
                    x_out = x + self.drop_path(checkpoint.checkpoint(self.op, x_fused, SNR))
                else:
                    x_out = x + self.drop_path(self.op(x_fused, SNR))
                    
            else:
                x_out = x + self.drop_path(self.op(x_norm, SNR))

            if self.extent_type != "no":
                x_out = x_out + self.drop_path(self.extent(self.norm_extent(x_out)))

            return (x_out, SNR, true_x0)
            
        else:
            x_out = x + self.drop_path(self.op(x_norm, SNR))
            
            if self.extent_type != "no":
                x_out = x_out + self.drop_path(self.extent(self.norm_extent(x_out)))
                
            return (x_out, SNR)
