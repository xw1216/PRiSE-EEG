import math

import torch
from torch import nn, Tensor, IntTensor
from torch.nn import RMSNorm

from common.conf import BaseStackConvArgs, BaseModelArgs
from common.type import TemporalConvType, SpectralType
from common.utils import ElectrodeSet
from model.conf import FormerModelArgs


class ChannelPositionalEncoding(nn.Module):
    def __init__(self, dim: int, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.dim = dim
        self.electrode_set = ElectrodeSet()

        self.channel_encoding = nn.Parameter(
            torch.zeros(len(self.electrode_set.Electrodes), self.dim)
        )

        self.register_buffer("pos_bank", torch.zeros((len(self.electrode_set.Electrodes), 3)), persistent=True)
        self.pos_proj = nn.Linear(3, self.dim, bias=False)

    def forward(self, chs: IntTensor, *, out_dtype = None) -> Tensor:
        # chs [batch_size, n_ch]
        # [channel, dim]
        enc = self.channel_encoding[chs.clone()]
        # enc [batch_size, n_ch, dim]
        pos = self.pos_bank[chs.clone()]
        pos_enc = self.pos_proj(pos)
        out = enc + pos_enc

        # PERF_OPT:
        # When training with bf16 autocast, `x_embed` is often bf16 but this module's params/buffers
        # are fp32 by default. If we return fp32 here, `x_embed + ch_pos` will silently promote to fp32
        # and the rest of the network may run in fp32 (slow + more memory).
        # We only cast this *small* positional tensor to the requested dtype.
        if out_dtype is not None and out.dtype != out_dtype:
            out = out.to(dtype=out_dtype)
        return out

    def reset_parameters(self):
        std = self.dim ** -0.5
        self.pos_proj.reset_parameters()
        nn.init.trunc_normal_(
            self.channel_encoding,
            mean=0., std=std,
            a=-3 * std,
            b=3 * std,
        )


class RotaryPositionalEncoding(nn.Module):
    def __init__(self, dim: int, base=10000, seq_len=1024, device=None):
        super().__init__()
        self.dim: int = dim
        self.base = base
        self.max_seq_len_cached = seq_len

        # PERF_OPT:
        # - keep `inv_freq` as a registered buffer so it moves with `.to(device)`.
        # - avoid storing a separate `self.device`-bound tensor that could drift from module device.
        # PERF_OPT: `device=None` is a valid configuration; avoid passing None into torch.arange(device=...).
        arange = torch.arange(0, self.dim, 2)
        inv_freq = 1.0 / (self.base ** (arange.float() / self.dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        emb = self.precompute()
        self.register_buffer("emb_cached", emb, persistent=False)

    def precompute(self) -> Tensor:
        # PERF_OPT:
        # - compute on the same device/dtype as `inv_freq` (already moved with module).
        # - use `torch.outer` instead of `einsum` for the simple outer-product case.
        t = torch.arange(self.max_seq_len_cached, device=self.inv_freq.device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq)
        # Different from paper, but it uses a different permutation in order to obtain the same calculation
        emb = torch.cat((freqs, freqs), dim=-1)
        emb = torch.stack(
            [
                emb.cos()[None, None, :, :],
                emb.sin()[None, None, :, :],
            ],
            dim=0,
        )

        return emb

    def forward(self, ref_tensor, seq_len=None):
        # x: [bs, num_attention_heads, seq_len, head_size]

        if seq_len > self.max_seq_len_cached:
            # This `if` block is unlikely to be run after we build sin/cos in `__init__`.
            # Keep the logic here just in case.
            self.max_seq_len_cached = seq_len
            # PERF_OPT:
            # Avoid `del` + `register_buffer` inside forward (slow, breaks torch.compile friendliness).
            # Re-assigning an existing buffer name updates the buffer entry in-place in PyTorch.
            # noinspection PyAttributeOutsideInit
            self.emb_cached = self.precompute()

        # PERF_OPT: `.to(device)` is a no-op if already on the same device.
        # Keep it to be robust when caller tensor/device differs unexpectedly.
        return self.emb_cached[:, :, :, :seq_len, ...].to(ref_tensor.device)

    def reset_parameters(self):
        # Use [...] to prevent from overriding reference of registered buffer tensor
        # PERF_OPT: rebuild on current buffer device.
        self.inv_freq[...] = 1.0 / (
            self.base ** (torch.arange(0, self.dim, 2, device=self.inv_freq.device).float() / self.dim)
        )
        emb = self.precompute()
        self.emb_cached[...] = emb


def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rotary_pos_emb(*args, enc: Tensor, position_ids: Tensor):
    # args: list[Tensor] [batch_size, seq_len, n_head, head_dim]
    # enc: Tensor [2, 1, 1, seq_len, head_dim]
    # position_ids: Tensor [batch_size, seq_len]
    # The first two dimensions of cos and sin are always 1, so we can `squeeze` them.
    cos, sin = enc[0], enc[1]
    cos = cos.squeeze(1).squeeze(0)  # [seq_len, head_dim]
    sin = sin.squeeze(1).squeeze(0)  # [seq_len, head_dim]
    cos = cos[position_ids].unsqueeze(2)  # [bs, seq_len, 1, head_dim]
    sin = sin[position_ids].unsqueeze(2)  # [bs, seq_len, 1, head_dim]

    # PERF_OPT:
    # The old code casted *each* large Q/K tensor to `cos.dtype` (often fp32), causing hidden copies.
    # We instead cast the much smaller `cos/sin` to the input dtype once.
    target_dtype = args[0].dtype
    if cos.dtype != target_dtype:
        cos = cos.to(dtype=target_dtype)
        sin = sin.to(dtype=target_dtype)

    emb = []
    for arg in args:
        s = (arg * cos) + (rotate_half(arg) * sin)
        emb.append(s)
    return emb

def apply_rotary_seq_emb(*args, enc: Tensor, seq_len: int):
    # PERF_OPT (major):
    # - Previous implementation built `position_ids = arange(seq_len).repeat(bs, 1)` every forward.
    #   This allocates and touches O(bs * seq_len) ints and also triggers an advanced-indexing gather.
    # - It also implicitly upcasted full Q/K to fp32 via `_apply_rotary_pos_emb`.
    #
    # New implementation assumes sequential positions [0..seq_len-1] (true for this codebase usage)
    # and broadcasts cos/sin without constructing `position_ids`.
    # We cast only cos/sin (small) to match the input dtype, avoiding large hidden copies.

    # args: list[Tensor] [batch_size, seq_len, n_head, head_dim]
    # enc: Tensor [2, 1, 1, seq_len, head_dim]
    cos = enc[0, 0, 0, :seq_len, :].unsqueeze(0).unsqueeze(2)  # [1, seq_len, 1, head_dim]
    sin = enc[1, 0, 0, :seq_len, :].unsqueeze(0).unsqueeze(2)  # [1, seq_len, 1, head_dim]

    target_dtype = args[0].dtype
    if cos.dtype != target_dtype:
        cos = cos.to(dtype=target_dtype)
        sin = sin.to(dtype=target_dtype)

    out = []
    for arg in args:
        out.append((arg * cos) + (rotate_half(arg) * sin))
    return out[0] if len(out) == 1 else out


class ZScoreNorm(nn.Module):
    """
    Z-Score Normalization is equivalent to Layer Normalization when elementwise affine is False but more flexible.
    """
    def __init__(self, dim_bound:tuple[int, int], eps=1e-5, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # PERF_OPT:
        # `torch.Tensor([eps])` is a CPU float tensor that forces a per-forward `.to(device,dtype)` copy.
        # Keep eps as a scalar buffer so it follows module device and can be used without `.to()`.
        self.register_buffer('eps', torch.tensor(float(eps)), persistent=False)
        self.dim_list = list(range(dim_bound[0], dim_bound[1]))

    def forward(self, x: torch.Tensor):
        mean = x.mean(dim=self.dim_list, keepdim=True)
        std = x.std(dim=self.dim_list, keepdim=True)

        # PERF_OPT: clamp with scalar eps (broadcast) without creating new device tensors.
        std = torch.clamp_min(std, self.eps.to(dtype=std.dtype))

        x_norm = (x - mean) / std
        return x_norm


class StackConv1D(nn.Module):
    def __init__(
            self,
            out_channels: int,
            kernel_sizes: list[int],
            strides: list[int],
            in_dim: int=256,
            *args, **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.n_layers = len(kernel_sizes)
        self.out_channels = out_channels
        self.kernel_sizes = kernel_sizes
        self.strides = strides
        self.in_dim = in_dim
        self.out_dims = []

        """
        only normalize last dimension to keep
        1. Non-IID across subject or sample window
        2. non-stationary across temporal dimension
        3. heterogeneity across the channel dimension
        """
        self.norm_layers = nn.ModuleList()
        self.conv_layers = nn.ModuleList()
        out_dim = self.in_dim
        for i in range(self.n_layers):
            layer = nn.Conv1d(
                in_channels= 1 if i == 0 else out_channels,
                out_channels=out_channels,
                kernel_size=kernel_sizes[i],
                stride=strides[i],
                padding='valid'
            )
            self.conv_layers.append(layer)

            out_dim = math.floor((out_dim - kernel_sizes[i]) / self.strides[i] + 1)
            self.out_dims.append(out_dim)
            self.norm_layers.append(nn.LayerNorm(out_dim))

        self.linear = nn.Linear(self.out_channels, 1, bias=False)
        self.activation = nn.GELU()
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, x):
        # [batch_size, time_step, channel, patch_size]
        bs, t, ch, ps = x.shape
        # [batch_size * time_step * channel, 1, patch_size]
        out = x.reshape(bs * t * ch, 1, ps)

        for conv, norm in zip(self.conv_layers, self.norm_layers):
            out = conv(out)
            out = self.activation(out)
            out = norm(out)

        out = torch.transpose(out, 1, 2)
        # linear transform on out_channel dimension to only 1
        out = self.linear(out).squeeze(-1)

        # [batch_size, time_step, channel, out_dim]
        out = out.reshape(bs, t, ch, -1)
        out = self.activation(out)
        out = self.norm(out)
        return out

    def calc_out_dim(self):
        return self.out_dims[-1]

    def reception_field(self):
        receptive_field = 1
        for i in range(self.n_layers):
            s = 1 if i < 1 else math.prod(self.strides[:i])
            receptive_field += (self.kernel_sizes[i] - 1) * s
        return receptive_field

    def reset_parameters(self):
        for m in self.conv_layers:
            m.reset_parameters()
        for m in self.norm_layers:
            m.reset_parameters()
        self.linear.reset_parameters()
        self.norm.reset_parameters()


class MultiScaleConv1DEmbed(nn.Module):
    def __init__(
        self,
        stack_args: BaseStackConvArgs,
        dim: int=512,
        patch_size: int=256,
        *args, **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.dim = dim
        self.patch_size = patch_size

        self.stack_out_channels: list[int] = stack_args.stack_out_channels
        self.stack_kernel_size: list[list[int]] = stack_args.stack_kernel_size
        self.stack_out_stride: list[list[int]] = stack_args.stack_stride
        assert (len(self.stack_out_channels) == len(self.stack_kernel_size) and
                len(self.stack_out_channels) == len(self.stack_out_stride))

        self.conv_stack_layers = nn.ModuleList([
            StackConv1D(
                out_channels=self.stack_out_channels[i],
                kernel_sizes=self.stack_kernel_size[i],
                strides=self.stack_out_stride[i],
                in_dim=self.patch_size,
            )
            for i in range(len(self.stack_out_channels))
        ])

        in_feature_cnt = 0
        for conv in self.conv_stack_layers:
            in_feature_cnt += conv.calc_out_dim()

        self.linear = nn.Linear(in_features=in_feature_cnt, out_features=dim, bias=False)
        self.activation = nn.GELU()
        self.norm = nn.LayerNorm(self.dim)

    def forward(self, x):
        # [batch_size, time_step, channel, patch_size]
        features = []
        for conv in self.conv_stack_layers:
            feature = conv(x)
            features.append(feature)
        out = torch.cat(features, dim=-1)

        # [batch_size, time_step, channel, dim]
        out = self.linear(out)
        out = self.activation(out)
        out = self.norm(out)
        return out

    def reset_parameters(self):
        for m in self.conv_stack_layers:
            m.reset_parameters()
        self.linear.reset_parameters()
        self.norm.reset_parameters()


class STFTEmbed(nn.Module):
    def __init__(
            self,
            dim: int=128,
            patch_size: int=256,
            win_len: int=160,
            hop_len: int=64,
            fmax: float=100.0,
            f_hidden: int=16,
            *args, 
            **kwargs
        ):
        super().__init__(*args, **kwargs)
        self.dim = dim
        self.patch_size = patch_size
        self.win_len = win_len
        self.hop_len = hop_len
        self.fmax = fmax
        self.f_hidden = f_hidden

        freqs = torch.fft.rfftfreq(self.win_len, d=1.0 / self.patch_size)
        keep = (freqs <= self.fmax)
        self.n_freq = int(keep.sum().item())
        self.n_frame = (self.patch_size // self.hop_len) + 1

        self.register_buffer('freq_keep', keep, persistent=False)
        self.register_buffer('hann_window', torch.hann_window(self.win_len), persistent=False)

        self.proj_f = nn.Linear(self.n_freq, self.f_hidden, bias=False)
        self.norm_f = RMSNorm(self.f_hidden)
        self.proj_out = nn.Linear(in_features=self.f_hidden * self.n_frame, out_features=self.dim, bias=False)
        self.norm_out = RMSNorm(self.dim)
        self.activation = nn.GELU()

    def forward(self, x: torch.Tensor):
        # x [batch_size, time_step, channel, patch_size]
        batch_size, time_step, n_channel, _ = x.shape
        x = x.reshape(-1, self.patch_size)

        f = torch.stft(
            x,
            n_fft=self.win_len,
            hop_length=self.hop_len,
            win_length=self.win_len,
            window=self.hann_window,
            return_complex=True,
            center=True,
            pad_mode="reflect",
            normalized=True
        )

        # [batch_size * time_step * channel, freq, frame]
        f = f[:, self.freq_keep, :]
        mag = f.abs().pow(2)
        mag = torch.log1p(mag)

        freq, frame = mag.shape[1], mag.shape[2]
        mag = mag.reshape(batch_size, time_step, n_channel, freq, frame)
        # mag_mean [batch_size, time_step, channel, freq]
        mag_mean = mag.mean(dim=-1, keepdim=False)
        # mag [batch_size, time_step, channel, frame, freq]
        mag = mag.transpose(-2, -1)

        mag_f = self.proj_f(mag)
        mag_f = self.activation(mag_f)
        mag_f = self.norm_f(mag_f)

        mag_emb = mag_f.reshape(batch_size, time_step, n_channel, -1)
        out = self.proj_out(mag_emb)
        out = self.activation(out)
        out = self.norm_out(out)
        return out, mag_mean

    def reset_parameters(self):
        self.proj_f.reset_parameters()
        self.norm_f.reset_parameters()
        self.proj_out.reset_parameters()
        self.norm_out.reset_parameters()


class FFTEmbed(nn.Module):
    def __init__(
            self,
            dim: int=128,
            patch_size: int=256,
            *args, **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.dim = dim
        self.patch_size = patch_size
        self.n_freq = self.patch_size // 2

        # PERF_OPT:
        # Cache Hann window + energy as buffers.
        # Creating `torch.hann_window(...).to(device)` each forward is a sync point + allocation.
        hann_window = torch.hann_window(self.patch_size).view(1, 1, 1, -1)
        self.register_buffer('hann_window', hann_window, persistent=False)
        self.register_buffer('hann_energy', torch.sum(hann_window.view(-1) ** 2), persistent=False)

        self.linear = nn.Linear(in_features=self.n_freq, out_features=self.dim, bias=False)
        self.activation = nn.GELU()
        self.norm = nn.LayerNorm(self.dim)

    def forward(self, x: torch.Tensor):
        # x [batch_size, time_step, channel, patch_size]
        # PERF_OPT: use cached window (already on correct device after module.to()).
        x_wnd = x * self.hann_window

        # fft and psd calc
        spec = torch.fft.rfft(x_wnd, dim=-1)
        psd = torch.abs(spec) ** 2

        # spectral normalization
        # psd [batch_size, time_step, channel, nyquist_freq]
        # prevent zero to transform psd to log scale
        psd = (psd / self.hann_energy)[..., 1:self.n_freq + 1]
        psd = psd.clamp_min(1e-8)
        psd = torch.log10(psd).to(dtype=x.dtype)

        out = self.linear(psd)
        out = self.activation(out)
        out = self.norm(out)
        return out, psd

    def reset_parameters(self):
        self.linear.reset_parameters()
        self.norm.reset_parameters()


class MicroFrameProjector(nn.Module):
    def __init__(
            self,
            out_dim: int,
            inter_ch: int=16,
            frame_size: int=32,
            kernel_size: int=9,
            stride: int=2,
            padding: int=4,
            *args, **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.out_dim = out_dim
        self.inter_channels = inter_ch
        self.frame_size = frame_size

        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.conv_len = (self.frame_size - self.kernel_size + 2 * self.padding) // self.stride + 1
        self.flatten_dim = self.inter_channels * self.conv_len

        self.conv = nn.Conv1d(
            in_channels=1,
            out_channels=inter_ch,
            kernel_size=self.kernel_size,
            stride=self.stride,
            padding=self.padding,
            bias=False,
        )

        self.norm1 = RMSNorm(self.flatten_dim)
        self.activation = nn.GELU()
        self.fc = nn.Linear(self.flatten_dim, self.out_dim, bias=False)
        self.norm2 = RMSNorm(self.out_dim)

    def forward(self, x: torch.Tensor):
        # x [batch_size * time_steps * n_frame * channel, 1, frame_size]
        x = x.unsqueeze(dim=1)
        # x [batch_size * time_steps * n_frame * channel, inter_channels, conv_len]
        x = self.conv(x)
        x = torch.flatten(x, start_dim=1)
        x = self.fc(self.activation(self.norm1(x)))
        x = self.norm2(x)
        # x [batch_size * time_steps * n_frame * channel, out_dim]
        return x

    def reset_parameters(self):
        self.conv.reset_parameters()
        self.norm1.reset_parameters()
        self.fc.reset_parameters()
        self.norm2.reset_parameters()


class HybridGraphNodeEncoder(nn.Module):
    def __init__(self, hidden_dim: int, top_k: int=8, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.top_k = top_k
        self.hidden_dim = hidden_dim
        self.node_dim = self.top_k + 4

        self.proj_in = nn.Linear(self.node_dim, self.hidden_dim)
        self.norm = RMSNorm(self.hidden_dim)
        self.activation = nn.GELU()
        self.proj_out = nn.Linear(self.hidden_dim, 1)

    def forward(self, x: Tensor):
        # x [..., channel, channel]
        stat_mean = x.mean(dim=-1, keepdim=True)
        stat_std = x.std(dim=-1, keepdim=True)
        stat_max, _ = x.max(dim=-1, keepdim=True)
        stat_norm = x.norm(dim=-1, keepdim=True)

        # PERF_OPT:
        # We only need the largest top-k values; full sort is O(C log C) and allocates a full sorted tensor.
        # `topk` is typically faster (O(C*k)) and avoids sorting the tail.
        cur_ch = x.shape[-1]
        if cur_ch >= self.top_k:
            x_top, _ = torch.topk(x, k=self.top_k, dim=-1, largest=True, sorted=True)
        else:
            x_top, _ = torch.topk(x, k=cur_ch, dim=-1, largest=True, sorted=True)
            x_top = nn.functional.pad(x_top, (0, self.top_k - cur_ch))

        # x [..., channel, top_k + 4]
        node_feat = torch.cat([stat_mean, stat_std, stat_max, stat_norm, x_top], dim=-1)

        node_feat = self.proj_in(node_feat)
        node_feat = self.norm(node_feat)
        node_feat = self.activation(node_feat)
        node_bias = self.proj_out(node_feat).squeeze(-1)

        # x [..., channel]
        return node_bias

    def reset_parameters(self):
        self.proj_in.reset_parameters()
        self.proj_out.reset_parameters()
        self.norm.reset_parameters()


class ShortTimeChannelCorrelation(nn.Module):
    def __init__(
            self,
            cfg: FormerModelArgs,
            *args, **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.cfg = cfg
        self.use_dataset_adapter = cfg.use_dataset_adapter
        self.patch_size = cfg.patch_size
        self.n_frame = cfg.n_frame_st_corr
        assert self.patch_size % self.n_frame == 0

        self.frame_size = self.patch_size // self.n_frame
        self.max_frame_diff = cfg.max_frame_diff_st_corr
        self.n_query_groups = cfg.n_query_dynamic_groups

        rows = torch.arange(self.n_frame).view(-1, 1)
        cols = torch.arange(self.n_frame).view(1, -1)
        # |i - j| <= max_frame_diff
        delta = (rows - cols)
        mask = (delta >= 0) & (delta <= self.max_frame_diff)
        idx_i, idx_j = torch.where(mask)
        self.register_buffer('diag_idx_i', idx_i)
        self.register_buffer('diag_idx_j', idx_j)
        self.num_raw_groups = idx_i.shape[0]

        self.ds_adapters = nn.ModuleDict()
        self.frame_projector = MicroFrameProjector(
            out_dim=cfg.frame_proj_dim,
            inter_ch=cfg.frame_proj_inter_ch,
            frame_size=self.frame_size,
            kernel_size=cfg.frame_proj_kernel_size,
            stride=cfg.frame_proj_stride,
            padding=cfg.frame_proj_padding,
        )
        self.graph_aggregator = HybridGraphNodeEncoder(
            hidden_dim=cfg.node_hidden_dim,
            top_k=cfg.node_top_k,
        )

        self.hidden_dim = cfg.frame_proj_dim
        self.corr_dim = self.hidden_dim // 2
        self.w_q = nn.Linear(self.hidden_dim, self.corr_dim, bias=False)
        self.w_k = nn.Linear(self.hidden_dim, self.corr_dim, bias=False)


        # self.group_linear = nn.Linear(self.num_raw_groups, self.n_query_groups, bias=False)

    def forward(self, x: Tensor, ds_name: str = "") -> Tensor:
        """Forward with optional dataset-conditioned adapter.
        
        Args:
            x: Input tensor [batch_size, time_step, channel, patch_size]
            ds_name: Dataset name for adapter selection (empty string = no adapter)
            
        Returns:
            bias: [batch, time, n_query_groups, channel]
        """
        # [batch_size, time_step, channel, (patch_size -> n_frame, frame_size)]
        x = x.view(x.shape[0], x.shape[1], x.shape[2], self.n_frame, self.frame_size)
        x = x.transpose(2, 3)

        # [batch_size, time_steps, n_frame, channel, frame_size]
        b, t, _, c, _ = x.shape
        x_flat = x.reshape(-1, self.frame_size)
        # emb [batch_size * time_steps * n_frame * channel, hidden_dim]
        emb = self.frame_projector(x_flat)
        emb = emb.view(b, t, self.n_frame, c, self.hidden_dim)

        # Apply dataset-specific adapter with residual connection if available
        if self.use_dataset_adapter and ds_name and ds_name in self.ds_adapters:
            adapter = self.ds_adapters[ds_name]
            emb = emb + adapter(emb)

        # [batch_size, time_steps, n_frame, channel, corr_dim]
        q = self.w_q(emb)
        k = self.w_k(emb)

        # PERF_OPT:
        # Prefer index_select over advanced indexing for a single indexed dimension.
        # It is typically a bit leaner in dispatch and avoids some advanced-indexing overhead.
        q_sel = q.index_select(dim=2, index=self.diag_idx_i.clone())
        k_sel = k.index_select(dim=2, index=self.diag_idx_j.clone())

        # noinspection SpellCheckingInspection
        # diagonals [batch, time, groups, channel, channel]
        diagonals = torch.einsum("btgcd,btgmd->btgcm", q_sel, k_sel) / math.sqrt(self.corr_dim)
        # scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.corr_dim)
        # scores = scores.view(b, t, self.n_frame, c, self.n_frame, c)
        # scores = scores.transpose(3, 4)

        # diagonals = self.extract_diag_frames(scores)
        # bias [batch, time, groups, channel]
        bias = self.graph_aggregator(diagonals)

        # bias = bias.transpose(2, 3)
        # bias = self.group_linear(bias)
        # bias = bias.transpose(2, 3)
        # bias [batch, time, n_query_groups, channel]
        return bias

    # def extract_diag_frames(self, x: Tensor):
    #     """
    #     x: [batch, time, n_frame, n_frame, channel, channel]
    #     returns: [batch, time, groups, channel, channel]
    #     """
    #     # [batch, time, groups, channel, channel]
    #     out = x[:, :, self.diag_idx_i, self.diag_idx_j, :, :]
    #
    #     return out

    def register_dataset_adapters(self, dataset_names: list[str]):
        """Register dataset-conditioned adapters for multi-dataset training.

        This should be called during finetune model initialization to enable
        dataset-specific projections in the st_corr module.

        Args:
            dataset_names: List of dataset names (e.g., ['tuab', 'bcic2a'])
        """
        if not self.use_dataset_adapter:
            return
        for ds_name in dataset_names:
            self.ds_adapters.add_module(
                ds_name,
                nn.Sequential(
                    nn.Linear(self.hidden_dim, self.hidden_dim),
                    nn.RMSNorm(self.hidden_dim),
                    nn.GELU(),
            ))

    def reset_parameters(self):
        self.frame_projector.reset_parameters()
        self.graph_aggregator.reset_parameters()
        self.w_q.reset_parameters()
        self.w_k.reset_parameters()
        # self.group_linear.reset_parameters()

        # Initialize adapters close to identity
        for adapter in self.ds_adapters.values():
            nn.init.kaiming_normal_(adapter[0].weight)
            nn.init.zeros_(adapter[0].bias)


class GumbelQuerySelector(nn.Module):
    """Gumbel-Softmax based dynamic query group selector.
    
    This module selects top-k query groups from the dynamic queries using
    Gumbel-Softmax for differentiable hard selection during finetuning.
    
    The selection is performed at sample level (per batch item).
    Temperature is controlled externally and should decay during training.
    
    Args:
        n_query_groups: Number of dynamic query groups (input)
        top_k: Number of groups to select
        dim: Query dimension
    """
    
    def __init__(
            self,
            n_query_groups: int,
            top_k: int,
            dim: int,
            *args, **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.n_query_groups = n_query_groups
        self.top_k = min(top_k, n_query_groups)
        self.dim = dim
        
        # Scoring network: takes query group statistics and outputs selection scores
        self.score_net = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.GELU(),
            nn.Linear(dim // 2, 1),
        )
        
        # Current temperature (set externally by trainer)
        self.register_buffer('temperature', torch.tensor(1.0))
    
    def set_temperature(self, temp: float):
        """Set the Gumbel-Softmax temperature."""
        self.temperature.fill_(temp)
    
    def forward(
            self,
            dynamic_queries: Tensor,
            dynamic_mask: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """
        Select top-k query groups using Gumbel-Softmax.
        
        Args:
            dynamic_queries: [b*t, n_groups, dim] dynamic query embeddings
            dynamic_mask: [b*t, n_groups, channel] attention mask from st_corr
            
        Returns:
            selected_queries: [b*t, top_k, dim] selected query embeddings
            selected_mask: [b*t, top_k, channel] corresponding attention masks
            selection_weights: [b*t, n_groups] soft selection weights (for regularization)
        """
        bt, n_groups, d = dynamic_queries.shape
        c = dynamic_mask.shape[-1]
        
        # Compute selection scores from query content
        # [b*t, n_groups, d] -> [b*t, n_groups]
        scores = self.score_net(dynamic_queries).squeeze(-1)
        
        # Also incorporate mask information (query-channel relevance)
        # Use mean absolute mask value as relevance signal
        mask_relevance = dynamic_mask.abs().mean(dim=-1)  # [b*t, n_groups]
        scores = scores + mask_relevance
        
        # Gumbel-Softmax for differentiable top-k selection
        if self.training:
            # Sample from Gumbel distribution
            u = torch.rand_like(scores, dtype=torch.float32)
            u = u.clamp_(min=1e-6, max=1.0 - 1e-6)
            gumbel_noise = -torch.log(-torch.log(u))
            gumbel_noise = gumbel_noise.to(dtype=scores.dtype)
            noisy_scores = (scores + gumbel_noise) / self.temperature.clamp(min=0.01)
        else:
            noisy_scores = scores
        
        # Get soft weights via softmax
        soft_weights = torch.softmax(noisy_scores, dim=-1)  # [b*t, n_groups]
        
        # Select top-k indices
        _, top_indices = torch.topk(noisy_scores, k=self.top_k, dim=-1)  # [b*t, top_k]
        
        # Gather selected queries and masks
        # [b*t, top_k, dim]
        selected_queries = torch.gather(
            dynamic_queries, dim=1,
            index=top_indices.unsqueeze(-1).expand(-1, -1, d)
        )
        # [b*t, top_k, channel]
        selected_mask = torch.gather(
            dynamic_mask, dim=1,
            index=top_indices.unsqueeze(-1).expand(-1, -1, c)
        )
        
        # During training, apply soft weights for gradient flow
        if self.training:
            # Gather soft weights for selected indices
            selected_weights = torch.gather(soft_weights, dim=1, index=top_indices)  # [b*t, top_k]
            # Normalize to sum to 1
            selected_weights = selected_weights / selected_weights.sum(dim=-1, keepdim=True).clamp(min=1e-8)
            # Apply as scaling factor (with straight-through estimator style)
            scale = selected_weights.unsqueeze(-1)  # [b*t, top_k, 1]
            selected_queries = selected_queries * scale
            selected_mask = selected_mask * scale
        
        return selected_queries, selected_mask, soft_weights
    
    def reset_parameters(self):
        for m in self.score_net:
            if hasattr(m, 'reset_parameters'):
                m.reset_parameters()


class Patchify(nn.Module):
    def __init__(self, cfg: BaseModelArgs, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.patch_size = cfg.patch_size
        self.eps = cfg.norm_eps
        self.z_score = ZScoreNorm(dim_bound=(2, 3), eps=cfg.norm_eps)

    def patch(self, x):
        # [batch_size, channel, samples]
        out = x.reshape(x.shape[0], x.shape[1], -1, self.patch_size)
        # [batch_size, time_step, channel, patch_size]
        out = out.transpose(1, 2)

        return out

    def forward(self, x: Tensor):
        # [batch_size, channel, samples]
        # do z-score norm along time series dimension
        x_norm = self.z_score(x)
        # [batch_size, time_step, channel, patch_size]
        x_patch = self.patch(x_norm)

        return x_patch

    def reset_parameters(self):
        pass


class PatchingEmbed(nn.Module):
    def __init__(self, cfg: BaseModelArgs, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.dim = cfg.dim
        self.dim_t = cfg.dim_temporal
        self.dim_f = cfg.dim_fft
        self.patch_size = cfg.patch_size

        self.t_embed_type = cfg.t_embed
        self.f_embed_type = cfg.f_embed

        if cfg.f_embed != SpectralType.NO:
            assert self.dim == self.dim_t + self.dim_f

        self.stack_args = cfg.stack_args
        self.conv_kernel_size = cfg.patch_kernel_size
        self.conv_patch_stride = cfg.patch_stride

        self.n_freq = 0
        self.f_embed_fmax = cfg.f_embed_fmax
        self.stft_win_len = cfg.stft_win_len
        self.stft_hop_len = cfg.stft_hop_len
        self.stft_f_hidden = cfg.stft_f_hidden

        if self.t_embed_type == TemporalConvType.MULTISCALE:
            self.temporal_embed = MultiScaleConv1DEmbed(
                self.stack_args,
                self.dim_t,
                self.patch_size,
                *args, **kwargs
            )
        else:
            raise NotImplementedError

        if self.f_embed_type == SpectralType.STFT:
            self.fft_embed = STFTEmbed(
                self.dim_f,
                self.patch_size,
                win_len=self.stft_win_len,
                hop_len=self.stft_hop_len,
                fmax=self.f_embed_fmax,
                f_hidden=self.stft_f_hidden,
            )
        elif self.f_embed_type == SpectralType.FFT:
            self.fft_embed = FFTEmbed(
                self.dim_f,
                self.patch_size,
                *args, **kwargs
            )

        if self.f_embed_type != SpectralType.NO:
            self.norm = nn.LayerNorm(self.dim)
            self.psd_z_score_norm = ZScoreNorm(dim_bound=(3, 4), eps=cfg.norm_eps)
            self.n_freq = self.fft_embed.n_freq


    def forward(self, x: torch.Tensor):
        # [batch_size, time_step, channel, patch_size]

        # out_temporal and out_spectral are normalized in respective embed module
        # ref patch and psd should not be normalized once more
        out_temporal = self.temporal_embed(x)

        if self.f_embed_type != SpectralType.NO:
            out_spectral, freq = self.fft_embed(x)
            out = torch.concat([out_temporal, out_spectral], dim=-1)
            out = self.norm(out)

            freq = self.psd_z_score_norm(freq)
            # PERF_OPT:
            # `torch.concat` already allocates a new tensor; `.clone()` was a redundant second copy.
            # We only need to stop gradients flowing into the reconstruction target.
            ref = torch.concat([x, freq], dim=-1).detach()
        else:
            out = out_temporal
            # PERF_OPT: avoid redundant copy; detach is enough for a loss target.
            ref = x.detach()

        # reference output for reconstruction loss computation
        # out [batch_size, time_step, channel, dim]
        # ref [batch_size, time_step, channel, patch_size + (n_freq)]
        return out, ref

    def reset_parameters(self):
        self.temporal_embed.reset_parameters()
        if self.f_embed_type != SpectralType.NO:
            self.norm.reset_parameters()
            self.fft_embed.reset_parameters()
