import gzip
import logging
from typing import Optional

import torch
from torch import nn, Tensor, IntTensor, autocast
from torch.nn import RMSNorm, ModuleDict

from common.type import EncoderTaskType, PriorType
from model.attention import CrossBlock, CrossAttention, FeedForward, SelfBlock, SelfAttention, MLP, \
    MixtureOfExperts
from model.conf import (
    FormerHeadArch,
    FormerHybridHeadType,
    FormerModelArgs,
    FormerRereferenceMode,
)
from model.embedding import ChannelPositionalEncoding, RotaryPositionalEncoding, PatchingEmbed, Patchify, \
    ShortTimeChannelCorrelation, GumbelQuerySelector
from model.prior import build_channel_prior_matrix
from model.rereference import apply_runtime_rereference

logger = logging.getLogger()


class Former(nn.Module):
    def __init__(self, cfg: FormerModelArgs, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.cfg = cfg

        self.dim = cfg.dim
        self.head_dim = cfg.head_dim
        self.fft_dim = cfg.dim_fft

        self.n_head = cfg.n_head
        self.n_kv_head = cfg.n_kv_head
        self.patch_size = cfg.patch_size

        self.max_rope_seq_len = cfg.max_rope_seq_len
        self.rope_theta = cfg.rope_theta

        self.mae_temporal_ratio = cfg.mae_temporal_ratio
        self.mae_channel_ratio = cfg.mae_channel_ratio

        self.attn_drop_rate = cfg.attn_dropout_rate
        self.ffn_drop_rate = cfg.ffn_dropout_rate
        self.ffn_multiple_of = cfg.multiple_of
        self.ffn_dim_multiplier = cfg.ffn_dim_multiplier
        self.moe_ffn_dim_multiplier = cfg.moe_ffn_dim_multiplier

        self.use_moe = cfg.use_moe
        self.moe_num_experts = cfg.moe_num_experts
        self.moe_num_experts_selected = cfg.moe_num_experts_selected
        self.moe_router_jitter_noise = cfg.moe_router_jitter_noise
        self.moe_aux_loss: Optional[Tensor] = None

        self.n_layer_channel_qformer = cfg.n_layer_channel_qformer
        self.n_layer_channel_tf = cfg.n_layer_channel_tf
        self.n_layer_temporal_tf = cfg.n_layer_temporal_tf
        self.n_layer_decoder = cfg.n_layer_decoder

        if self.cfg.tc_block_interleave:
            assert self.n_layer_channel_tf == self.n_layer_temporal_tf

        self.use_query_dynamic = cfg.use_query_dynamic
        self.n_query_channel_groups = cfg.n_query_channel_groups
        self.n_query_dynamic_groups = cfg.n_query_dynamic_groups

        self.drop_path_schedule = [
            x.item() for x in torch.linspace(
                0, cfg.max_drop_path_rate, self.n_layer_channel_tf + self.n_layer_temporal_tf
            )]

        self.ch_pos_enc = ChannelPositionalEncoding(self.dim)
        self.rope_pos_enc = RotaryPositionalEncoding(
            self.head_dim, self.rope_theta, self.max_rope_seq_len)
        self.max_n_channel = len(self.ch_pos_enc.electrode_set)
        self._reref_warning_cache: set[str] = set()
        self.moe_shared_expert_by_layer = self.cfg.get_moe_shared_expert_count_map()

        if (
            self.cfg.rereference.mode == FormerRereferenceMode.CHANNEL
            and self.cfg.rereference.reference_channel not in self.ch_pos_enc.electrode_set.electrode_dict
        ):
            raise ValueError(
                f"Unknown rereference channel: {self.cfg.rereference.reference_channel}"
            )

        # PERF_OPT:
        # Cache a reusable [0 ... max_n_channel-1] index tensor as a buffer.
        # This avoids per-forward `torch.arange(..., device=...)` allocations and syncs.
        self.register_buffer(
            'all_channel_ids',
            torch.arange(0, self.max_n_channel, dtype=torch.int64),
            persistent=False,
        )

        # static channel query and prior attention mask
        if self.cfg.prior_type != PriorType.NONE:
            prior_matrix = torch.tensor(
                build_channel_prior_matrix(
                    electrode_set=self.ch_pos_enc.electrode_set,
                    prior_type=self.cfg.prior_type,
                    grouping_mode=self.cfg.prior_grouping_mode,
                    seed=self.cfg.prior_grouping_seed,
                ),
                dtype=torch.bool,
            )
            ch_qformer_attn_mask = torch.zeros([self.n_query_channel_groups, self.max_n_channel], dtype=torch.float32)
            assert prior_matrix.shape == ch_qformer_attn_mask.shape

            self.register_buffer('ch_qformer_prior_matrix', prior_matrix.unsqueeze(0), persistent=False)
            ch_qformer_attn_mask[~prior_matrix] = self.cfg.prior_attn_bias
            self.register_buffer('ch_qformer_attn_mask', ch_qformer_attn_mask.unsqueeze(0), persistent=False)
            self.ch_qformer_attn_delta = nn.Parameter(torch.zeros_like(self.ch_qformer_attn_mask))

        self.qformer_queries = nn.Parameter(torch.randn(1, self.n_query_channel_groups, self.dim))

        # dynamic sub-second query
        if self.use_query_dynamic:
            self.dynamic_queries = nn.Parameter(torch.randn(1, self.n_query_dynamic_groups, self.dim))
            self.st_corr = ShortTimeChannelCorrelation(self.cfg)
        
        # Gumbel-Softmax query selection (finetune only, activated via enable_gumbel_selection)
        self.use_gumbel_selection = cfg.use_gumbel_query_selection
        self.gumbel_selector: Optional[GumbelQuerySelector] = None
        if self.use_query_dynamic and self.use_gumbel_selection:
            self.gumbel_selector = GumbelQuerySelector(
                n_query_groups=self.n_query_dynamic_groups,
                top_k=cfg.gumbel_top_k,
                dim=self.dim,
            )

        self.decoder_query = nn.Parameter(torch.randn(1, self.max_n_channel, self.dim))
        self.decoder_norm = RMSNorm(self.dim)

        self.patchify = Patchify(self.cfg)
        self.patch_embed = PatchingEmbed(self.cfg)

        def create_ffn_or_moe(layer_name: str):
            if self.use_moe:
                return MixtureOfExperts(
                    dim=self.dim,
                    hidden_dim=self.dim,
                    multiple_of=self.ffn_multiple_of,
                    ffn_dim_multiplier=self.moe_ffn_dim_multiplier,
                    dropout_rate=self.ffn_drop_rate,
                    num_experts=self.moe_num_experts,
                    num_experts_selected=self.moe_num_experts_selected,
                    num_shared_experts=self.moe_shared_expert_by_layer[layer_name],
                    router_jitter_noise=self.moe_router_jitter_noise,
                    use_bias_load_balance=self.cfg.moe_use_bias_load_balance,
                    bias_update_speed=self.cfg.moe_bias_update_speed,
                    eps=self.cfg.norm_eps,
                )
            else:
                return FeedForward(
                    dim=self.dim, hidden_dim=self.dim,
                    multiple_of=self.ffn_multiple_of,
                    ffn_dim_multiplier=self.ffn_dim_multiplier,
                    dropout_rate=self.ffn_drop_rate
                )

        self.channel_qformer = nn.ModuleList([
            CrossBlock(
                dim=self.dim,
                attn=CrossAttention(self.dim, self.head_dim, self.n_head, self.n_kv_head, self.attn_drop_rate),
                ffn=create_ffn_or_moe(f"channel_qformer.{i}.ffn"),
                drop_path_rate=0.0,
            ) for i in range(self.n_layer_channel_qformer)
        ])

        self.channel_transformer = nn.ModuleList([
            SelfBlock(
                dim=self.dim,
                attn=SelfAttention(self.dim, self.head_dim, self.n_head, self.n_kv_head, self.attn_drop_rate),
                ffn=create_ffn_or_moe(f"channel_transformer.{i}.ffn"),
                drop_path_rate=(
                    self.drop_path_schedule[1 + 2 * i]
                    if self.cfg.tc_block_interleave
                    else self.drop_path_schedule[i]
                )
            ) for i in range(self.n_layer_channel_tf)
        ])

        self.temporal_transformer = nn.ModuleList([
            SelfBlock(
                dim=self.dim,
                attn=SelfAttention(self.dim, self.head_dim, self.n_head, self.n_kv_head, self.attn_drop_rate),
                ffn=create_ffn_or_moe(f"temporal_transformer.{i}.ffn"),
                drop_path_rate=(
                    self.drop_path_schedule[2 * i]
                    if self.cfg.tc_block_interleave
                    else self.drop_path_schedule[i + self.n_layer_channel_tf])
            ) for i in range(self.n_layer_temporal_tf)
        ])

        self.anti_qformer = nn.ModuleList([
            CrossBlock(
                dim=self.dim,
                attn=CrossAttention(self.dim, self.head_dim, self.n_head, self.n_kv_head, self.attn_drop_rate),
                ffn=create_ffn_or_moe(f"anti_qformer.{i}.ffn"),
                drop_path_rate=0.0,
            ) for i in range(self.n_layer_decoder)
        ])

        self.recon_t = nn.Linear(self.dim, self.cfg.patch_size)
        self.recon_f = nn.Linear(self.dim, self.patch_embed.n_freq)

        # Visualization support
        self.t_sne = cfg.t_sne
        self.grad_cam = cfg.grad_cam
        self.grad_cam_activation = None
        self.moe_trace_enabled = False
        self.last_moe_trace: dict[str, dict[str, Tensor]] = {}


    def forward(self, x: Tensor, chs: IntTensor, task_type: EncoderTaskType, montage: str = ""):
        if self.moe_trace_enabled:
            self.last_moe_trace = {}
        x = self._apply_runtime_rereference(x, chs)
        # x_embed: [batch_size, time_step, channel, patch_size]
        x_patch = self.patchify(x)
        # x_embed: [batch_size, time_step, channel, dim]
        # ref: [batch_size, time_step, channel, patch_size + psd]
        x_embed, ref = self.patch_embed(x_patch)

        if task_type == EncoderTaskType.MAE_CH:
            recon, target, moe_loss = self._forward_channel_mae(x_patch, x_embed, chs, ref, montage=montage)
        elif task_type == EncoderTaskType.MAE_TP:
            recon, target, moe_loss = self._forward_temporal_mae(x_patch, x_embed, chs, ref, montage=montage)
        elif task_type == EncoderTaskType.GPT:
            recon, target, moe_loss = self._forward_gpt(x_patch, x_embed, chs, ref, montage=montage)
        else:
            return self._forward_cls(x_patch, x_embed, chs, ref, montage=montage)

        return recon, target, moe_loss

    def _apply_runtime_rereference(self, x: Tensor, chs: IntTensor) -> Tensor:
        x_reref, stats = apply_runtime_rereference(
            x=x,
            chs=chs,
            cfg=self.cfg.rereference,
            electrode_set=self.ch_pos_enc.electrode_set,
            pos_bank=self.ch_pos_enc.pos_bank,
        )

        if stats["missing_reference"] > 0:
            cache_key = (
                f"{self.cfg.rereference.mode.value}:"
                f"{self.cfg.rereference.reference_channel}:"
                f"{self.cfg.rereference.missing_reference_policy.value}"
            )
            if cache_key not in self._reref_warning_cache:
                logger.warning(
                    "Former runtime rereference missing %s on %d samples; policy=%s",
                    self.cfg.rereference.reference_channel,
                    stats["missing_reference"],
                    self.cfg.rereference.missing_reference_policy.value,
                )
                self._reref_warning_cache.add(cache_key)

        return x_reref

    def get_prior_bias_components(self, chs: Optional[IntTensor] = None) -> tuple[Tensor, Tensor, Tensor]:
        if self.cfg.prior_type == PriorType.NONE:
            raise ValueError("Prior bias is disabled when prior_type=NONE")

        base_mask = self.ch_qformer_attn_mask
        delta = torch.clamp(self.ch_qformer_attn_delta, max=-self.cfg.prior_attn_bias)
        effective = base_mask + delta

        if chs is not None:
            return base_mask[:, :, chs], delta[:, :, chs], effective[:, :, chs]
        return base_mask, delta, effective

    def enable_moe_trace(self) -> None:
        self.moe_trace_enabled = True
        self.last_moe_trace = {}
        for module in self.modules():
            if isinstance(module, MixtureOfExperts):
                module.enable_trace()

    def disable_moe_trace(self) -> None:
        self.moe_trace_enabled = False
        self.last_moe_trace = {}
        for module in self.modules():
            if isinstance(module, MixtureOfExperts):
                module.disable_trace()

    def _capture_moe_trace(
        self,
        trace_key: str,
        moe_module: FeedForward | MixtureOfExperts | None,
        batch_size: int,
        group_count: int,
    ) -> None:
        if not self.moe_trace_enabled or not isinstance(moe_module, MixtureOfExperts):
            return

        trace = moe_module.last_trace
        if trace is None:
            return

        self.last_moe_trace[trace_key] = {
            "sample_usage": trace["sample_usage"].reshape(batch_size, group_count, -1).mean(dim=1),
            "sample_top1": trace["sample_top1"].reshape(batch_size, group_count, -1).mean(dim=1),
            "sample_router_probs": trace["sample_router_probs"].reshape(batch_size, group_count, -1).mean(dim=1),
            "expert_bias": trace["expert_bias"],
        }

    @staticmethod
    def _get_traceable_ffn(module: nn.Module) -> FeedForward | MixtureOfExperts | None:
        if hasattr(module, "ffn"):
            return getattr(module, "ffn")
        wrapped = getattr(module, "module", None)
        if wrapped is not None and hasattr(wrapped, "ffn"):
            return getattr(wrapped, "ffn")
        return None

    def _forward_feature(
        self,
        x_patch: Tensor,
        h: Tensor,
        chs: IntTensor,
        is_causal: bool = False,
        montage: str = "",
        skip_last_tc_blocks: bool = False,
    ):
        moe_aux_loss_list: list[Tensor] = []
        b, t, c, d = h.shape
        chs_sample = chs[0]

        # Store original channel activation for grad-cam (before channel_qformer)
        if self.grad_cam and self.cfg.grad_cam_target == 'channel':
            self.grad_cam_activation = h  # [b, t, c, d] - original channels

        h_reshaped = h.reshape(b * t, c, d)

        queries_static = self.qformer_queries.expand(b * t, -1, -1)
        
        # Dynamic query handling with optional Gumbel selection
        if self.use_query_dynamic:
            queries_dynamic = self.dynamic_queries.expand(b * t, -1, -1)
            
            # Compute st_corr mask (with optional dataset adapter)
            ds_name = montage.split('/')[0] if montage else ""
            attn_mask_dynamic = self.st_corr(x_patch, ds_name=ds_name).view(-1, self.n_query_dynamic_groups, c)
            
            # Apply Gumbel-Softmax selection if active (finetune mode)
            if self.use_gumbel_selection and self.gumbel_selector is not None:
                # Select top-k query groups
                selected_queries, selected_mask, _ = self.gumbel_selector(
                    queries_dynamic, attn_mask_dynamic
                )
                # Use selected queries and masks
                queries = torch.cat([queries_static, selected_queries], dim=1)
            else:
                queries = torch.cat([queries_static, queries_dynamic], dim=1)
        else:
            queries = queries_static
            attn_mask_dynamic = None

        # PERF_OPT:
        # Attention masks are invariant across channel_qformer layers.
        # Previously they were recomputed inside the layer loop, including a costly `st_corr(x_patch)`.
        # Hoist them out to avoid repeated work.
        attn_mask: Optional[Tensor] = None
        if self.cfg.prior_type != PriorType.NONE:
            attn_mask_static = (
                self.ch_qformer_attn_mask[:, :, chs_sample]
                + torch.clamp(self.ch_qformer_attn_delta[:, :, chs_sample], max=-self.cfg.prior_attn_bias)
            )  # [1, q, c]

            if self.use_query_dynamic:
                attn_mask_static_expanded = attn_mask_static.expand(b * t, -1, -1)
                
                if self.use_gumbel_selection and self.gumbel_selector is not None:
                    # Use the already selected mask from Gumbel selector
                    # noinspection PyUnboundLocalVariable
                    attn_mask = torch.cat([attn_mask_static_expanded, selected_mask], dim=1)
                else:
                    attn_mask = torch.cat([attn_mask_static_expanded, attn_mask_dynamic], dim=1)
                
                # SDPA expects [b*t, n_head, q, c] when providing per-head bias.
                attn_mask = attn_mask.unsqueeze(1).expand(-1, self.n_head, -1, -1)
            else:
                attn_mask = attn_mask_static

        # Channel Tokenizer
        for layer_idx, layer in enumerate(self.channel_qformer):
            if self.cfg.prior_type != PriorType.NONE:
                queries, moe_loss = layer(q=queries, kv=h_reshaped, mask=attn_mask)
            else:
                queries, moe_loss = layer(q=queries, kv=h_reshaped)

            self._capture_moe_trace(
                f"channel_qformer.{layer_idx}.ffn",
                self._get_traceable_ffn(layer),
                batch_size=b,
                group_count=t,
            )

            if moe_loss is not None:
                moe_aux_loss_list.append(moe_loss)

        # [b * t, q + g, d]
        latent: Tensor = queries
        n_queries = latent.shape[1]

        # Temporal-channel block interleave
        if self.cfg.tc_block_interleave:
            # PERF_OPT:
            # RoPE cache depends only on (device, head_dim, seq_len=t). It does NOT depend on latent values.
            # Previously this was recomputed for every interleaved temporal block.
            tc_pairs = list(zip(self.temporal_transformer, self.channel_transformer))
            if skip_last_tc_blocks and len(tc_pairs) > 0:
                tc_pairs = tc_pairs[:-1]

            rope_emb = self.rope_pos_enc(latent, seq_len=t) if len(tc_pairs) > 0 else None
            for layer_idx, (tp_block, ch_block) in enumerate(tc_pairs):
                # Temporal block with RoPE: [b * t, q, d] -> [b * q, t, d]
                latent = latent.reshape(b, t, n_queries, d).transpose(1, 2).reshape(b * n_queries, t, d)
                latent, moe_loss = tp_block(x=latent, rope=rope_emb, is_causal=is_causal)
                self._capture_moe_trace(
                    f"temporal_transformer.{layer_idx}.ffn",
                    self._get_traceable_ffn(tp_block),
                    batch_size=b,
                    group_count=n_queries,
                )
                if moe_loss is not None:
                    moe_aux_loss_list.append(moe_loss)

                # Channel block: [b * q, t, d] -> [b * t, q, d]
                latent = latent.reshape(b, n_queries, t, d).transpose(1, 2).reshape(b * t, n_queries, d)
                latent, moe_loss = ch_block(x=latent)
                self._capture_moe_trace(
                    f"channel_transformer.{layer_idx}.ffn",
                    self._get_traceable_ffn(ch_block),
                    batch_size=b,
                    group_count=t,
                )
                if moe_loss is not None:
                    moe_aux_loss_list.append(moe_loss)

            # [b, t, q, d]
            context = latent.reshape(b, t, n_queries, d)
        # channel transformer first
        else:
            # Channel Transformer
            for layer_idx, layer in enumerate(self.channel_transformer):
                latent, moe_loss = layer(x=latent)
                self._capture_moe_trace(
                    f"channel_transformer.{layer_idx}.ffn",
                    self._get_traceable_ffn(layer),
                    batch_size=b,
                    group_count=t,
                )
                if moe_loss is not None:
                    moe_aux_loss_list.append(moe_loss)

            # [b * t, q, d] -> [b * q, t, d]
            latent = latent.reshape(b, t, n_queries, d).transpose(1, 2).reshape(b * n_queries, t, d)
            rope_emb = self.rope_pos_enc(latent, seq_len=t)

            for layer_idx, layer in enumerate(self.temporal_transformer):
                latent, moe_loss = layer(x=latent, rope=rope_emb, is_causal=is_causal)
                self._capture_moe_trace(
                    f"temporal_transformer.{layer_idx}.ffn",
                    self._get_traceable_ffn(layer),
                    batch_size=b,
                    group_count=n_queries,
                )
                if moe_loss is not None:
                    moe_aux_loss_list.append(moe_loss)

            # [b, t, q, d]
            context = latent.reshape(b, n_queries, t, d).transpose(1, 2).reshape(b, t, n_queries, d)

        if self.grad_cam and self.cfg.grad_cam_target == 'temporal':
            # noinspection PyUnboundLocalVariable
            self.grad_cam_activation = context

        context = self.decoder_norm(context)

        # [b * t, max_n_channel, d]
        dec_q = self.decoder_query.unsqueeze(1).expand(b, t, -1, -1).view(b * t, -1, d)

        # PERF_OPT:
        # Avoid per-forward `torch.arange(..., device=...)`. Use cached ids and rely on module/device move.
        # Also avoid the previous 1D-index + unsqueeze shape hack by passing [1, n_channel] directly.
        ch_pos = self.ch_pos_enc(self.all_channel_ids.unsqueeze(0), out_dtype=dec_q.dtype)

        dec_q = dec_q + ch_pos
        context = context.reshape(b * t, n_queries, d)

        for layer_idx, layer in enumerate(self.anti_qformer):
            dec_q, moe_loss = layer(
                q=dec_q,
                kv=context,
            )
            self._capture_moe_trace(
                f"anti_qformer.{layer_idx}.ffn",
                self._get_traceable_ffn(layer),
                batch_size=b,
                group_count=t,
            )
            if moe_loss is not None:
                moe_aux_loss_list.append(moe_loss)

        # [b, t, c, d]
        recon_feat = dec_q.view(b, t, self.max_n_channel, d)[:, :, chs_sample, :]
        recon_t = self.recon_t(recon_feat)  # -> [b, t, c, dim_temporal]
        recon_f = self.recon_f(recon_feat)  # -> [b, t, c, dim_fft]
        reconstruction = torch.cat([recon_t, recon_f], dim=-1)

        context = context.reshape(b, t, n_queries, d)
        moe_aux_loss = torch.stack(moe_aux_loss_list, dim=-1).mean() if len(moe_aux_loss_list) > 0 else None
        return reconstruction, context, moe_aux_loss

    def _forward_channel_mae(self, x_patch: Tensor, x_embed: Tensor, chs: IntTensor, ref: Tensor, montage: str = ""):
        b, t, c, d = x_embed.shape

        # generate visible and masked index
        num_masked = int(c * self.mae_channel_ratio)

        # [b, c_vis]
        noise = torch.rand(b, c, device=x_embed.device)
        ids_shuffle = torch.argsort(noise, dim=1)
        masked_indices = ids_shuffle[:, :num_masked].unsqueeze(1).unsqueeze(-1).expand(-1, t, -1, -1)
        h_masked_indices = masked_indices.expand(-1, -1, -1, d)
        x_masked_indices = masked_indices.expand(-1, -1, -1, self.patch_size)
        out_masked_indices = masked_indices.expand(-1, -1, -1, self.patch_size + self.patch_embed.n_freq)

        ch_pos = self.ch_pos_enc(chs, out_dtype=x_embed.dtype)
        ch_pos = ch_pos.unsqueeze(1).expand(-1, t, -1, -1)

        h = x_embed + ch_pos
        # PERF_OPT: `zeros_like(h)` already matches device/dtype; passing `device=` is redundant.
        h = torch.scatter(h, dim=2, index=h_masked_indices, src=torch.zeros_like(h))
        x_patch = torch.scatter(x_patch, dim=2, index=x_masked_indices,
                    src=torch.zeros_like(x_patch))

        reconstruction, _, moe_loss = self._forward_feature(x_patch, h, chs, montage=montage)

        reconstruction = torch.gather(reconstruction, dim=2, index=out_masked_indices)
        target = torch.gather(ref, dim=2, index=out_masked_indices)

        return reconstruction, target, moe_loss

    def _forward_temporal_mae(self, x_patch: Tensor, x_embed: Tensor, chs: IntTensor, ref: Tensor, montage: str = ""):
        b, t, c, d = x_embed.shape

        num_masked = int(t * self.mae_temporal_ratio)

        # [b, t_vis]
        noise = torch.rand(b, t, device=x_embed.device)
        ids_shuffle = torch.argsort(noise, dim=1)

        masked_indices = ids_shuffle[:, :num_masked].unsqueeze(-1).unsqueeze(-1).expand(-1, -1, c, -1)
        h_masked_indices = masked_indices.expand(-1, -1, -1, d)
        x_masked_indices = masked_indices.expand(-1, -1, -1, self.patch_size)
        out_masked_indices = masked_indices.expand(-1, -1, -1, self.patch_size + self.patch_embed.n_freq)

        ch_pos = self.ch_pos_enc(chs, out_dtype=x_embed.dtype)
        ch_pos = ch_pos.unsqueeze(1).expand(-1, t, -1, -1)

        h = x_embed + ch_pos
        # PERF_OPT: `zeros_like(h)` already matches device/dtype; passing `device=` is redundant.
        h = torch.scatter(h, dim=1, index=h_masked_indices, src=torch.zeros_like(h))
        x_patch = torch.scatter(x_patch, dim=1, index=x_masked_indices,
                    src=torch.zeros_like(x_patch))

        reconstruction, _, moe_loss = self._forward_feature(x_patch, h, chs, montage=montage)

        reconstruction = torch.gather(reconstruction, dim=1, index=out_masked_indices)
        target = torch.gather(ref, dim=1, index=out_masked_indices)

        return reconstruction, target, moe_loss

    def _forward_gpt(self, x_patch: Tensor, x_embed: Tensor, chs: IntTensor, ref: Tensor, montage: str = ""):
        b, t, c, d = x_embed.shape

        ch_pos = self.ch_pos_enc(chs, out_dtype=x_embed.dtype)
        ch_pos = ch_pos.unsqueeze(1).expand(-1, t, -1, -1)

        h = x_embed + ch_pos

        reconstruction, _, moe_loss = self._forward_feature(x_patch, h, chs, is_causal=True, montage=montage)

        reconstruction = reconstruction[:, :-1]
        target = ref[:, 1:]

        return reconstruction, target, moe_loss

    def _forward_cls(self, x_patch: Tensor, x_embed: Tensor, chs: IntTensor, ref: Tensor, montage: str = ""):
        b, t, c, d = x_embed.shape

        ch_pos = self.ch_pos_enc(chs, out_dtype=x_embed.dtype)
        ch_pos = ch_pos.unsqueeze(1).expand(-1, t, -1, -1)

        h = x_embed + ch_pos

        reconstruction, context, moe_loss = self._forward_feature(
            x_patch,
            h,
            chs,
            is_causal=False,
            montage=montage,
            skip_last_tc_blocks=(self.cfg.tc_block_interleave and self.cfg.cls_skip_last_tc_blocks),
        )
        target = ref

        return reconstruction, target, context, moe_loss

    def reset_parameters(self):
        self.decoder_norm.reset_parameters()

        self.ch_pos_enc.reset_parameters()
        self.rope_pos_enc.reset_parameters()

        self.patchify.reset_parameters()
        self.patch_embed.reset_parameters()

        for m in self.channel_qformer:
            m.reset_parameters(std_base=None)

        for m in self.channel_transformer:
            m.reset_parameters(std_base=None)

        for m in self.temporal_transformer:
            m.reset_parameters(std_base=None)

        for m in self.anti_qformer:
            m.reset_parameters(std_base=None)

        self.recon_t.reset_parameters()
        self.recon_f.reset_parameters()

        std = self.dim ** -0.5
        nn.init.trunc_normal_(self.qformer_queries, mean=0.0, std=std, a=-3 * std, b=3 * std)
        nn.init.trunc_normal_(self.decoder_query, mean=0.0, std=std, a=-3 * std, b=3 * std)
        nn.init.trunc_normal_(self.recon_t.weight, mean=0.0, std=std, a=-3 * std, b=3 * std)
        nn.init.trunc_normal_(self.recon_f.weight, mean=0.0, std=std, a=-3 * std, b=3 * std)

        if self.cfg.prior_type != PriorType.NONE:
            nn.init.trunc_normal_(self.ch_qformer_attn_delta, mean=0.0, std=std, a=-std, b=std)

        if self.use_query_dynamic:
            self.st_corr.reset_parameters()
            nn.init.trunc_normal_(self.dynamic_queries, mean=0.0, std=std, a=-3 * std, b=3 * std)
        
        if self.gumbel_selector is not None:
            self.gumbel_selector.reset_parameters()


class AvgMLPHead(nn.Module):
    def __init__(self, cfg: FormerModelArgs, n_class: Optional[int] = None):
        super().__init__()
        self.dim = cfg.dim
        self.eps = cfg.norm_eps
        self.out_dim = cfg.classifier_args.n_class if n_class is None else n_class
        self.mlp_hidden_dims = cfg.classifier_args.hidden_dims
        self.mlp_dropout_rate = cfg.classifier_args.mlp_dropout

        self.mlp = MLP(
            # in_dim=8 * 4 * 640,
            in_dim=self.dim,
            out_dim=self.out_dim,
            hidden_dims=self.mlp_hidden_dims,
            dropout=self.mlp_dropout_rate,
            eps=self.eps,
        )

        self.pool = nn.AdaptiveAvgPool1d(1)

        # Visualization support
        self.t_sne = cfg.t_sne

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        # [batch_size, time, channel, dim]
        b, _, _, d = x.shape
        x = x.reshape(b, -1, d).transpose(1, 2)

        out = self.pool(x)
        out = out.squeeze(-1)
        # out = x.reshape(b, -1)
        return self.mlp(out), out

    def reset_parameters(self):
        self.mlp.reset_parameters()


class DualAvgMLPHead(nn.Module):
    """Dual-branch AvgPool + MLP head.

    This head assumes encoder context shaped as [B, T, Q, D], where:
    - T: number of temporal patches
    - Q: number of query groups (static + dynamic), used as a channel-like axis
    - D: embedding dim

    Two branches:
    - Time branch: average over Q -> [B, T, D] -> flatten (T*D) -> MLP -> [B, D]
    - Query/Channel branch: average over T -> [B, Q, D] -> flatten (Q*D) -> MLP -> [B, D]

    Then fuse the two [B, D] features into a final cls_feature and map to logits.

    Args:
        cfg: Model configuration
        in_shape: (n_patches, n_queries, embed_dim)
        n_class: Number of output classes
    """

    def __init__(self, cfg: FormerModelArgs, in_shape: tuple[int, int, int], n_class: int):
        super().__init__()
        self.cfg = cfg
        self.in_shape = in_shape
        self.n_class = n_class

        n_patches, n_queries, embed_dim = in_shape
        self.n_patches = int(n_patches)
        self.n_queries = int(n_queries)
        self.dim = int(embed_dim)

        dropout = cfg.classifier_args.mlp_dropout

        self.time_mlp = nn.Sequential(
            nn.Linear(self.n_patches * self.dim, self.dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.query_mlp = nn.Sequential(
            nn.Linear(self.n_queries * self.dim, self.dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.fuse_norm = nn.RMSNorm(2 * self.dim)
        self.fuse = nn.Linear(2 * self.dim, self.dim)
        self.out = nn.Linear(self.dim, self.n_class)

        # Visualization / auxiliary losses support
        self.t_sne = cfg.t_sne

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        b, t, q, d = x.shape
        if t != self.n_patches or q != self.n_queries or d != self.dim:
            raise ValueError(
                "DualAvgMLPHead shape mismatch: "
                f"got (T,Q,D)=({t},{q},{d}) but expected ({self.n_patches},{self.n_queries},{self.dim}). "
                "If you enabled montage heads, ensure ds_shape_info matches the actual encoder context."
            )

        # [B, T, Q, D] -> time branch: mean over Q -> [B, T, D]
        x_time = x.mean(dim=2).reshape(b, -1)
        feat_time = self.time_mlp(x_time)

        # [B, T, Q, D] -> query/channel branch: mean over T -> [B, Q, D]
        x_query = x.mean(dim=1).reshape(b, -1)
        feat_query = self.query_mlp(x_query)

        fused = self.fuse(self.fuse_norm(torch.cat([feat_time, feat_query], dim=-1)))
        return self.out(fused), fused

    def reset_parameters(self):
        for m in [*self.time_mlp, *self.query_mlp, self.fuse_norm, self.fuse, self.out]:
            if hasattr(m, "reset_parameters"):
                m.reset_parameters()


class FlattenMLPHead(nn.Module):
    """Flatten + MLP classification head (CSBrain-style).

    This head flattens all dimensions (T * C * D) and passes through a fixed 3-layer MLP.
    The MLP architecture is based on dataset shape (n_patches, n_channels, embed_dim):
    - Layer 1: (n_channels * n_patches * dim, n_patches * dim)
    - Layer 2: (n_patches * dim, dim)
    - Layer 3: (dim, n_class)

    Args:
        cfg: Model configuration
        in_shape: Input shape as (n_patches, n_channels, embed_dim)
        n_class: Number of output classes
    """

    def __init__(self, cfg: FormerModelArgs, in_shape: tuple[int, int, int], n_class: int):
        super().__init__()
        self.cfg = cfg
        self.in_shape = in_shape
        self.n_class = n_class

        n_patches, n_channels, embed_dim = in_shape
        self.flatten_dim = n_patches * n_channels * embed_dim
        self.dropout_rate = cfg.classifier_args.mlp_dropout
        self.eps = cfg.norm_eps

        # Fixed 3-layer MLP structure following CSBrain design.
        # We also expose a stable dim-level cls_feature for contrastive learning.
        scale = cfg.classifier_args.hybrid_flatten_hidden_scale
        if scale <= 0:
            raise ValueError("hybrid_flatten_hidden_scale must be > 0")
        hidden1 = max(1, int(n_patches * embed_dim * scale))
        hidden2 = max(1, int(embed_dim * scale))

        self.fc1 = nn.Linear(self.flatten_dim, hidden1)
        self.act1 = nn.ELU()
        self.drop1 = nn.Dropout(self.dropout_rate)

        self.fc2 = nn.Linear(hidden1, hidden2)
        self.act2 = nn.ELU()
        self.drop2 = nn.Dropout(self.dropout_rate)

        # Project to stable dim for cls_feature (and for contrastive learning)
        self.feat_proj = nn.Identity() if hidden2 == embed_dim else nn.Linear(hidden2, embed_dim)
        self.out = nn.Linear(embed_dim, self.n_class)

        # Visualization support
        self.t_sne = cfg.t_sne

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """
        Forward pass.

        Args:
            x: Input tensor of shape [B, T, C, D]

        Returns:
            Logits of shape [B, n_class]
        """
        b = x.shape[0]

        # Flatten all dimensions: [B, T, C, D] -> [B, T*C*D]
        out = x.reshape(b, -1)

        h = self.drop1(self.act1(self.fc1(out)))
        h = self.drop2(self.act2(self.fc2(h)))
        feat = self.feat_proj(h)
        return self.out(feat), feat

    def reset_parameters(self):
        for m in [self.fc1, self.fc2, self.feat_proj, self.out]:
            if hasattr(m, 'reset_parameters'):
                m.reset_parameters()


class HybridFeatureLinearClassifier(nn.Module):
    """Fuse two [B, D] features and apply a single linear classifier."""

    def __init__(self, cfg: FormerModelArgs, n_class: int):
        super().__init__()
        self.dim = cfg.dim
        self.fuse_norm = nn.RMSNorm(2 * self.dim)
        self.fuse = nn.Linear(2 * self.dim, self.dim)
        self.out = nn.Linear(self.dim, n_class)

    def forward(self, feat_a: Tensor, feat_b: Tensor) -> tuple[Tensor, Tensor]:
        fused = self.fuse(self.fuse_norm(torch.cat([feat_a, feat_b], dim=-1)))
        return self.out(fused), fused

    def reset_parameters(self):
        for m in [self.fuse_norm, self.fuse, self.out]:
            if hasattr(m, "reset_parameters"):
                m.reset_parameters()


class DualStreamFusion(nn.Module):
    def __init__(self, cfg: FormerModelArgs, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.cfg = cfg
        head_args = cfg.classifier_args

        self.dim = cfg.dim
        self.mode = head_args.attn_pool_mode
        self.head_dim = head_args.dim_head
        self.n_head = head_args.n_head
        self.n_kv_head = head_args.n_kv_head

        self.attn_drop_rate = head_args.attn_dropout_rate
        self.ffn_drop_rate = head_args.ffn_dropout_rate
        self.ffn_multiple_of = head_args.ffn_multiple_of
        self.ffn_dim_multiplier = head_args.ffn_dim_multiplier

        self.eps = cfg.norm_eps
        self.rope_theta = cfg.rope_theta
        self.rope_pos_enc = RotaryPositionalEncoding(self.head_dim, self.rope_theta, cfg.max_rope_seq_len)

        dual = (self.mode == "dual")
        if dual:
            self.fusion_norm = nn.RMSNorm(2 * self.dim)
            self.fusion_head = nn.Linear(2 * self.dim, self.dim)

        if dual or self.mode == "time_first":
            self.time_first_query = nn.Parameter(torch.randn(2, 1, self.dim))
            self.time_first_branch = nn.ModuleList([
                CrossBlock(
                    dim=self.dim,
                    attn=CrossAttention(self.dim, self.head_dim, self.n_head, self.n_kv_head, self.attn_drop_rate),
                    ffn=FeedForward(dim=self.dim, hidden_dim=self.dim,
                                    multiple_of=self.ffn_multiple_of,
                                    ffn_dim_multiplier=self.ffn_dim_multiplier,
                                    dropout_rate=self.ffn_drop_rate),
                    drop_path_rate=0.0,
                ) for _ in range(2)
            ])

        if dual or self.mode == "channel_first":
            self.ch_first_query = nn.Parameter(torch.randn(2, 1, self.dim))
            self.ch_first_branch = nn.ModuleList([
                CrossBlock(
                    dim=self.dim,
                    attn=CrossAttention(self.dim, self.head_dim, self.n_head, self.n_kv_head, self.attn_drop_rate),
                    ffn=FeedForward(dim=self.dim, hidden_dim=self.dim,
                                    multiple_of=self.ffn_multiple_of,
                                    ffn_dim_multiplier=self.ffn_dim_multiplier,
                                    dropout_rate=self.ffn_drop_rate),
                    drop_path_rate=0.0,
                ) for _ in range(2)
            ])

    def _forward_time_first(self, x: Tensor):
        b, t, c, d = x.shape

        rope = self.rope_pos_enc(x, seq_len=t)
        x_time_context = x.permute(0, 2, 1, 3).reshape(b * c, t, d)
        q_time = self.time_first_query[0].expand(b * c, -1, -1)
        pooled_time, _ = self.time_first_branch[0](q=q_time, kv=x_time_context, kv_rope=rope)

        x_channel_context = pooled_time.view(b, c, d)
        q_channel = self.time_first_query[1].expand(b, -1, -1)
        pooled_channel, _ = self.time_first_branch[1](q=q_channel, kv=x_channel_context)

        return pooled_channel.squeeze(1)

    def _forward_channel_first(self, x: Tensor):
        b, t, c, d = x.shape
        x_channel_context = x.reshape(b * t, c, d)
        q_channel = self.ch_first_query[0].expand(b * t, -1, -1)
        pooled_channel, _ = self.ch_first_branch[0](q=q_channel, kv=x_channel_context)

        rope = self.rope_pos_enc(x, seq_len=t)
        x_time_context = pooled_channel.view(b, t, d)
        q_time = self.ch_first_query[1].expand(b, -1, -1)
        pooled_time, _ = self.ch_first_branch[1](q=q_time, kv=x_time_context, kv_rope=rope)

        return pooled_time.squeeze(1)

    def forward(self, x: Tensor):
        b, t, c, d = x.shape

        if self.mode == 'time_first':
            out = self._forward_time_first(x).view(b, 1, 1, d)
            return out.to(dtype=x.dtype)
        elif self.mode == 'channel_first':
            out = self._forward_channel_first(x).view(b, 1, 1, d)
            return out.to(dtype=x.dtype)
        elif self.mode == 'dual':
            out_t_branch = self._forward_time_first(x)
            out_ch_branch = self._forward_channel_first(x)
            fused = torch.cat((out_t_branch, out_ch_branch), dim=1)
            fused = self.fusion_norm(fused)
            out = self.fusion_head(fused).view(b, 1, 1, d)
            return out.to(dtype=x.dtype)
        else:
            raise ValueError(f'Unknown mode: {self.mode}')

    def reset_parameters(self):
        std = self.dim ** -0.5
        self.rope_pos_enc.reset_parameters()

        dual = (self.mode == "dual")
        if dual or self.mode == "time_first":
            nn.init.trunc_normal_(self.time_first_query, mean=0.0, std=std, a=-3 * std, b=3 * std)
            for m in self.time_first_branch:
                m.reset_parameters(std_base=None)

        if dual or self.mode == "channel_first":
            nn.init.trunc_normal_(self.ch_first_query, mean=0.0, std=std, a=-3 * std, b=3 * std)
            for m in self.ch_first_branch:
                m.reset_parameters(std_base=None)

        if dual:
            self.fusion_norm.reset_parameters()
            fusion_std = (2 * self.dim) ** -0.5
            nn.init.trunc_normal_(self.fusion_head.weight, mean=0.0, std=fusion_std,
                                  a=-3 * fusion_std, b=3 * fusion_std)


class DualStreamSingleFusion(nn.Module):
    def __init__(self, cfg: FormerModelArgs, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.cfg = cfg
        head_args = cfg.classifier_args

        self.dim = cfg.dim
        self.mode = head_args.attn_pool_mode
        self.head_dim = head_args.dim_head
        self.n_head = head_args.n_head
        self.n_kv_head = head_args.n_kv_head

        self.attn_drop_rate = head_args.attn_dropout_rate
        self.ffn_drop_rate = head_args.ffn_dropout_rate
        self.ffn_multiple_of = head_args.ffn_multiple_of
        self.ffn_dim_multiplier = head_args.ffn_dim_multiplier

        self.eps = cfg.norm_eps
        self.rope_theta = cfg.rope_theta
        self.rope_pos_enc = RotaryPositionalEncoding(self.head_dim, self.rope_theta, cfg.max_rope_seq_len)
        self.avg_pool = nn.AdaptiveAvgPool1d(1)

        dual = (self.mode == "dual")
        if dual:
            self.fusion_norm = nn.RMSNorm(2 * self.dim)
            self.fusion_head = nn.Linear(2 * self.dim, self.dim)

        if dual or self.mode == "time_first":
            self.time_query = nn.Parameter(torch.randn(1, 1, self.dim))
            self.time_branch = CrossBlock(
                    dim=self.dim,
                    attn=CrossAttention(self.dim, self.head_dim, self.n_head, self.n_kv_head, self.attn_drop_rate),
                    ffn=FeedForward(dim=self.dim, hidden_dim=self.dim,
                                    multiple_of=self.ffn_multiple_of,
                                    ffn_dim_multiplier=self.ffn_dim_multiplier,
                                    dropout_rate=self.ffn_drop_rate),
                    drop_path_rate=0.0,
                )

        if dual or self.mode == "channel_first":
            self.ch_query = nn.Parameter(torch.randn(1, 1, self.dim))
            self.ch_branch = CrossBlock(
                    dim=self.dim,
                    attn=CrossAttention(self.dim, self.head_dim, self.n_head, self.n_kv_head, self.attn_drop_rate),
                    ffn=FeedForward(dim=self.dim, hidden_dim=self.dim,
                                    multiple_of=self.ffn_multiple_of,
                                    ffn_dim_multiplier=self.ffn_dim_multiplier,
                                    dropout_rate=self.ffn_drop_rate),
                    drop_path_rate=0.0,
                )
    def _forward_time_first(self, x: Tensor):
        b, t, c, d = x.shape

        rope = self.rope_pos_enc(x, seq_len=t)
        x_time_context = x.permute(0, 2, 1, 3).reshape(b * c, t, d)
        q_time = self.time_query.expand(b * c, -1, -1)
        pooled_time, _ = self.time_branch(q=q_time, kv=x_time_context, kv_rope=rope)

        x_channel_context = pooled_time.view(b, c, d).transpose(2, 1)
        pooled_channel = self.avg_pool(x_channel_context).squeeze(-1)

        return pooled_channel

    def _forward_channel_first(self, x: Tensor):
        b, t, c, d = x.shape
        x_channel_context = x.reshape(b * t, c, d)
        q_channel = self.ch_query.expand(b * t, -1, -1)
        pooled_channel, _ = self.ch_branch(q=q_channel, kv=x_channel_context)

        x_time_context = pooled_channel.view(b, t, d).transpose(2, 1)
        pooled_time = self.avg_pool(x_time_context).squeeze(-1)
        return pooled_time

    def forward(self, x: Tensor):
        b, t, c, d = x.shape

        if self.mode == 'time_first':
            out = self._forward_time_first(x).view(b, 1, 1, d)
            return out.to(dtype=x.dtype)
        elif self.mode == 'channel_first':
            out = self._forward_channel_first(x).view(b, 1, 1, d)
            return out.to(dtype=x.dtype)
        elif self.mode == 'dual':
            out_t_branch = self._forward_time_first(x)
            out_ch_branch = self._forward_channel_first(x)
            fused = torch.cat((out_t_branch, out_ch_branch), dim=1)
            fused = self.fusion_norm(fused)
            out = self.fusion_head(fused).view(b, 1, 1, d)
            return out.to(dtype=x.dtype)
        else:
            raise ValueError(f'Unknown mode: {self.mode}')

    def reset_parameters(self):
        std = self.dim ** -0.5
        self.rope_pos_enc.reset_parameters()

        dual = (self.mode == "dual")
        if dual or self.mode == "time_first":
            nn.init.trunc_normal_(self.time_query, mean=0.0, std=std, a=-3 * std, b=3 * std)
            self.time_branch.reset_parameters(std_base=None)

        if dual or self.mode == "channel_first":
            nn.init.trunc_normal_(self.ch_query, mean=0.0, std=std, a=-3 * std, b=3 * std)
            self.ch_branch.reset_parameters(std_base=None)

        if dual:
            self.fusion_norm.reset_parameters()
            fusion_std = (2 * self.dim) ** -0.5
            nn.init.trunc_normal_(self.fusion_head.weight, mean=0.0, std=fusion_std,
                                  a=-3 * fusion_std, b=3 * fusion_std)



class FormerMixedFinetune(nn.Module):
    """Former model for multi-dataset finetuning.
    
    Args:
        cfg: Model configuration
        ds_dict: Dictionary mapping dataset names to number of classes
        ds_shape_info: Optional dictionary mapping montage_key to input shapes
                   (n_patches, n_channels, embed_dim). Required when
                   classifier_head_type is FLATTEN_MLP or DUAL_AVG_MLP. Keys should be full
                   montage keys like 'tuab/01_tcp_ar'.
    """
    def __init__(
        self, 
        cfg: FormerModelArgs, 
        ds_dict: dict[str, int], 
        ds_shape_info: Optional[dict[str, tuple[int, int, int]]] = None,
        *args, **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.cfg = cfg
        self.ds_dict = ds_dict  # {ds_name: n_class}
        self.ds_shape_info = ds_shape_info  # {montage_key: (n_patches, n_channels, embed_dim)}

        self.hybrid_mode = cfg.classifier_args.hybrid_mode
        self.classifier_head_type = cfg.classifier_args.classifier_head_type
        self.fusion_head_type = cfg.classifier_args.fusion_head_type
        self.use_fusion = cfg.classifier_args.use_fusion
        self.use_montage_heads = cfg.classifier_args.use_montage_heads

        # Clarity/validation:
        # - CLASSIFIER_ONLY: no fusion module
        # - HYBRID/FUSION_ONLY: fusion module required
        # - FUSION_ONLY: classifier head must be AVG_POOL (fusion collapses to [B,1,1,D])
        if self.hybrid_mode == FormerHybridHeadType.FUSION_ONLY and self.classifier_head_type != FormerHeadArch.AVG_POOL:
            raise ValueError(
                "In FUSION_ONLY mode, classifier_head_type must be AVG_POOL because fusion output is [B,1,1,D]."
            )

        self.encoder = Former(cfg)
        if getattr(self.encoder, "st_corr", None) is not None:
            self.encoder.st_corr.register_dataset_adapters(list(self.ds_dict.keys()))

        self.classifiers: ModuleDict = ModuleDict()
        self.fusion = self._get_fusion_head()

        if self.use_montage_heads:
            if ds_shape_info is None:
                raise ValueError("ds_shape_info is required for montage heads")
            for montage_key, shape_info in ds_shape_info.items():
                ds_name = montage_key.split('/')[0]
                self.add_head(montage_key, ds_dict[ds_name], in_shape=shape_info)
        else:
            for ds_name, ds_n_class in self.ds_dict.items():
                self.add_head(ds_name, ds_n_class)

    @property
    def classifier(self) -> ModuleDict:
        return self.classifiers

    def _get_fusion_head(self) -> Optional[nn.Module]:
        if self.hybrid_mode == FormerHybridHeadType.CLASSIFIER_ONLY:
            return None
        if self.fusion_head_type == FormerHeadArch.SINGLE_STREAM:
            return DualStreamSingleFusion(self.cfg)
        if self.fusion_head_type == FormerHeadArch.DUAL_STREAM:
            return DualStreamFusion(self.cfg)
        raise ValueError(
            f"fusion_head_type must be SINGLE_STREAM or DUAL_STREAM when hybrid_mode={self.hybrid_mode}"
        )

    def _add_classifier_head(self, key: str, n_class: int, in_shape: Optional[tuple[int, int, int]] = None) -> None:
        if self.classifier_head_type == FormerHeadArch.FLATTEN_MLP:
            if in_shape is None:
                raise ValueError("in_shape is required for FLATTEN_MLP head type")
            self.classifiers[key] = FlattenMLPHead(self.cfg, in_shape=in_shape, n_class=n_class)
            return
        if self.classifier_head_type == FormerHeadArch.DUAL_AVG_MLP:
            if in_shape is None:
                raise ValueError("in_shape is required for DUAL_AVG_MLP head type")
            self.classifiers[key] = DualAvgMLPHead(self.cfg, in_shape=in_shape, n_class=n_class)
            return
        if self.classifier_head_type == FormerHeadArch.AVG_POOL:
            self.classifiers[key] = AvgMLPHead(self.cfg, n_class=n_class)
            return
        raise ValueError(f"Invalid classifier_head_type: {self.classifier_head_type}")

    def add_head(self, key: str, n_class: int, in_shape: Optional[tuple[int, int, int]] = None) -> None:
        if self.hybrid_mode == FormerHybridHeadType.CLASSIFIER_ONLY:
            self._add_classifier_head(key, n_class=n_class, in_shape=in_shape)
            return

        if self.hybrid_mode == FormerHybridHeadType.FUSION_ONLY:
            # After fusion, context becomes [B,1,1,D]. Only AvgMLPHead is compatible.
            self.classifiers[key] = AvgMLPHead(self.cfg, n_class=n_class)
            return

        if self.hybrid_mode == FormerHybridHeadType.HYBRID:
            # Feature-level hybrid: fuse two features then apply a single linear classifier.
            # Path A: classifier-head-type feature extractor
            self._add_classifier_head(f"{key}/a", n_class=n_class, in_shape=in_shape)

            # Final: single linear classifier after feature fusion
            self.classifiers[f"{key}/cls"] = HybridFeatureLinearClassifier(self.cfg, n_class=n_class)
            return

        raise ValueError(f"Unknown hybrid_mode: {self.hybrid_mode}")

    def forward(self, x: Tensor, chs: IntTensor, task_type: EncoderTaskType, montage: str):
        y_hat, y, context, moe_loss = self.encoder(x=x, chs=chs, task_type=task_type, montage=montage)

        classifier_key = montage if self.use_montage_heads else montage.split('/')[0]

        if self.hybrid_mode == FormerHybridHeadType.HYBRID:
            head_a = self.classifiers[f"{classifier_key}/a"]
            head_cls = self.classifiers[f"{classifier_key}/cls"]
            # Path A feature
            _, feat_a = head_a(context)
            # Path B feature (after fusion)
            context_b = self.fusion(context)
            feat_b = context_b.squeeze(2).squeeze(1)

            logits, cls_feature = head_cls(feat_a, feat_b)
        elif self.hybrid_mode == FormerHybridHeadType.FUSION_ONLY:
            head = self.classifiers[classifier_key]
            context_b = self.fusion(context)
            logits, cls_feature = head(context_b)
        else:
            head = self.classifiers[classifier_key]
            logits, cls_feature = head(context)

        return y_hat, y, logits, moe_loss, cls_feature

    def load_pretrained_weights(self, ckpt_path: str, device=torch.device('cpu')):
        if ckpt_path.endswith(".gz"):
            with gzip.open(ckpt_path, "rb") as f:
                # noinspection PyTypeChecker
                ckpt = torch.load(f, weights_only=False, map_location=device)
        else:
            ckpt = torch.load(ckpt_path, weights_only=False, map_location=device)

        state_dict = ckpt["model_state_dict"]
        # remove possible module. prefix
        state_dict = {
            k.replace("module.", ""): v.to(dtype=torch.float32)
            for k, v in state_dict.items()}

        encoder_state_dict = {k: v for k, v in state_dict.items()
                              if "classifier" not in k and "fusion" not in k}
        missing, unexpected = self.encoder.load_state_dict(encoder_state_dict, strict=False)

        # IMPORTANT: reset MoE expert_bias after loading.
        # bias is a non-trainable buffer updated by load-balance logic; it is not safe to carry over
        # across different routing semantics (e.g., prob-domain vs logit-domain bias) or stages.
        for m in self.modules():
            if isinstance(m, MixtureOfExperts):
                m.expert_bias.zero_()

        for m in self.classifiers.values():
            m.reset_parameters()

        if self.fusion is not None:
            self.fusion.reset_parameters()

        return missing, unexpected

    def load_finetune_weights(self, ckpt_path: str, device=torch.device('cpu')):
        if ckpt_path.endswith(".gz"):
            with gzip.open(ckpt_path, "rb") as f:
                # noinspection PyTypeChecker
                ckpt = torch.load(f, weights_only=False, map_location=device)
        else:
            ckpt = torch.load(ckpt_path, weights_only=False, map_location=device)

        state_dict = ckpt["model_state_dict"]
        # remove possible module. prefix
        state_dict = {
            k.replace("module.", ""): v.to(dtype=torch.float32)
            for k, v in state_dict.items()}

        state_dict = {k: v for k, v in state_dict.items()}
        self.load_state_dict(state_dict, strict=True)

        # Reset MoE expert_bias after loading finetune weights for the same reason as above.
        for m in self.modules():
            if isinstance(m, MixtureOfExperts):
                m.expert_bias.zero_()


def _infer_autocast_dtype(dtype_arg: str) -> torch.dtype:
    return {
        "fp32": torch.float32,
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
    }[dtype_arg]


def _parse_tasks_arg(tasks: str) -> list[EncoderTaskType]:
    names = [t.strip() for t in tasks.split(",") if t.strip()]
    return [EncoderTaskType[n] for n in names]


if __name__ == "__main__":
    import argparse
    import math
    import time

    from omegaconf import OmegaConf

    from common.path import get_conf_file_path
    from common.utils import setup_yaml
    from model.conf import FormerSetupArgs

    logging.basicConfig(level=logging.INFO)

    parser = argparse.ArgumentParser(description="Dummy forward runner for Nsight Systems profiling")
    parser.add_argument("--conf-file", type=str, required=True,
                        help="YAML config file (abs path or relative to assets/conf)")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", type=str, default="bf16", choices=["fp32", "fp16", "bf16"],
                        help="Autocast dtype for forward")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--channels", type=int, default=21)
    parser.add_argument("--duration-sec", type=float, default=10.0)
    parser.add_argument("--fs", type=int, default=256)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--tasks", type=str, default="GPT,MAE_TP,MAE_CH",
                        help="Comma-separated tasks to run")
    parser.add_argument("--tf32", action="store_true", help="Enable TF32 for matmul/cudnn")
    parser.add_argument("--nvtx", action="store_true", help="Add NVTX ranges (recommended for nsys)")
    parser.add_argument("--cuda-profiler", action="store_true",
                        help="Call cudaProfilerStart/Stop around timed region (use with nsys --capture-range=cudaProfilerApi)")
    args = parser.parse_args()

    setup_yaml()
    base_cfg = OmegaConf.create(FormerSetupArgs().model_dump())
    file_cfg = OmegaConf.load(get_conf_file_path(args.conf_file)) if args.conf_file else OmegaConf.create({})
    merged = OmegaConf.merge(base_cfg, file_cfg)
    merged = OmegaConf.to_container(merged, resolve=True, throw_on_missing=True)
    setup_args = FormerSetupArgs.model_validate(merged)

    device = torch.device(args.device)
    amp_dtype = _infer_autocast_dtype(args.dtype)
    use_amp = (amp_dtype != torch.float32) and (device.type == "cuda")

    if args.tf32 and device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    logger.info("Building Former model...")
    model = Former(setup_args.model).to(device).eval()

    # load pos_bank if provided in config
    if getattr(setup_args, "pos_bank_ckpt_path", None):
        try:
            pos_bank = torch.load(setup_args.pos_bank_ckpt_path, map_location="cpu")
            model.ch_pos_enc.pos_bank[:] = pos_bank.to(device=model.ch_pos_enc.pos_bank.device,
                                                      dtype=model.ch_pos_enc.pos_bank.dtype)
        except Exception as e:
            logger.warning(f"Failed to load pos_bank ({setup_args.pos_bank_ckpt_path}): {e}")

    # dummy input
    patch_size = setup_args.model.patch_size
    n_samples_raw = args.duration_sec * args.fs
    n_samples = int(math.ceil(n_samples_raw / patch_size) * patch_size)

    if args.channels > model.max_n_channel:
        logger.warning(f"channels({args.channels}) > max_n_channel({model.max_n_channel}); truncating")
        n_channel = model.max_n_channel
    else:
        n_channel = args.channels

    x = torch.randn(args.batch_size, n_channel, n_samples, device=device, dtype=torch.float32)
    chs = torch.arange(n_channel, device=device, dtype=torch.int64).unsqueeze(0).expand(args.batch_size, -1)
    ds_name = "dummy/0"

    task_list = _parse_tasks_arg(args.tasks)

    def run_once(task_type: EncoderTaskType):
        if args.nvtx and device.type == "cuda":
            torch.cuda.nvtx.range_push(f"task::{task_type.name}")
        try:
            with torch.no_grad():
                with autocast(device_type=device.type, enabled=use_amp, dtype=amp_dtype):
                    _ = model(x=x, chs=chs, task_type=task_type, ds_name=ds_name)
        finally:
            if args.nvtx and device.type == "cuda":
                torch.cuda.nvtx.range_pop()

    logger.info(
        f"Running tasks={','.join([t.name for t in task_list])} | warmup={args.warmup} iters={args.iters} | "
        f"device={device} amp={use_amp}({amp_dtype})"
    )

    # warmup all tasks
    for _ in range(max(args.warmup, 0)):
        for tt in task_list:
            run_once(tt)
    if device.type == "cuda":
        torch.cuda.synchronize()

    if args.cuda_profiler and device.type == "cuda":
        # For: nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop ...
        torch.cuda.cudart().cudaProfilerStart()

    results = []
    for tt in task_list:
        if device.type == "cuda":
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record(torch.cuda.current_stream())
            for _ in range(args.iters):
                run_once(tt)
            end.record(torch.cuda.current_stream())
            torch.cuda.synchronize()
            total_ms = start.elapsed_time(end)
            avg_ms = total_ms / max(args.iters, 1)
        else:
            t0 = time.perf_counter()
            for _ in range(args.iters):
                run_once(tt)
            avg_ms = (time.perf_counter() - t0) * 1000.0 / max(args.iters, 1)

        results.append((tt.name, avg_ms))
        logger.info(f"Task {tt.name}: {avg_ms:.3f} ms/iter")

    if args.cuda_profiler and device.type == "cuda":
        torch.cuda.cudart().cudaProfilerStop()

    print("\nSummary (avg ms/iter):")
    for name, ms in results:
        print(f"  {name:<8s}  {ms:8.3f} ms")

    if device.type == "cuda" and args.nvtx:
        print("\nNsight Systems tip:")
        print("  Use -t cuda,nvtx,osrt,cudnn,cublas to see task::... ranges clearly.")
        print("  Example:")
        print("    nsys profile -t cuda,nvtx,osrt,cudnn,cublas -o former_dummy \\")
        print("      python model/former/model.py --conf-file <yaml> --device cuda --dtype bf16 --nvtx --iters 30")



