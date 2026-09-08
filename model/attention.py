from typing import Optional, Literal

import torch
from torch import nn, Tensor, BoolTensor
from torch.nn import RMSNorm

from common.type import StdFactorType
from model.embedding import apply_rotary_seq_emb


def calc_factor(depth, n_layer, factor_type: StdFactorType, dim=4096):
    return {
        StdFactorType.CURRENT_DEPTH: (2 * (depth + 1)) ** 0.5,
        StdFactorType.GLOBAL_DEPTH: (2 * (n_layer + 1)) ** 0.5,
        StdFactorType.DIM_RATIO: (dim / 4096),
        StdFactorType.DISABLED: 1.0,
    }[factor_type]


def repeat_kv(x: Tensor, n_rep: int):
    bs, seq_len, n_head, head_dim = x.shape
    if n_rep == 1:
        return x
    else:
        return (
            x
            .unsqueeze(3)
            .expand(bs, seq_len, n_head, n_rep, head_dim)
            .reshape(bs, seq_len, n_head * n_rep, head_dim)
        )


class MLP(nn.Module):
    def __init__(
            self,
            in_dim: int,
            out_dim: int,
            hidden_dims: list[int],
            activation=nn.GELU(),
            dropout: float = 0.0,
            eps: float = 1e-6,
    ):
        super().__init__()
        self.activation = activation
        self.dropout_rate = dropout

        layers = [nn.Linear(in_dim, hidden_dims[0]), activation, nn.Dropout(p=self.dropout_rate)]

        for i in range(len(hidden_dims) - 1):
            layers.append(nn.Linear(hidden_dims[i], hidden_dims[i + 1]))
            layers.append(activation)
            if self.dropout_rate > eps:
                layers.append(nn.Dropout(p=self.dropout_rate))

        self.hidden = nn.Sequential(*layers)
        self.norm = RMSNorm(hidden_dims[-1])
        self.output = nn.Linear(hidden_dims[-1], out_dim)

    def forward(self, x):
        x = self.hidden(x)
        x = self.norm(x)
        x = self.output(x)
        return x

    def reset_parameters(self):
        for m in self.hidden:
            if isinstance(m, nn.Linear):
                std = m.in_features ** (-0.5)
                nn.init.trunc_normal_(
                    m.weight,
                    mean=0., std=std,
                    a=-3 * std,
                    b=3 * std,
                )
                nn.init.zeros_(m.bias)

        self.norm.reset_parameters()


class SelfAttention(nn.Module):
    def __init__(
            self,
            dim: int,
            head_dim: int,
            n_head: int,
            n_kv_head: int,
            dropout_rate: float,
            *args, **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.dim: int = dim
        self.head_dim: int = head_dim
        self.dropout_rate: float =  dropout_rate

        self.n_head = n_head
        self.n_kv_head = n_kv_head
        self.heads_per_group = self.n_head // self.n_kv_head

        self.proj_q = nn.Linear(dim, n_head * head_dim, bias=False)
        self.proj_k = nn.Linear(dim, n_kv_head * head_dim, bias=False)
        self.proj_v = nn.Linear(dim, n_kv_head * head_dim, bias=False)

        self.proj_out = nn.Linear(n_head * head_dim, dim, bias=False)
        self.proj_dropout =  nn.Dropout(self.dropout_rate)

    def forward(
            self,
            x: Tensor,
            rope: Optional[Tensor] = None,
            is_causal: bool = False,
            attn_mask: Optional[Tensor] = None,
    ) -> Tensor:
        # [batch_size, seq_len, dim]
        bs, seq_len, _ = x.shape

        # [batch_size, seq_len, n_head * head_dim]
        x_q = self.proj_q(x)
        x_k = self.proj_k(x)
        x_v = self.proj_v(x)

        default_dtype = x_q.dtype
        out_shape = x_q.shape

        x_q = x_q.view(bs, seq_len, self.n_head, self.head_dim)
        x_k = x_k.view(bs, seq_len, self.n_kv_head, self.head_dim)
        x_v = x_v.view(bs, seq_len, self.n_kv_head, self.head_dim)

        if rope is not None:
            # PERF_OPT:
            # Previously we casted full Q/K to `rope.dtype` (often fp32) and then casted them back,
            # which creates hidden copies proportional to bs*seq_len*n_head*head_dim.
            # `apply_rotary_seq_emb` is optimized to cast only the small cos/sin cache to Q/K dtype.
            x_q, x_k = apply_rotary_seq_emb(x_q, x_k, enc=rope, seq_len=seq_len)

        x_k = repeat_kv(x_k, self.heads_per_group)
        x_v = repeat_kv(x_v, self.heads_per_group)

        # [batch_size, n_head, seq_len, head_dim]
        # transpose n_head to correct pos according to pytorch doc
        # level down precision to be consistent with amp config
        x_q, x_k, x_v = map(lambda e: e.transpose(1, 2), (x_q, x_k, x_v))

        attn_dropout_p = self.dropout_rate if self.training and self.dropout_rate > 0 else 0.0
        out = torch.nn.functional.scaled_dot_product_attention(
            x_q, x_k, x_v,
            is_causal=is_causal,
            attn_mask=attn_mask,
            dropout_p=attn_dropout_p,
        )

        # [batch_size, seq_len, n_head, head_dim]
        out = out.transpose(1, 2).contiguous()
        out = self.proj_out(out.reshape(out_shape))
        out = self.proj_dropout(out)

        return out

    def reset_parameters(self, std_base: Optional[float], std_factor: float=1.0):
        init_std = std_base or (self.dim ** -0.5) / std_factor

        for m in [self.proj_q, self.proj_k, self.proj_v]:
            nn.init.trunc_normal_(m.weight, mean=0.0, std=init_std, a=-3 * init_std, b=3 * init_std)

        nn.init.trunc_normal_(self.proj_out.weight, mean=0.0, std=init_std, a=-3 * init_std, b=3 * init_std)


class CrossAttention(nn.Module):
    def __init__(
            self,
            dim: int,
            head_dim: int,
            n_head: int,
            n_kv_head: int,
            dropout_rate: float,
            *args, **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.dim: int = dim
        self.head_dim: int = head_dim
        self.dropout_rate: float = dropout_rate
        self.n_head = n_head
        self.n_kv_head = n_kv_head
        self.heads_per_group = self.n_head // self.n_kv_head

        self.proj_q = nn.Linear(dim, n_head * head_dim, bias=False)
        self.proj_k = nn.Linear(dim, n_kv_head * head_dim, bias=False)
        self.proj_v = nn.Linear(dim, n_kv_head * head_dim, bias=False)

        self.proj_out = nn.Linear(n_head * head_dim, dim, bias=False)
        self.proj_dropout = nn.Dropout(self.dropout_rate)

    def forward(
            self,
            q: Tensor,
            kv: Tensor,
            q_rope: Optional[Tensor] = None,
            kv_rope: Optional[Tensor] = None,
            is_causal: bool = False,
            attn_mask: Optional[Tensor] = None,
    ) -> Tensor:
        bs, q_len, _ = q.shape
        _, kv_len, _ = kv.shape

        x_q = self.proj_q(q)
        x_k = self.proj_k(kv)
        x_v = self.proj_v(kv)

        default_dtype = x_q.dtype
        out_shape = (bs, q_len, self.n_head * self.head_dim)

        # Reshape Q, K, V
        x_q = x_q.view(bs, q_len, self.n_head, self.head_dim)
        x_k = x_k.view(bs, kv_len, self.n_kv_head, self.head_dim)
        x_v = x_v.view(bs, kv_len, self.n_kv_head, self.head_dim)

        if q_rope is not None:
            # PERF_OPT: avoid casting full Q to rope dtype; see note in SelfAttention.
            x_q = apply_rotary_seq_emb(x_q, enc=q_rope, seq_len=q_len)

        if kv_rope is not None:
            # PERF_OPT: avoid casting full K to rope dtype; see note in SelfAttention.
            x_k = apply_rotary_seq_emb(x_k, enc=kv_rope, seq_len=kv_len)

        x_k = repeat_kv(x_k, self.heads_per_group)
        x_v = repeat_kv(x_v, self.heads_per_group)

        # PERF_OPT: keep dtype unchanged (default_dtype) unless upstream autocast changed it.
        x_q, x_k, x_v = map(lambda e: e.transpose(1, 2), (x_q, x_k, x_v))
        
        attn_dropout_p = self.dropout_rate if self.training and self.dropout_rate > 0 else 0.0
        out = torch.nn.functional.scaled_dot_product_attention(
            x_q, x_k, x_v,
            attn_mask=attn_mask,
            is_causal=is_causal,
            dropout_p=attn_dropout_p,
        )

        # [batch_size, seq_len, n_head, head_dim]
        out = out.transpose(1, 2).contiguous()
        out = self.proj_out(out.reshape(out_shape))
        out = self.proj_dropout(out)

        return out

    def reset_parameters(self, std_base: Optional[float], std_factor: float = 1.0):
        init_std = std_base or (self.dim ** -0.5) / std_factor

        for m in [self.proj_q, self.proj_k, self.proj_v]:
            nn.init.trunc_normal_(m.weight, mean=0.0, std=init_std, a=-3 * init_std, b=3 * init_std)

        nn.init.trunc_normal_(self.proj_out.weight, mean=0.0, std=init_std, a=-3 * init_std, b=3 * init_std)


class FeedForward(nn.Module):
    def __init__(
            self,
            dim: int,
            hidden_dim: int,
            multiple_of: int,
            ffn_dim_multiplier: Optional[float],
            dropout_rate: float = 0.0,
            *args, **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.dim: int = dim
        self.hidden_dim: int = hidden_dim
        self.multiple_of: int = multiple_of
        self.ffn_dim_multiplier: Optional[float] = ffn_dim_multiplier
        self.dropout_rate: float = dropout_rate

        self.hidden_dim_adjust()

        self.linear_in = nn.Linear(self.dim, self.hidden_dim, bias=False)
        self.linear_gate = nn.Linear(self.dim, self.hidden_dim, bias=False)

        self.activation = nn.SiLU()
        self.dropout = nn.Dropout(self.dropout_rate)
        self.linear_out = nn.Linear(self.hidden_dim, self.dim, bias=False)

    def hidden_dim_adjust(self):
        hidden_dim = int(2 * self.hidden_dim / 3)
        if self.ffn_dim_multiplier is not None:
            hidden_dim = int(self.ffn_dim_multiplier * hidden_dim)
        self.hidden_dim = self.multiple_of * ((hidden_dim + self.multiple_of - 1) // self.multiple_of)

    def forward(self, x: Tensor) -> Tensor:
        x_1 = self.linear_in(x)
        x_2 = self.linear_gate(x)

        # Nonlinear Gate Control
        out = self.linear_out(
            self.dropout(self.activation(x_1)) * x_2)
        return out

    def reset_parameters(self, std_base: Optional[float], std_factor: float=1.0):
        if std_base is not None:
            in_std = out_std = std_base
        else:
            in_std = (self.dim ** (-0.5)) / std_factor
            out_std = (self.hidden_dim ** (-0.5)) / std_factor

        for m in [self.linear_in, self.linear_gate]:
            nn.init.trunc_normal_(
                m.weight,
                std=in_std,
                a=-3 * in_std,
                b=3 * in_std,
            )

        nn.init.trunc_normal_(
            self.linear_out.weight,
            std=out_std,
            a=-3 * out_std,
            b=3 * out_std,
        )


class MixtureOfExperts(nn.Module):
    """Mixture of Experts with DeepSeek V3-style Auxiliary-Loss-Free Load Balancing.

    Key features (DeepSeek V2/V3):
    1. **Shared Experts**: One or more experts that process ALL tokens, providing
       a stable baseline representation that reduces redundancy across routed experts.
    2. **Bias-based Load Balancing**: Uses a non-learnable bias term added to router logits.
       The bias is updated outside gradient descent based on load imbalance signals,
       encouraging tokens to be routed to underutilized experts without auxiliary loss.
    3. **Complementary Sequence-Wise Auxiliary Loss**: A lightweight auxiliary loss
       computed per-sequence (not per-token) to provide gentle gradient signals.
    4. No capacity-based token dropping.

    Reference: DeepSeek-V3 Technical Report (https://arxiv.org/abs/2412.19437)
    """

    def __init__(
            self,
            dim: int,
            hidden_dim: int,
            multiple_of: int,
            ffn_dim_multiplier: Optional[float],
            dropout_rate: float = 0.0,
            num_experts: int = 8,
            num_experts_selected: int = 2,
            num_shared_experts: int = 1,
            router_jitter_noise: float = 0.0,
            score_func: Literal["softmax", "sigmoid"] = "softmax",
            use_bias_load_balance: bool = True,
            bias_update_speed: float = 0.0001,
            eps: float = 1e-8,
            *args, **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.dim: int = dim
        self.hidden_dim: int = hidden_dim
        self.multiple_of: int = multiple_of
        self.ffn_dim_multiplier: Optional[float] = ffn_dim_multiplier
        self.dropout_rate: float = dropout_rate
        self.eps = eps

        self.num_experts: int = num_experts
        self.num_experts_selected: int = num_experts_selected
        self.num_shared_experts: int = num_shared_experts
        self.router_jitter_noise: float = router_jitter_noise
        self.score_func: Literal["softmax", "sigmoid"] = score_func

        # DeepSeek V3 style bias-based load balancing
        self.use_bias_load_balance: bool = use_bias_load_balance
        self.bias_update_speed: float = bias_update_speed

        self.router = nn.Linear(self.dim, self.num_experts, bias=False)

        # DeepSeek V3: Bias term for auxiliary-loss-free load balancing
        # This is NOT a learned parameter via gradient descent; it's updated manually based on expert load imbalance.
        self.register_buffer("expert_bias", torch.zeros(self.num_experts), persistent=True)

        # Routed experts (selected via Top-K routing)
        self.experts = nn.ModuleList([
            FeedForward(
                dim=self.dim,
                hidden_dim=self.hidden_dim,
                multiple_of=self.multiple_of,
                ffn_dim_multiplier=self.ffn_dim_multiplier,
                dropout_rate=self.dropout_rate,
            ) for _ in range(self.num_experts)
        ])

        # DeepSeek V2/V3: Shared experts process ALL tokens unconditionally
        # Their output is added to the routed expert output
        if self.num_shared_experts > 0:
            self.shared_experts = nn.ModuleList([
                FeedForward(
                    dim=self.dim,
                    hidden_dim=self.hidden_dim,
                    multiple_of=self.multiple_of,
                    ffn_dim_multiplier=self.ffn_dim_multiplier,
                    dropout_rate=self.dropout_rate,
                ) for _ in range(self.num_shared_experts)
            ])
        else:
            self.shared_experts = None

        # Expert usage counters (persistent buffers saved in state_dict)
        self.register_buffer("total_patch_count", torch.tensor(0, dtype=torch.long))
        self.register_buffer("expert_selection_counts", torch.zeros(num_experts, dtype=torch.long))

        # Per-batch stats (non-persistent, for monitoring only)
        self.register_buffer("batch_expert_usage", torch.zeros(num_experts), persistent=False)
        self.register_buffer("batch_router_probs", torch.zeros(num_experts), persistent=False)
        self.register_buffer("batch_router_entropy", torch.tensor(0.0), persistent=False)
        self.register_buffer("batch_top1_prob", torch.tensor(0.0), persistent=False)
        self.register_buffer("batch_load_cv", torch.tensor(0.0), persistent=False)
        self.register_buffer("batch_active_experts", torch.tensor(0.0), persistent=False)

        # DeepSeek V3: Per-batch load deviation for bias update (non-persistent)
        self.register_buffer("batch_load_deviation", torch.zeros(self.num_experts), persistent=False)

    @torch.no_grad()
    def update_expert_statistics(
            self,
            route_probs: Tensor,
            top_k_indices: Tensor,
            update_global: bool = True
    ):
        """Update MoE routing statistics and bias for DeepSeek V3-style load balancing.

        - Always updates per-batch (non-persistent) buffers for monitoring.
        - Updates global (persistent) counters only when `update_global=True` (typically during training).
        - Updates expert_bias based on load deviation (DeepSeek V3 style) during training.
        """
        # route_probs: [b * l, num_experts], top_k_indices: [b * l, num_experts_selected]
        n_patches = route_probs.shape[0]
        flat_idx = top_k_indices.reshape(-1)
        counts = torch.bincount(flat_idx, minlength=self.num_experts)

        if update_global:
            self.total_patch_count += n_patches
            self.expert_selection_counts += counts

        # usage should be normalized by (num_patches * topk)
        denom = max(n_patches * self.num_experts_selected, 1)
        usage = counts.to(dtype=self.batch_expert_usage.dtype) / denom
        self.batch_expert_usage.copy_(usage)

        probs_mean = route_probs.mean(dim=0)
        self.batch_router_probs.copy_(probs_mean)

        # Router entropy (token-level), higher means softer routing
        p = route_probs.clamp_min(self.eps)
        entropy = (-p * p.log()).sum(dim=-1).mean()
        self.batch_router_entropy.copy_(entropy)

        # Average top-1 probability, higher means harder routing
        top1 = route_probs.max(dim=-1).values.mean()
        self.batch_top1_prob.copy_(top1)

        # Load coefficient of variation (CV = std/mean) based on normalized usage
        mean_usage = usage.mean().clamp_min(self.eps)
        cv = usage.std(unbiased=False) / mean_usage
        self.batch_load_cv.copy_(cv)

        active = (counts > 0).sum()
        self.batch_active_experts.copy_(active)

        # DeepSeek V3: Compute load deviation for bias update
        # deviation_i = f_i - 1/N_e, where f_i is the fraction of tokens routed to expert i
        target_load = 1.0 / self.num_experts
        load_deviation = usage - target_load
        self.batch_load_deviation.copy_(load_deviation)

        # DeepSeek V3: Update bias to encourage balanced routing
        # Increase bias for underutilized experts, decrease for overutilized
        # bias_i -= gamma * deviation_i (negative sign: high load -> decrease bias -> fewer tokens)
        if update_global and self.use_bias_load_balance and self.training:
            self.expert_bias.add_(-self.bias_update_speed * load_deviation)

    def calc_router_loss(
            self,
            route_probs: Tensor,
            expert_indices: Tensor,
            batch_size: int = 1,
            seq_len: int = 1,
    ) -> Tensor:
        """Compute DeepSeek V3 style Complementary Sequence-Wise Auxiliary Loss.

        Computes load balance loss per sequence, then averages across sequences.
        This provides more stable gradients with less interference with primary loss.

        Args:
            route_probs: [n_tokens, num_experts] routing probabilities
            expert_indices: [n_tokens, num_experts_selected] selected expert indices
            batch_size: batch size for sequence-wise loss computation
            seq_len: sequence length for sequence-wise loss computation
        """
        loss = torch.zeros((), device=route_probs.device, dtype=route_probs.dtype)

        # DeepSeek V3: Complementary Sequence-Wise Auxiliary Loss
        if batch_size > 0 and seq_len > 0:
            probs_seq = route_probs.view(batch_size, seq_len, self.num_experts)
            indices_seq = expert_indices.view(batch_size, seq_len, self.num_experts_selected)

            # Count selections per expert per sequence
            # [batch_size, seq_len, num_experts_selected] -> [batch_size, num_experts]
            seq_expert_load = torch.zeros(
                batch_size, self.num_experts,
                device=route_probs.device, dtype=route_probs.dtype
            )

            for k in range(self.num_experts_selected):
                # [batch_size, seq_len]
                expert_k = indices_seq[:, :, k]
                # Scatter add to count
                seq_expert_load.scatter_add_(
                    dim=1,
                    index=expert_k,
                    src=torch.ones_like(expert_k, device=route_probs.device, dtype=route_probs.dtype)
                )

            # Normalize to get fraction per sequence
            seq_expert_load = seq_expert_load / (seq_len * self.num_experts_selected)

            # Per-sequence mean probability
            seq_mean_probs = probs_seq.mean(dim=1)  # [batch_size, num_experts]

            # Sequence-wise balance loss: N_e * sum_i(f_i * p_i) per sequence, then average
            seq_balance = self.num_experts * (seq_expert_load * seq_mean_probs).sum(dim=-1)
            loss = seq_balance.mean()

        return loss

    def forward(self, x: Tensor) -> tuple[Tensor, Optional[Tensor]]:
        b, l, d = x.shape
        x_flat = x.reshape(-1, d)

        # Router path in fp32 for numerical stability under amp/bf16
        device_type = "cuda" if x.is_cuda else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            # [b * l, num_expert] router logits
            logits = self.router(x_flat.to(dtype=torch.float32))

            # jitter noise in training (apply to logits to preserve probabilistic semantics)
            if self.training and self.router_jitter_noise > 0:
                noise = self.router_jitter_noise * torch.randn_like(logits)
                logits = logits + noise

            # Unbiased routing probabilities (used for weights/statistics/loss)
            if self.score_func == "sigmoid":
                raw = torch.sigmoid(logits)
                orig_scores = raw / raw.sum(dim=-1, keepdim=True).clamp_min(self.eps)
            else:
                orig_scores = torch.softmax(logits, dim=-1)

            # DeepSeek V3: Bias-based load balancing in LOGIT space
            biased_logits = logits
            if self.use_bias_load_balance:
                biased_logits = biased_logits + self.expert_bias.unsqueeze(0)

            # Biased routing probabilities (used for Top-K selection)
            if self.score_func == "sigmoid":
                raw_biased = torch.sigmoid(biased_logits)
                scores = raw_biased / raw_biased.sum(dim=-1, keepdim=True).clamp_min(self.eps)
            else:
                scores = torch.softmax(biased_logits, dim=-1)

        # [b * l, num_experts_selected] - selection based on biased probabilities
        top_k_indices = torch.topk(scores, k=self.num_experts_selected, dim=-1)[1]

        # Gather weights from unbiased probabilities for the selected experts
        top_k_probs = torch.gather(orig_scores, dim=-1, index=top_k_indices)

        # In sigmoid routing, per-expert scores are independent; normalize within selected experts
        # to keep mixture weights summing to 1.
        if self.score_func == "sigmoid":
            top_k_probs = top_k_probs / top_k_probs.sum(dim=-1, keepdim=True).clamp_min(self.eps)

        # Group routed tokens by expert, keeping the original token order within
        # each expert (including when expert dropout is enabled).
        flat_expert_ids = top_k_indices.reshape(-1)
        dispatch_order = torch.argsort(flat_expert_ids, stable=True)
        token_indices = torch.div(
            dispatch_order, self.num_experts_selected, rounding_mode="floor"
        )
        sorted_inputs = x_flat.index_select(0, token_indices)
        sorted_weights = top_k_probs.reshape(-1).index_select(0, dispatch_order)

        # One host transfer per layer replaces the per-expert mask synchronizations.
        # In this implementation num_experts counts ROUTED experts; shared experts
        # are separate and retain their original computation below.
        expert_counts = torch.zeros(
            self.num_experts, device=x.device, dtype=torch.long
        )
        expert_counts.scatter_add_(0, flat_expert_ids, torch.ones_like(flat_expert_ids))
        expert_sizes = expert_counts.cpu().tolist()
        expert_inputs = sorted_inputs.split(expert_sizes, dim=0)
        expert_weights = sorted_weights.split(expert_sizes, dim=0)

        weighted_outputs = []
        for expert, expert_input, expert_weight, size in zip(
                self.experts, expert_inputs, expert_weights, expert_sizes
        ):
            if size == 0:
                continue
            expert_output = expert(expert_input)
            weighted_outputs.append(
                (expert_output * expert_weight.to(dtype=expert_output.dtype).unsqueeze(-1))
                .to(dtype=x_flat.dtype)
            )

        # Every selected expert contribution is retained; no token capacity limit.
        routed_output = torch.zeros_like(x_flat)
        if weighted_outputs:
            routed_output.index_add_(0, token_indices, torch.cat(weighted_outputs, dim=0))

        # DeepSeek V2/V3: Shared experts process ALL tokens unconditionally
        if self.shared_experts is not None:
            shared_output = torch.zeros_like(x_flat)
            for shared_expert in self.shared_experts:
                shared_output = shared_output + shared_expert(x_flat)
            output = routed_output + shared_output
        else:
            output = routed_output

        # Update per-batch monitoring stats in both train/eval; only accumulate global counters during training.
        self.update_expert_statistics(
            orig_scores,
            top_k_indices,
            update_global=self.training
        )

        output = output.view(b, l, d)

        with torch.autocast(device_type=device_type, enabled=False):
            route_loss = self.calc_router_loss(
                orig_scores, top_k_indices, batch_size=b, seq_len=l
            )

        return output, route_loss

    @torch.no_grad()
    def sync_expert_bias(self) -> None:
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(self.expert_bias, op=torch.distributed.ReduceOp.AVG)

    def reset_expert_statistics(self):
        self.total_patch_count.zero_()
        self.expert_selection_counts.zero_()

        self.batch_expert_usage.zero_()
        self.batch_router_probs.zero_()
        self.batch_router_entropy.zero_()
        self.batch_top1_prob.zero_()
        self.batch_load_cv.zero_()
        self.batch_active_experts.zero_()

        # DeepSeek V3: Reset load deviation buffer
        self.batch_load_deviation.zero_()

    def reset_parameters(self, std_base: Optional[float], std_factor: float=1.0):
        init_std = std_base or (self.dim ** -0.5) / std_factor
        nn.init.trunc_normal_(self.router.weight, mean=0.0, std=init_std, a=-3 * init_std, b=3 * init_std)

        self.reset_expert_statistics()
        self.expert_bias.zero_()

        for expert in self.experts:
            expert.reset_parameters(std_base=std_base, std_factor=std_factor)

        if self.shared_experts is not None:
            for shared_expert in self.shared_experts:
                shared_expert.reset_parameters(std_base=std_base, std_factor=std_factor)


class DropPath(nn.Module):
    def __init__(self, drop_rate: float = 0.1):
        super().__init__()
        if not 0 <= drop_rate < 1:
            raise ValueError(f"drop_prob {drop_rate} is illegal, [0, 1）")
        self.drop_rate = drop_rate

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_rate == 0. or not self.training:
            return x

        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        survival_rate = 1 - self.drop_rate
        mask = torch.rand(shape, device=x.device) < survival_rate

        x = x * mask / survival_rate
        return x


class SelfBlock(nn.Module):
    def __init__(
            self,
            dim: int,
            attn: SelfAttention,
            ffn: FeedForward | MixtureOfExperts,
            drop_path_rate: float = 0.0,
    ):
        super().__init__()
        self.attn = attn
        self.ffn = ffn
        self.use_moe = isinstance(self.ffn, MixtureOfExperts)

        self.attn_norm = RMSNorm(dim)
        self.ffn_norm = RMSNorm(dim)
        self.attn_drop_path = DropPath(drop_path_rate) if drop_path_rate > 0. else nn.Identity()
        self.ffn_drop_path = DropPath(drop_path_rate) if drop_path_rate > 0. else nn.Identity()

    def forward(
            self,
            x: Tensor,
            rope: Optional[Tensor] = None,
            is_causal: bool = False,
            mask: Optional[Tensor] = None
    ) -> tuple[Tensor, Optional[Tensor]]:
        attn_out = self.attn(
            self.attn_norm(x),
            rope=rope,
            is_causal=is_causal,
            attn_mask=mask
        )
        h = x + self.attn_drop_path(attn_out)

        if self.use_moe:
            ffn_out, moe_aux_loss = self.ffn(self.ffn_norm(h))
        else:
            ffn_out = self.ffn(self.ffn_norm(h))
            moe_aux_loss = None

        out = h + self.ffn_drop_path(ffn_out)

        return out, moe_aux_loss

    def reset_parameters(self, std_base: Optional[float], std_factor: float=1.0):
        self.attn.reset_parameters(std_base, std_factor)
        self.attn_norm.reset_parameters()

        self.ffn.reset_parameters(std_base, std_factor)
        self.ffn_norm.reset_parameters()


class CrossBlock(nn.Module):
    def __init__(
            self,
            dim: int,
            attn: CrossAttention,
            ffn: FeedForward | MixtureOfExperts,
            drop_path_rate: float = 0.0,
    ):
        super().__init__()
        self.attn = attn
        self.ffn = ffn
        self.use_moe = isinstance(self.ffn, MixtureOfExperts)

        self.q_norm = RMSNorm(dim)
        self.kv_norm = RMSNorm(dim)
        self.ffn_norm = RMSNorm(dim)

        self.attn_drop_path = DropPath(drop_path_rate) if drop_path_rate > 0. else nn.Identity()
        self.ffn_drop_path = DropPath(drop_path_rate) if drop_path_rate > 0. else nn.Identity()

    def forward(
            self,
            q: Tensor,
            kv: Tensor,
            q_rope: Optional[Tensor]=None,
            kv_rope: Optional[Tensor]=None,
            is_causal: bool = False,
            mask: Optional[Tensor] = None
    ) -> tuple[Tensor, Optional[Tensor]]:
        norm_x = self.q_norm(q)
        norm_kv = self.kv_norm(kv)

        attn_out = self.attn(
            q=norm_x,
            kv=norm_kv,
            q_rope=q_rope,
            kv_rope=kv_rope,
            is_causal=is_causal,
            attn_mask=mask
        )
        h = q + self.attn_drop_path(attn_out)

        if self.use_moe:
            ffn_out, moe_aux_loss = self.ffn(self.ffn_norm(h))
        else:
            ffn_out = self.ffn(self.ffn_norm(h))
            moe_aux_loss = None

        out = h + self.ffn_drop_path(ffn_out)

        return out, moe_aux_loss

    def reset_parameters(self, std_base: Optional[float], std_factor: float=1.0):
        self.attn.reset_parameters(std_base, std_factor)
        self.q_norm.reset_parameters()
        self.kv_norm.reset_parameters()

        self.ffn.reset_parameters(std_base, std_factor)
        self.ffn_norm.reset_parameters()
