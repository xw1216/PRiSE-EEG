from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, model_validator

from common.conf import BaseModelArgs, BaseSetupArgs, BaseClassifierHeaderArgs
from common.type import PriorType


class FormerHeadArch(str, Enum):
    """Classification head architecture for Former model."""
    AVG_POOL = "avg_pool"           # Simple average pooling + MLP
    FLATTEN_MLP = "flatten_mlp"     # CSBrain-style: flatten(T*C*D) + large MLP
    DUAL_AVG_MLP = "dual_avg_mlp"   # Two-branch avg-pool + per-branch MLP + fusion

    SINGLE_STREAM = "single_stream" # Single-layer cross attention fusion
    DUAL_STREAM = "dual_stream"     # Two-layer cross attention fusion (default)


class FormerHybridHeadType(str, Enum):
    """Hybrid head mode for Former model."""
    FUSION_ONLY = "fusion_only"             # Only fusion path (path B)
    CLASSIFIER_ONLY = "classifier_only"     # Only classifier path (path A)
    HYBRID = "hybrid" # Fusion + classifier with learnable fusion


class FormerRereferenceMode(str, Enum):
    NONE = "none"
    AVERAGE = "average"
    CHANNEL = "channel"
    LAPLACIAN = "laplacian"


class FormerMissingReferencePolicy(str, Enum):
    SKIP = "skip"
    AVERAGE = "average"
    ERROR = "error"


class FormerPriorGroupingMode(str, Enum):
    PREDEFINED = "predefined"
    SHUFFLED = "shuffled"
    RANDOM = "random"


class FormerRereferenceArgs(BaseModel):
    mode: FormerRereferenceMode = FormerRereferenceMode.NONE
    reference_channel: str = "CZ"
    missing_reference_policy: FormerMissingReferencePolicy = FormerMissingReferencePolicy.SKIP
    laplacian_num_neighbors: int = Field(default=4, ge=1)

    @model_validator(mode='after')
    def normalize_reference_channel(self):
        self.reference_channel = self.reference_channel.strip().upper()
        return self


class FormerClassifierHeaderArgs(BaseClassifierHeaderArgs):
    """Classification head configuration for Former model.
    
    The head fields control which classification head architecture to use:
    - classifier_head_type: AVG_POOL or FLATTEN_MLP (path A)
    - fusion_head_type: SINGLE_STREAM or DUAL_STREAM (path B)
    - hybrid_mode: FUSION_ONLY / CLASSIFIER_ONLY / HYBRID
    """
    # Head type selection
    hybrid_mode: FormerHybridHeadType = FormerHybridHeadType.FUSION_ONLY
    classifier_head_type: FormerHeadArch = FormerHeadArch.AVG_POOL
    fusion_head_type: FormerHeadArch = FormerHeadArch.DUAL_STREAM

    # MLP common parameters (used by all heads)
    mlp_dropout: float = 0.1
    
    # Attention fusion parameters (for SINGLE_STREAM, DUAL_STREAM)
    attn_pool_mode: str = 'dual'  # 'time_first', 'channel_first', 'dual'
    n_head: int = 4
    n_kv_head: int = 2
    dim_head: int = 160
    attn_dropout_rate: float = 0.1
    ffn_dropout_rate: float = 0.1
    ffn_multiple_of: int = 256
    ffn_dim_multiplier: Optional[int] = 2
    
    # Hybrid head parameters
    hybrid_fusion_init_weight: float = 0.5  # Initial fusion weight for Path A (0~1)
    hybrid_flatten_hidden_scale: float = 0.5  # Scale factor for FLATTEN_MLP hidden dim (memory control)
    
    # Note: FLATTEN_MLP head uses fixed 3-layer structure based on dataset shape
    # Layer structure: (n_ch * n_patches * dim) -> (n_patches * dim) -> dim -> n_class

    @property
    def use_classifier(self) -> bool:
        return self.hybrid_mode in (
            FormerHybridHeadType.CLASSIFIER_ONLY,
            FormerHybridHeadType.HYBRID,
        )

    @property
    def use_fusion(self) -> bool:
        return (
            self.hybrid_mode in (
                FormerHybridHeadType.FUSION_ONLY,
                FormerHybridHeadType.HYBRID,
            )
            and self.fusion_head_type in (FormerHeadArch.SINGLE_STREAM, FormerHeadArch.DUAL_STREAM)
        )

    @property
    def use_montage_heads(self) -> bool:
        return self.use_classifier and self.classifier_head_type in (
            FormerHeadArch.FLATTEN_MLP,
            FormerHeadArch.DUAL_AVG_MLP,
        )


class FormerModelArgs(BaseModelArgs):
    n_query_channel_groups: int = 16
    n_query_dynamic_groups: int = 21
    use_query_dynamic: bool = True
    
    # Gumbel-Softmax query selection (finetune only)
    use_gumbel_query_selection: bool = False  # Enable Gumbel-Softmax selection for dynamic queries
    gumbel_top_k: int = 12  # Number of query groups to select
    gumbel_temperature_init: float = 1.0  # Initial temperature
    gumbel_temperature_min: float = 0.1  # Minimum temperature
    gumbel_temperature_decay: float = 0.95  # Decay rate per epoch

    n_layer_channel_qformer: int = 2
    n_layer_channel_tf: int = 8
    n_layer_temporal_tf: int = 8
    n_layer_decoder: int = 4
    tc_block_interleave: bool = True

    # When tc_block_interleave is enabled, temporal/channel blocks are executed in pairs.
    # This option allows skipping the LAST interleaved pair (one temporal + one channel SelfBlock)
    # for the CLS task only (i.e., forward_cls -> _forward_feature), outputting context earlier.
    cls_skip_last_tc_blocks: bool = False

    n_frame_st_corr: int = 8
    max_frame_diff_st_corr: int = 2

    frame_proj_dim: int = 64
    frame_proj_kernel_size: int = 9
    frame_proj_stride: int = 2
    frame_proj_padding: int = 4
    frame_proj_inter_ch: int = 16

    node_top_k: int = 8
    node_hidden_dim: int = 32
    
    # Dataset-conditioned projection for st_corr
    use_dataset_adapter: bool = False  # Enable dataset-specific adapters in st_corr

    max_drop_path_rate: float = 0.1
    prior_type: PriorType = PriorType.ALL
    prior_attn_bias: float = -1.0
    prior_grouping_mode: FormerPriorGroupingMode = FormerPriorGroupingMode.PREDEFINED
    prior_grouping_seed: int = 42

    rereference: FormerRereferenceArgs = Field(default_factory=FormerRereferenceArgs)

    use_moe: bool = False
    moe_num_experts: int = 8
    moe_num_experts_selected: int = 2
    moe_num_shared_experts: int | list[int] = 1  # Scalar or per-layer counts in actual execution order
    moe_router_jitter_noise: float = 0.0

    # DeepSeek V3 style auxiliary-loss-free load balancing
    moe_use_bias_load_balance: bool = True
    moe_bias_update_speed: float = 0.0001

    use_contrast: bool = False
    contrast_queue_size: int = 512
    contrast_momentum: float = 0.999
    contrast_temperature: float = 1.0

    classifier_args: FormerClassifierHeaderArgs = Field(default_factory=FormerClassifierHeaderArgs)

    # Visualization support
    grad_cam: bool = False
    t_sne: bool = False
    grad_cam_target: str = 'channel'

    @property
    def total_moe_ffn_layers(self) -> int:
        return (
            self.n_layer_channel_qformer
            + self.n_layer_channel_tf
            + self.n_layer_temporal_tf
            + self.n_layer_decoder
        )

    def get_moe_ffn_layer_names(self) -> list[str]:
        names = [
            f"channel_qformer.{idx}.ffn"
            for idx in range(self.n_layer_channel_qformer)
        ]

        if self.tc_block_interleave:
            for idx in range(self.n_layer_temporal_tf):
                names.append(f"temporal_transformer.{idx}.ffn")
                names.append(f"channel_transformer.{idx}.ffn")
        else:
            names.extend(
                f"channel_transformer.{idx}.ffn"
                for idx in range(self.n_layer_channel_tf)
            )
            names.extend(
                f"temporal_transformer.{idx}.ffn"
                for idx in range(self.n_layer_temporal_tf)
            )

        names.extend(
            f"anti_qformer.{idx}.ffn"
            for idx in range(self.n_layer_decoder)
        )
        return names

    def get_moe_shared_expert_counts(self) -> list[int]:
        layer_names = self.get_moe_ffn_layer_names()
        if isinstance(self.moe_num_shared_experts, int):
            return [self.moe_num_shared_experts for _ in layer_names]
        return list(self.moe_num_shared_experts)

    def get_moe_shared_expert_count_map(self) -> dict[str, int]:
        return dict(zip(self.get_moe_ffn_layer_names(), self.get_moe_shared_expert_counts()))

    @model_validator(mode='after')
    def validate_moe_shared_experts(self):
        if self.tc_block_interleave and self.n_layer_channel_tf != self.n_layer_temporal_tf:
            raise ValueError("tc_block_interleave requires n_layer_channel_tf == n_layer_temporal_tf")

        counts = self.get_moe_shared_expert_counts()
        if any(count < 0 for count in counts):
            raise ValueError("moe_num_shared_experts must be non-negative")

        expected = self.total_moe_ffn_layers
        if len(counts) != expected:
            layer_names = ", ".join(self.get_moe_ffn_layer_names())
            raise ValueError(
                "moe_num_shared_experts list length must match Former MoE FFN execution order "
                f"({expected} layers): {layer_names}"
            )

        return self


class FormerSetupArgs(BaseSetupArgs):
    model_type: str = 'former'
    pos_bank_ckpt_path: str = 'assets/ckpt/former/pos_bank.pt'

    model: FormerModelArgs = Field(default_factory=FormerModelArgs)
