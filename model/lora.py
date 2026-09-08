"""model.lora

LoRA (Low-Rank Adaptation) implementation for Former model.

This module provides a native PyTorch LoRA implementation supporting:
- nn.Linear layers in transformer blocks (attention projections, FFN layers)
- MoE FFN: shared experts' FFN layers (linear_in / linear_out only)

Notes:
- Routed experts (ffn.experts.*) remain excluded by default to avoid changing per-expert specialization.
- Router/gate/classifier/heads are excluded.

Reference: https://arxiv.org/abs/2106.09685
"""

import re
import logging

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class LoRALinear(nn.Module):
    """
    LoRA adapter for nn.Linear layers.
    
    Implements: h = W_0 * x + (B @ A) * x * (alpha / r)
    where W_0 is frozen, A and B are low-rank trainable matrices.
    """
    
    def __init__(
        self,
        original_linear: nn.Linear,
        r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.0,
    ):
        super().__init__()
        self.merged = False
        self.r = r
        self.lora_alpha = lora_alpha
        self.scaling = lora_alpha / r
        
        in_features = original_linear.in_features
        out_features = original_linear.out_features
        
        # Keep original linear layer (frozen)
        self.linear = original_linear
        
        # LoRA matrices
        self.lora_A = nn.Parameter(torch.zeros(r, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, r))
        
        # Dropout
        self.lora_dropout = nn.Dropout(p=lora_dropout) if lora_dropout > 0 else nn.Identity()
        
        # Initialize
        self.reset_lora_parameters()
    
    def reset_lora_parameters(self):
        """Initialize LoRA matrices: A with Kaiming, B with zeros."""
        nn.init.kaiming_uniform_(self.lora_A, a=5 ** 0.5)
        nn.init.zeros_(self.lora_B)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Original output
        if self.merged:
            return self.linear(x)
        result = self.linear(x)
        
        # LoRA output: (x @ A^T) @ B^T * scaling
        lora_out = self.lora_dropout(x)
        lora_out = F.linear(lora_out, self.lora_A)  # x @ A^T
        lora_out = F.linear(lora_out, self.lora_B)  # @ B^T
        lora_out = lora_out * self.scaling
        
        return result + lora_out

    def merge(self):
        """Merge LoRA weights into original linear weights."""
        if self.merged:
            return
        with torch.no_grad():
            merged_weight = self.linear.weight + (
                self.lora_B @ self.lora_A * self.scaling
            )
            self.linear.weight.copy_(merged_weight)
        self.merged = True

    def unmerge(self):
        """Unmerge LoRA weights from original linear weights."""
        if not self.merged:
            return
        with torch.no_grad():
            original_weight = self.linear.weight - (
                self.lora_B @ self.lora_A * self.scaling
            )
            self.linear.weight.copy_(original_weight)
        self.merged = False
    
    @property
    def weight(self):
        """For compatibility with code that accesses .weight"""
        return self.linear.weight
    
    @property
    def bias(self):
        """For compatibility with code that accesses .bias"""
        return self.linear.bias


# Patterns to identify Transformer block modules (for scope filtering)
# Note: Use (?:^|\.) to match either start of string or preceded by a dot
# This supports:
#   - Former: temporal_transformer.0...
#   - FormerMixedFinetune: encoder.temporal_transformer.0...
#   - DDP wrapped: module.encoder.temporal_transformer.0...
TRANSFORMER_BLOCK_PATTERNS = [
    r'(?:^|\.)blocks\.',                  # Generic blocks
    r'(?:^|\.)channel_qformer\.',         # Channel Q-Former
    r'(?:^|\.)channel_transformer\.',     # Channel Transformer
    r'(?:^|\.)temporal_transformer\.',    # Temporal Transformer
    r'(?:^|\.)anti_qformer\.',            # Decoder (anti q-former)
    r'(?:^|\.)decoder\.',                 # Generic decoder blocks (for tests / compatibility)
    r'(?:^|\.)time_first_branch\.',       # Fusion: time-first cross-attention branch
    r'(?:^|\.)ch_first_branch\.',         # Fusion: channel-first cross-attention branch
    # Note: MoE experts are explicitly excluded below, not included here
]

# Patterns to exclude from LoRA (router, classifier, MoE experts, etc.)
EXCLUDE_PATTERNS = [
    r'\.router\.',           # MoE router
    r'\.gate\.',             # MoE gate
    r'\.classifier',         # Classifier head
    r'\.head\.',             # Any head module
    r'\.pos_proj',           # Position projection
    r'\.channel_encoding',   # Channel encoding
    r'\.experts\.',          # MoE routed experts - exclude from LoRA
]


def _should_apply_lora(module_name: str, target_modules: list[str]) -> bool:
    """
    Check if LoRA should be applied to this module.
    
    Args:
        module_name: Full path name of the module
        target_modules: List of target module name patterns
        
    Returns:
        True if LoRA should be applied
    """
    # Check if in transformer blocks
    in_transformer = any(re.search(p, module_name) for p in TRANSFORMER_BLOCK_PATTERNS)
    if not in_transformer:
        return False
    
    module_base_name = module_name.split('.')[-1]

    # MoE shared experts: allow LoRA only on linear_in / linear_out.
    # This gives lightweight capacity without perturbing routing or per-expert specialization.
    if '.shared_experts.' in module_name:
        if module_base_name not in ('linear_in', 'linear_out'):
            return False
        # Still require the caller to opt-in via target_modules.
        return module_base_name in target_modules

    # Check if it should be excluded
    is_excluded = any(re.search(p, module_name) for p in EXCLUDE_PATTERNS)
    if is_excluded:
        return False

    # Check if matches target modules
    return module_base_name in target_modules


def inject_lora(
    model: nn.Module,
    target_modules: list[str],
    r: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.0,
    verbose: bool = False,
) -> tuple[nn.Module, list[str]]:
    """
    Inject LoRA adapters into target modules.
    
    Args:
        model: The model to inject LoRA into
        target_modules: List of module names to target (e.g., ['proj_q', 'proj_k', 'proj_v', 'proj_out', 'w1', 'w2', 'w3'])
        r: LoRA rank
        lora_alpha: LoRA alpha (scaling factor)
        lora_dropout: Dropout rate for LoRA
        verbose: Print injection details
        
    Returns:
        Tuple of (modified model, list of injected module names)
    """
    injected_modules = []
    
    # Collect all modules to replace
    replacements = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and _should_apply_lora(name, target_modules):
            replacements.append((name, module))
    
    # Apply replacements
    for name, module in replacements:
        # Navigate to parent module
        parts = name.split('.')
        parent = model
        for part in parts[:-1]:
            parent = getattr(parent, part)
        
        # Create LoRA wrapper
        lora_module = LoRALinear(
            original_linear=module,
            r=r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
        )
        
        # Replace module
        setattr(parent, parts[-1], lora_module)
        injected_modules.append(name)
        
        if verbose:
            logger.info(f"  Injected LoRA: {name} (in={module.in_features}, out={module.out_features})")
    
    if verbose or len(injected_modules) > 0:
        logger.info(f"LoRA injection complete: {len(injected_modules)} modules")
    
    return model, injected_modules


def get_lora_state_dict(model: nn.Module) -> dict:
    """
    Extract only LoRA parameters from model state dict.
    
    Args:
        model: Model with LoRA adapters
        
    Returns:
        State dict containing only LoRA parameters (lora_A, lora_B)
    """
    lora_state = {}
    for name, param in model.named_parameters():
        if 'lora_A' in name or 'lora_B' in name:
            lora_state[name] = param.detach().clone()
    return lora_state


def load_lora_state_dict(
    model: nn.Module,
    lora_state_dict: dict,
    strict: bool = True,
) -> tuple[list[str], list[str]]:
    """
    Load LoRA parameters into model.
    
    Args:
        model: Model with LoRA adapters
        lora_state_dict: State dict with LoRA parameters
        strict: Whether to require exact match
        
    Returns:
        Tuple of (missing_keys, unexpected_keys)
    """
    model_lora_keys = set()
    for name, _ in model.named_parameters():
        if 'lora_A' in name or 'lora_B' in name:
            model_lora_keys.add(name)
    
    loaded_keys = set(lora_state_dict.keys())
    missing = list(model_lora_keys - loaded_keys)
    unexpected = list(loaded_keys - model_lora_keys)
    
    if strict and (missing or unexpected):
        raise RuntimeError(
            f"LoRA state dict mismatch. Missing: {missing[:5]}... Unexpected: {unexpected[:5]}..."
        )
    
    # Load matching keys
    state_dict = model.state_dict()
    for key in loaded_keys & model_lora_keys:
        state_dict[key] = lora_state_dict[key]
    
    model.load_state_dict(state_dict, strict=False)
    
    return missing, unexpected


def freeze_non_lora_params(
    model: nn.Module,
    train_classifier: bool = True,
    train_fusion: bool = False,
) -> None:
    """
    Freeze all parameters except LoRA and optionally classifier/fusion.
    
    Args:
        model: Model with LoRA adapters
        train_classifier: Whether to keep classifier trainable
        train_fusion: Whether to keep fusion module trainable
        
    Note:
        - Supports DDP wrapped models (module.* prefix)
        - Uses precise pattern matching to avoid false positives
        - 'classifier' matches: classifier.*, classifiers.tuab.*, etc.
        - 'fusion' matches the entire fusion module including fusion_head
    """
    for name, param in model.named_parameters():
        is_lora = 'lora_A' in name or 'lora_B' in name
        
        # Use precise patterns to identify classifier parameters
        # Match: classifier.*, classifiers.*, *.classifier.*, *.classifiers.*
        is_classifier = _is_classifier_param(name)
        
        # Fusion module (includes fusion_head which is part of fusion)
        is_fusion = _is_fusion_param(name)
        
        if is_lora or (train_classifier and is_classifier) or (train_fusion and is_fusion):
            param.requires_grad = True
        else:
            param.requires_grad = False


def _is_classifier_param(name: str) -> bool:
    """
    Check if parameter belongs to classifier head.
    
    Matches:
        - classifier.mlp.hidden.0.weight
        - classifiers.tuab.mlp.output.weight
        - module.classifier.mlp.hidden.0.weight (DDP)
        
    Does NOT match:
        - encoder.some_classifier_like_name (substring match)
    """
    # Split by '.' and check if any component is 'classifier' or 'classifiers'
    parts = name.split('.')
    return 'classifier' in parts or 'classifiers' in parts


def _is_fusion_param(name: str) -> bool:
    """
    Check if parameter belongs to fusion module.
    
    Matches:
        - fusion.time_first_branch.0.attn.proj_q.weight
        - fusion.fusion_head.weight
        - module.fusion.* (DDP)
        
    Does NOT match:
        - encoder.some_fusion_like_name (substring match)
    """
    parts = name.split('.')
    return 'fusion' in parts


def get_lora_param_count(model: nn.Module) -> tuple[int, int]:
    """
    Count LoRA and total trainable parameters.
    
    Args:
        model: Model with LoRA adapters
        
    Returns:
        Tuple of (lora_params, total_trainable_params)
    """
    lora_params = 0
    total_trainable = 0
    
    for name, param in model.named_parameters():
        if param.requires_grad:
            total_trainable += param.numel()
            if 'lora_A' in name or 'lora_B' in name:
                lora_params += param.numel()
    
    return lora_params, total_trainable


def merge_lora_weights(model: nn.Module) -> nn.Module:
    """
    Merge LoRA weights into original linear layers for inference.
    
    This modifies the model in-place and removes LoRA adapters.
    
    Args:
        model: Model with LoRA adapters
        
    Returns:
        Model with merged weights (no LoRA modules)
    """
    for name, module in list(model.named_modules()):
        if isinstance(module, LoRALinear):
            module.merge()
    
    return model


def unmerge_lora_weights(model: nn.Module) -> nn.Module:
    """
    Reverse the merge operation (subtract LoRA contribution from weights).
    
    Note: This requires LoRA modules still exist. Call before merge_lora_weights
    if you want to be able to unmerge.
    
    Args:
        model: Model with LoRA adapters (not yet merged)
        
    Returns:
        Model with original weights restored
    """
    for module in model.modules():
        if isinstance(module, LoRALinear):
            module.unmerge()
    
    return model
