from __future__ import annotations

from torch import IntTensor, Tensor
import torch

from common.utils import ElectrodeSet
from model.conf import (
    FormerMissingReferencePolicy,
    FormerRereferenceArgs,
    FormerRereferenceMode,
)


def _resolve_reference_position(
    chs_sample: Tensor,
    reference_channel: str,
    electrode_set: ElectrodeSet,
) -> int | None:
    global_index = electrode_set.electrode_dict.get(reference_channel)
    if global_index is None:
        return None

    matches = torch.nonzero(chs_sample == global_index, as_tuple=False)
    if matches.numel() == 0:
        return None
    return int(matches[0].item())


def _apply_average_reference(sample: Tensor) -> Tensor:
    return sample - sample.mean(dim=0, keepdim=True)


def _apply_laplacian_reference(
    sample: Tensor,
    chs_sample: Tensor,
    pos_bank: Tensor,
    num_neighbors: int,
) -> Tensor:
    if sample.shape[0] <= 1:
        return sample

    k = min(int(num_neighbors), sample.shape[0] - 1)
    if k <= 0:
        return sample

    positions = pos_bank[chs_sample].to(device=sample.device, dtype=torch.float32)
    distances = torch.cdist(positions, positions)
    distances.fill_diagonal_(float("inf"))

    neighbor_indices = torch.topk(distances, k=k, dim=1, largest=False).indices
    neighbor_mean = sample[neighbor_indices].mean(dim=1)
    return sample - neighbor_mean


def apply_runtime_rereference(
    x: Tensor,
    chs: IntTensor,
    cfg: FormerRereferenceArgs,
    electrode_set: ElectrodeSet,
    pos_bank: Tensor,
) -> tuple[Tensor, dict[str, int]]:
    stats = {
        "applied": 0,
        "missing_reference": 0,
        "fallback_average": 0,
        "skipped": 0,
    }

    if cfg.mode == FormerRereferenceMode.NONE or x.numel() == 0:
        return x, stats

    if cfg.mode == FormerRereferenceMode.AVERAGE:
        stats["applied"] = int(x.shape[0])
        return x - x.mean(dim=1, keepdim=True), stats

    out = x.clone()
    for batch_idx in range(out.shape[0]):
        sample = out[batch_idx]
        chs_sample = chs[batch_idx]

        if cfg.mode == FormerRereferenceMode.CHANNEL:
            ref_pos = _resolve_reference_position(chs_sample, cfg.reference_channel, electrode_set)
            if ref_pos is None:
                stats["missing_reference"] += 1

                if cfg.missing_reference_policy == FormerMissingReferencePolicy.ERROR:
                    available = electrode_set.get_electrodes_name(chs_sample.detach().cpu().tolist())
                    raise ValueError(
                        f"Reference channel {cfg.reference_channel} is unavailable. Available channels: {available}"
                    )

                if cfg.missing_reference_policy == FormerMissingReferencePolicy.AVERAGE:
                    out[batch_idx] = _apply_average_reference(sample)
                    stats["applied"] += 1
                    stats["fallback_average"] += 1
                else:
                    stats["skipped"] += 1
                continue

            reference = sample[ref_pos:ref_pos + 1]
            out[batch_idx] = sample - reference
            stats["applied"] += 1
            continue

        if cfg.mode == FormerRereferenceMode.LAPLACIAN:
            out[batch_idx] = _apply_laplacian_reference(
                sample,
                chs_sample,
                pos_bank,
                cfg.laplacian_num_neighbors,
            )
            stats["applied"] += 1
            continue

        raise ValueError(f"Unsupported rereference mode: {cfg.mode}")

    return out, stats