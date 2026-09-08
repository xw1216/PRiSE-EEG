from __future__ import annotations

import numpy as np

from common.type import PriorType
from common.utils import ElectrodeSet
from model.conf import FormerPriorGroupingMode


def build_channel_prior_matrix(
    electrode_set: ElectrodeSet,
    prior_type: PriorType,
    grouping_mode: FormerPriorGroupingMode,
    seed: int,
) -> np.ndarray:
    base_matrix = np.asarray(electrode_set.get_prior_matrix(prior_type), dtype=bool)

    if grouping_mode == FormerPriorGroupingMode.PREDEFINED:
        return base_matrix.copy()

    rng = np.random.default_rng(seed)

    if grouping_mode == FormerPriorGroupingMode.SHUFFLED:
        permutation = rng.permutation(base_matrix.shape[1])
        return base_matrix[:, permutation]

    if grouping_mode == FormerPriorGroupingMode.RANDOM:
        random_matrix = np.zeros_like(base_matrix, dtype=bool)
        n_channels = base_matrix.shape[1]
        row_sizes = base_matrix.sum(axis=1).astype(int)
        for row_idx, row_size in enumerate(row_sizes):
            if row_size <= 0:
                continue
            selected = rng.choice(n_channels, size=min(row_size, n_channels), replace=False)
            random_matrix[row_idx, selected] = True
        return random_matrix

    raise ValueError(f"Unsupported prior grouping mode: {grouping_mode}")