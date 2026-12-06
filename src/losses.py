"""
Combined loss for Track A: masked sleeve CE + masked length CE.

Both logit sets are masked by category before the loss so the model
never gets penalised for predicting a disallowed class.
"""

import torch.nn as nn

from src.masking import apply_mask
from src.taxonomy import SLEEVE_MASK, LENGTH_MASK


def track_a_loss(sleeve_logits, length_logits, sleeve_idx, length_idx,
                 category_ids, label_smoothing=0.0):
    """Compute combined loss for both heads.

    Args:
        sleeve_logits: [B, 5] raw logits from sleeve head
        length_logits: [B, 9] raw logits from length head
        sleeve_idx:    [B] targets (0-4, or -100 for no-sleeve categories)
        length_idx:    [B] targets (0-8)
        category_ids:  [B] integer category IDs (1-13)
        label_smoothing: smoothing factor for CrossEntropyLoss (default 0)

    Returns:
        (total_loss, sleeve_loss, length_loss) — all scalar tensors
    """
    # Mask disallowed classes to -1e9 before computing loss
    masked_sleeve = apply_mask(sleeve_logits, category_ids, SLEEVE_MASK)
    masked_length = apply_mask(length_logits, category_ids, LENGTH_MASK)

    # ignore_index=-100: skips samples where sleeve doesn't apply (cats 7-9)
    sleeve_ce = nn.CrossEntropyLoss(ignore_index=-100,
                                    label_smoothing=label_smoothing)
    length_ce = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    sleeve_loss = sleeve_ce(masked_sleeve, sleeve_idx)
    length_loss = length_ce(masked_length, length_idx)

    total = sleeve_loss + length_loss
    return total, sleeve_loss, length_loss
