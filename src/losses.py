
"""
Combined loss for Track A: masked sleeve CE + weighted masked length CE.

Both logit sets are masked by category before computing the loss.
Garment-length class weights compensate for dataset imbalance.
"""

import torch
import torch.nn as nn

from src.masking import apply_mask
from src.taxonomy import SLEEVE_MASK, LENGTH_MASK


def track_a_loss(sleeve_logits, length_logits, sleeve_idx, length_idx,
                 category_ids, length_weights=None, label_smoothing=0.0):
    """Compute combined loss for both classification heads.

    Args:
        sleeve_logits: [B, 5] raw logits from sleeve head
        length_logits: [B, 9] raw logits from length head
        sleeve_idx:    [B] targets (0-4, or -100 when not applicable)
        length_idx:    [B] targets (0-8)
        category_ids:  [B] category IDs (1-13)
        length_weights: [9] optional garment-length class weights
        label_smoothing: Must remain 0.0 with the current masking implementation.

    Returns:
        (total_loss, sleeve_loss, length_loss)
    """

    if label_smoothing != 0.0:
        raise ValueError(
            "Label smoothing must be 0.0 with category masking. "
            "Category-aware label smoothing can be implemented separately."
        )

    # Mask disallowed classes
    masked_sleeve = apply_mask(sleeve_logits, category_ids, SLEEVE_MASK)
    masked_length = apply_mask(length_logits, category_ids, LENGTH_MASK)

    # Sleeve loss
    # Calculate only on samples where sleeve length is applicable.
    valid_sleeve = sleeve_idx != -100

    if valid_sleeve.any():
        sleeve_ce = nn.CrossEntropyLoss()
        sleeve_loss = sleeve_ce(masked_sleeve[valid_sleeve], sleeve_idx[valid_sleeve],)
    else:
        # Differentiable zero loss when the entire batch has no sleeve labels.
        sleeve_loss = sleeve_logits.sum() * 0.0

    # Move class weights to the correct device
    if length_weights is not None:
        length_weights = length_weights.to(length_logits.device)

    # Weighted garment-length loss
    length_ce = nn.CrossEntropyLoss(weight=length_weights)
    length_loss = length_ce(masked_length, length_idx)

    # Combined multi-task loss
    total_loss = sleeve_loss + length_loss

    return total_loss, sleeve_loss, length_loss
