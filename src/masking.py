"""
Category masking for Track A logits.

Sets disallowed class logits to -1e9 so that:
  - softmax gives them ~0 probability
  - argmax never picks them
  - CrossEntropyLoss effectively ignores them

Used both in training (before the loss) and in prediction (before argmax).
"""

import torch


def apply_mask(logits, category_ids, mask_table):
    """Mask logits by category: disallowed classes get -1e9.

    Args:
        logits:       [B, num_classes] raw logits from a head
        category_ids: [B] integer tensor of category IDs (1–13)
        mask_table:   [14, num_classes] boolean tensor from taxonomy.py
                      (row 0 unused, True = allowed)

    Returns:
        masked_logits: [B, num_classes] with disallowed positions set to -1e9
    """
    # mask_table lives on CPU; move it to match logits device
    mask = mask_table.to(logits.device)

    # Gather the mask row for each sample's category
    allowed = mask[category_ids]  # [B, num_classes], True where allowed

    # Set disallowed logits to a large negative so softmax → ~0
    masked = logits.masked_fill(~allowed, -1e9)
    return masked
