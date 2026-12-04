"""
Taxonomy for Track A: sleeve_length and garment_length.

All value strings, index orders, category rules, and mask tensors live here.
Every other module imports from this file — never hard-code label strings elsewhere.
Matches DESIGN.md §3 exactly.
"""

import torch

# ---------------------------------------------------------------------------
# §3.1  Value lists — index order is fixed
# ---------------------------------------------------------------------------

SLEEVE_VALUES = ["sleeveless", "short", "elbow", "¾", "long"]  # 5 values, ¾ is Unicode U+00BE
LENGTH_VALUES = [
    "cropped", "waist", "above hip", "hip", "above knee",
    "knee", "midi", "maxi", "floor",
]  # 9 values

# Reverse lookup: string -> index
SLEEVE_TO_IDX = {v: i for i, v in enumerate(SLEEVE_VALUES)}
LENGTH_TO_IDX = {v: i for i, v in enumerate(LENGTH_VALUES)}

# ---------------------------------------------------------------------------
# §3.2  Category table — which values are allowed per category
# ---------------------------------------------------------------------------

CATEGORIES = {
    1:  ("short sleeve top",    ["short", "elbow"],             ["cropped", "waist", "above hip", "hip", "above knee", "knee"]),
    2:  ("long sleeve top",     ["¾", "long"],             ["cropped", "waist", "above hip", "hip", "above knee", "knee"]),
    3:  ("short sleeve outwear",["short", "elbow"],             ["hip", "above knee", "knee", "midi", "maxi", "floor"]),
    4:  ("long sleeve outwear", ["¾", "long"],             ["hip", "above knee", "knee", "midi", "maxi", "floor"]),
    5:  ("vest",                ["sleeveless"],                 ["cropped", "waist", "above hip", "hip", "above knee", "knee"]),
    6:  ("sling",               ["sleeveless"],                 ["cropped", "waist", "above hip", "hip"]),
    7:  ("shorts",              [],                             ["above knee", "knee"]),
    8:  ("trousers",            [],                             ["midi", "maxi", "floor"]),
    9:  ("skirt",               [],                             ["above knee", "knee", "midi", "maxi", "floor"]),
    10: ("short sleeve dress",  ["short", "elbow"],             ["above knee", "knee", "midi", "maxi", "floor"]),
    11: ("long sleeve dress",   ["¾", "long"],             ["above knee", "knee", "midi", "maxi", "floor"]),
    12: ("vest dress",          ["sleeveless"],                 ["above knee", "knee", "midi", "maxi", "floor"]),
    13: ("sling dress",         ["sleeveless"],                 ["above knee", "knee", "midi", "maxi", "floor"]),
}

# §3.3  Categories 7, 8, 9 have no sleeve — the key is omitted from the JSON
HAS_SLEEVE = {cat_id: len(sleeves) > 0 for cat_id, (_, sleeves, _) in CATEGORIES.items()}

# ---------------------------------------------------------------------------
# §3.3  Mask tensors — shape [14, num_values], row 0 unused
#
# mask[category_id][value_idx] == True  means that value is allowed.
# Row 0 is all-False padding so we can index directly by category_id (1–13).
# ---------------------------------------------------------------------------

def _build_mask(num_categories, value_list, get_allowed):
    """Build a boolean mask tensor [num_categories + 1, len(value_list)].

    Row 0 is padding (all False). Rows 1..num_categories are set from
    get_allowed(category_id), which returns a list of allowed value strings.
    """
    value_to_idx = {v: i for i, v in enumerate(value_list)}
    mask = torch.zeros(num_categories + 1, len(value_list), dtype=torch.bool)
    for cat_id in range(1, num_categories + 1):
        for val in get_allowed(cat_id):
            mask[cat_id, value_to_idx[val]] = True
    return mask


SLEEVE_MASK = _build_mask(
    13, SLEEVE_VALUES,
    lambda c: CATEGORIES[c][1],  # allowed sleeve values
)  # shape [14, 5]

LENGTH_MASK = _build_mask(
    13, LENGTH_VALUES,
    lambda c: CATEGORIES[c][2],  # allowed length values
)  # shape [14, 9]
