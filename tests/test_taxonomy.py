"""
Tests for src/taxonomy.py — checks every row of DESIGN.md §3.2.

Run with: python -m pytest tests/test_taxonomy.py -v
"""

import pytest
from src.taxonomy import (
    SLEEVE_VALUES, LENGTH_VALUES,
    SLEEVE_TO_IDX, LENGTH_TO_IDX,
    CATEGORIES, HAS_SLEEVE,
    SLEEVE_MASK, LENGTH_MASK,
)


class TestValueLists:
    def test_sleeve_count(self):
        assert len(SLEEVE_VALUES) == 5

    def test_length_count(self):
        assert len(LENGTH_VALUES) == 9

    def test_sleeve_order(self):
        assert SLEEVE_VALUES == ["sleeveless", "short", "elbow", "¾", "long"]

    def test_length_order(self):
        assert LENGTH_VALUES == [
            "cropped", "waist", "above hip", "hip", "above knee",
            "knee", "midi", "maxi", "floor",
        ]

    def test_reverse_lookups_consistent(self):
        for i, v in enumerate(SLEEVE_VALUES):
            assert SLEEVE_TO_IDX[v] == i
        for i, v in enumerate(LENGTH_VALUES):
            assert LENGTH_TO_IDX[v] == i


class TestMaskShapes:
    def test_sleeve_mask_shape(self):
        assert SLEEVE_MASK.shape == (14, 5)

    def test_length_mask_shape(self):
        assert LENGTH_MASK.shape == (14, 9)

    def test_row_zero_all_false(self):
        """Row 0 is unused padding — must be all False."""
        assert not SLEEVE_MASK[0].any()
        assert not LENGTH_MASK[0].any()


class TestNoSleeveCategories:
    """Categories 7 (shorts), 8 (trousers), 9 (skirt) have no sleeve."""

    @pytest.mark.parametrize("cat_id", [7, 8, 9])
    def test_has_sleeve_false(self, cat_id):
        assert HAS_SLEEVE[cat_id] is False

    @pytest.mark.parametrize("cat_id", [7, 8, 9])
    def test_sleeve_mask_all_false(self, cat_id):
        assert not SLEEVE_MASK[cat_id].any(), (
            f"Category {cat_id} should have no allowed sleeve values"
        )

    @pytest.mark.parametrize("cat_id", [1, 2, 3, 4, 5, 6, 10, 11, 12, 13])
    def test_has_sleeve_true(self, cat_id):
        assert HAS_SLEEVE[cat_id] is True


class TestEveryCategory:
    """Check every row of §3.2: allowed values match the mask exactly."""

    # (cat_id, expected_sleeve_values, expected_length_values)
    EXPECTED = [
        (1,  ["short", "elbow"],    ["cropped", "waist", "above hip", "hip", "above knee", "knee"]),
        (2,  ["¾", "long"],    ["cropped", "waist", "above hip", "hip", "above knee", "knee"]),
        (3,  ["short", "elbow"],    ["hip", "above knee", "knee", "midi", "maxi", "floor"]),
        (4,  ["¾", "long"],    ["hip", "above knee", "knee", "midi", "maxi", "floor"]),
        (5,  ["sleeveless"],        ["cropped", "waist", "above hip", "hip", "above knee", "knee"]),
        (6,  ["sleeveless"],        ["cropped", "waist", "above hip", "hip"]),
        (7,  [],                    ["above knee", "knee"]),
        (8,  [],                    ["midi", "maxi", "floor"]),
        (9,  [],                    ["above knee", "knee", "midi", "maxi", "floor"]),
        (10, ["short", "elbow"],    ["above knee", "knee", "midi", "maxi", "floor"]),
        (11, ["¾", "long"],    ["above knee", "knee", "midi", "maxi", "floor"]),
        (12, ["sleeveless"],        ["above knee", "knee", "midi", "maxi", "floor"]),
        (13, ["sleeveless"],        ["above knee", "knee", "midi", "maxi", "floor"]),
    ]

    @pytest.mark.parametrize("cat_id,expected_sleeves,expected_lengths", EXPECTED)
    def test_sleeve_mask_matches(self, cat_id, expected_sleeves, expected_lengths):
        """Allowed sleeve values in the mask match §3.2 exactly."""
        allowed_indices = {SLEEVE_TO_IDX[v] for v in expected_sleeves}
        for idx in range(len(SLEEVE_VALUES)):
            assert SLEEVE_MASK[cat_id, idx].item() == (idx in allowed_indices), (
                f"Category {cat_id}, sleeve '{SLEEVE_VALUES[idx]}': "
                f"mask says {SLEEVE_MASK[cat_id, idx].item()}, expected {idx in allowed_indices}"
            )

    @pytest.mark.parametrize("cat_id,expected_sleeves,expected_lengths", EXPECTED)
    def test_length_mask_matches(self, cat_id, expected_sleeves, expected_lengths):
        """Allowed length values in the mask match §3.2 exactly."""
        allowed_indices = {LENGTH_TO_IDX[v] for v in expected_lengths}
        for idx in range(len(LENGTH_VALUES)):
            assert LENGTH_MASK[cat_id, idx].item() == (idx in allowed_indices), (
                f"Category {cat_id}, length '{LENGTH_VALUES[idx]}': "
                f"mask says {LENGTH_MASK[cat_id, idx].item()}, expected {idx in allowed_indices}"
            )

    @pytest.mark.parametrize("cat_id,expected_sleeves,expected_lengths", EXPECTED)
    def test_at_least_one_length_allowed(self, cat_id, expected_sleeves, expected_lengths):
        """Every category must allow at least one garment length."""
        assert LENGTH_MASK[cat_id].any(), f"Category {cat_id} has no allowed lengths"
