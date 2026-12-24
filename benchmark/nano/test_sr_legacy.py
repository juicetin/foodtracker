"""Synthetic arithmetic checks only. No USDA files, benchmark inputs or device."""
import unittest
from decimal import Decimal

from sr_legacy import Food, Nutrient, Observation, Reference


class SyntheticReference(unittest.TestCase):
    def setUp(self):
        self.db = Reference("synthetic", {
            1: Nutrient("Energy", "kcal"), 2: Nutrient("Energy", "kJ"),
            3: Nutrient("Trace", "µg"), 4: Nutrient("Other", "mg"),
        }, {
            10: Food(10, "Example, prepared", {
                1: Observation(Decimal("125.5"), None), 2: Observation(Decimal("525"), None),
                3: Observation(Decimal("0.3"), None), 4: Observation(Decimal("0"), 68),
            }),
            11: Food(11, "Example, raw", {1: Observation(Decimal("50"), None)}),
        }, {})

    def test_fractional_mass_and_distinct_units(self):
        self.assertEqual(self.db.totals([(10, 12.5)]),
                         {1: Decimal("15.6875"), 2: Decimal("65.625"), 3: Decimal("0.0375"), 4: 0})

    def test_missing_is_not_zero_or_partial(self):
        self.assertEqual(self.db.totals([(10, 100), (11, 50)]),
                         {1: Decimal("150.5"), 2: None, 3: None, 4: None})
        for items in ([], [(10, None)], [(10, 100), (None, 1)], [(999, 1)]):
            self.assertTrue(all(v is None for v in self.db.totals(items).values()))

    def test_no_preparation_guess_or_tie_break(self):
        self.assertIsNone(self.db.exact("Example"))
        self.assertEqual(self.db.exact("EXAMPLE, RAW").fdc_id, 11)
        self.db.foods[12] = Food(12, "Example, raw", {})
        self.assertIsNone(self.db.exact("Example, raw"))

    def test_invalid_mass(self):
        for grams in (-1, True, float("inf"), float("nan"), "one cup"):
            with self.assertRaises((TypeError, ValueError)):
                self.db.totals([(10, grams)])
