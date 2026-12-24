"""Offline SR Legacy reference table. No model, file discovery or benchmark entry point."""
import csv
import hashlib
import io
import json
import zipfile
from collections import Counter
from dataclasses import dataclass
from decimal import Context, Decimal, localcontext
from pathlib import Path


@dataclass(frozen=True, slots=True)
class Observation:
    per_100g: Decimal
    derivation_id: int | None


@dataclass(frozen=True)
class Food:
    fdc_id: int
    description: str
    nutrients: dict[int, Observation]


@dataclass(frozen=True)
class Nutrient:
    name: str
    unit: str


@dataclass
class Reference:
    source_sha256: str
    fields: dict[int, Nutrient]
    foods: dict[int, Food]
    derivations: dict[int, str]

    def exact(self, description: str) -> Food | None:
        """Only a unique full description, including all preparation qualifiers."""
        matches = [food for food in self.foods.values()
                   if food.description.casefold() == description.casefold()]
        return matches[0] if len(matches) == 1 else None

    def totals(self, portions) -> dict[int, Decimal | None]:
        """Strict totals by nutrient ID in fields[id].unit. Input: (fdc_id, edible grams)."""
        rows = []
        for food_id, grams in portions:
            if grams is not None:
                if type(grams) not in (int, float, Decimal):
                    raise TypeError("grams must be a number or None")
                grams = Decimal(str(grams))
                if not grams.is_finite() or grams < 0:
                    raise ValueError("invalid edible mass")
            food = self.foods.get(food_id) if type(food_id) is int else None
            if food is None or grams is None:
                return dict.fromkeys(self.fields)
            rows.append((food, grams))

        result = dict.fromkeys(self.fields)
        if not rows:
            return result
        # Fixed precision independent of the calling process; no per-item rounding.
        with localcontext(Context(prec=50)):
            for nutrient_id in self.fields:
                total = Decimal(0)
                for food, grams in rows:
                    if nutrient_id not in food.nutrients:
                        break
                    total += food.nutrients[nutrient_id].per_100g * grams / 100
                else:
                    result[nutrient_id] = total
        return result


def checked(data, expected):
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("SR Legacy data pin mismatch")
    return data


def load(archive: Path) -> Reference:
    """Read the pinned local ZIP into a sparse index without extracting or updating it."""
    pins = json.loads(Path(__file__).with_suffix(".json").read_bytes())
    inventory = checked(Path(__file__).with_name("sr_legacy_inventory.csv").read_bytes(),
                        pins["inventory_sha256"])
    catalog = {int(row["nutrient_id"]): row
               for row in csv.DictReader(io.StringIO(inventory.decode("utf-8")))}
    if pins["basis_grams"] != 100:
        raise ValueError("unexpected mass basis")
    with zipfile.ZipFile(io.BytesIO(checked(archive.read_bytes(), pins["sha256"]))) as source:
        def rows(name):
            data = checked(source.read(pins["prefix"] + name), pins["members"][name])
            yield from csv.DictReader(io.TextIOWrapper(io.BytesIO(data), encoding="utf-8-sig"))

        foods = {int(row["fdc_id"]): Food(int(row["fdc_id"]), row["description"], {})
                 for row in rows("food.csv") if row["data_type"] == "sr_legacy_food"}
        derivations = {int(row["id"]): row["description"]
                       for row in rows("food_nutrient_derivation.csv")}
        fields = {}
        for row in rows("nutrient.csv"):
            key = int(row["id"])
            if key in catalog:
                if any(row[k] != catalog[key][k] for k in ("name", "unit_name")):
                    raise ValueError("nutrient identity mismatch")
                fields[key] = Nutrient(row["name"], pins["units"][row["unit_name"]])
        counts = Counter()
        for row in rows("food_nutrient.csv"):
            food = foods[int(row["fdc_id"])]
            key = int(row["nutrient_id"])
            if key not in fields or key in food.nutrients:
                raise ValueError("unknown or duplicate nutrient")
            amount = Decimal(row["amount"])
            if not amount.is_finite() or amount < 0:
                raise ValueError("invalid source amount")
            code = row["derivation_id"]
            food.nutrients[key] = Observation(amount, int(code) if code else None)
            counts[key] += 1
        if (len(foods) != pins["foods"] or sum(counts.values()) != pins["observations"]
                or counts != {k: int(row["present"]) for k, row in catalog.items()}):
            raise ValueError("incomplete source")
    return Reference(pins["sha256"], fields, foods, derivations)
