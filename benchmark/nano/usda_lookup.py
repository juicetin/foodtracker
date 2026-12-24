"""Shared target-free resolver. The only item inputs are a description and edible grams."""
from collections import defaultdict
from decimal import Context, Decimal, localcontext
from pathlib import Path
import json
import zipfile

import sr_legacy


def mass(value):
    if type(value) not in (Decimal, int, float):
        return None
    grams = Decimal(str(value))
    return grams if grams.is_finite() and grams > 0 else None


class Calculator:
    def __init__(self, reference):
        self.db = reference
        self.descriptions = defaultdict(list)
        for food in reference.foods.values():
            self.descriptions[food.description.casefold()].append(food)

    @classmethod
    def open(cls, archive: Path):
        pins = json.loads(Path(sr_legacy.__file__).with_suffix(".json").read_bytes())
        with zipfile.ZipFile(archive) as zipped:
            for member in pins["members"]:
                if zipped.namelist().count(pins["prefix"] + member) != 1:
                    raise ValueError("missing or duplicate USDA member")
        return cls(sr_legacy.load(archive))

    def catalog(self):
        return {str(key): {"name": field.name, "unit": field.unit}
                for key, field in sorted(self.db.fields.items())}

    def item(self, index, name, grams):
        candidates = self.descriptions.get(name.casefold(), ()) if isinstance(name, str) else ()
        status = "matched" if len(candidates) == 1 else "ambiguous" if candidates else "unmatched"
        weight = mass(grams)
        food = candidates[0] if status == "matched" else None
        audit = dict(index=index, name=name, grams=grams, status=status,
                     candidate_count=len(candidates), valid_mass=weight is not None,
                     fdc_id=food.fdc_id if food else None,
                     description=food.description if food else None, nutrients={})
        if food is not None:
            for key, field in sorted(self.db.fields.items()):
                obs = food.nutrients.get(key)
                value = obs.per_100g * weight / 100 if obs and weight is not None else None
                audit["nutrients"][str(key)] = dict(
                    unit=field.unit, per_100g=str(obs.per_100g) if obs else None,
                    derivation_id=obs.derivation_id if obs else None,
                    contribution=str(value) if value is not None else None)
        return audit

    def meal(self, ingredients):
        with localcontext(Context(prec=50)):
            items = [self.item(i, name, grams) for i, (name, grams) in enumerate(ingredients)]
            portions = [(item["fdc_id"], mass(item["grams"])) for item in items]
            totals = self.db.totals(portions)
            valid = sum((g for _, g in portions if g is not None), Decimal(0))
            matched = sum((g for food, g in portions if food is not None and g is not None),
                          Decimal(0))
            complete = bool(items) and all(food is not None and g is not None for food, g in portions)
            return dict(items=items, fully_resolved=complete, valid_grams=str(valid),
                        resolved_grams=str(matched),
                        totals={str(k): str(v) if v is not None else None
                                for k, v in sorted(totals.items())})
