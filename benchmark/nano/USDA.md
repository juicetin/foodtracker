# Shared USDA reference — source audit, 2026-12-24

US Department of Agriculture, Agricultural Research Service. FoodData Central,
[SR Legacy, final April 2018 release](https://fdc.nal.usda.gov/download-datasets).
USDA describes the data as [public domain, CC0 1.0](https://fdc.nal.usda.gov/api-guide).
The existing `knowledge-graph/data/sr_legacy.zip` in the local primary checkout
and the response from the official CSV URL had identical SHA-256 and size
(6,074,592 bytes). `sr_legacy.json` pins that ZIP, individual members, field
IDs, units and the inventory. Supply the ZIP explicitly; there is no download
or automatic fallback. Do not use the reduced 14-field CSV or energy-only TSV.

The ZIP's “Download & API Field Descriptions” workbook defines `food_nutrient.amount`
as the amount per 100 g of food in the unit specified by `nutrient`. Use edible
grams of that exact prepared food. No raw/cooked, volume, refuse or yield inference.
The generic reference is keyed by FDC ID, then nutrient ID. Use a unique complete
description or an independently established exact ID. An unresolved ingredient
or mass makes totals unknown; a missing component amount affects only that nutrient.
Never drop unresolved portions or report partial sums as complete.

`sr_legacy_inventory.csv` is the source audit: count `food_nutrient.csv` rows
by nutrient ID, join names and units from `nutrient.csv`, count numeric zeros and
derivation 68 separately. There are 7,793 foods, 644,125 distinct food/nutrient
pairs, 149 populated fields out of 474 definitions. The 175,731 explicit zeros
include 57,711 USDA assumed zeros (derivation 68). Absence has no numeric value.
The source contains analytical, calculated and imputed amounts; a present amount
is not proof of laboratory measurement. Preserve the source derivation ID even
when scaling. A missing derivation does not invalidate an explicit amount.

Keep energy in kcal (1008) separate from kJ (1062); do not combine vitamin IU,
mass and activity equivalents, total and component lipids, or sugars and carbs.
Field coverage is not uniform. Count unknowns individually. Scale each amount
by `grams / 100` and retain decimal precision until output formatting.

## Handoff

The exploratory tuning authorization is separate from the independent public
gate and V1 exception. Follow the benchmark host's `OPERATIONS.md`. Only its
`explore_nano.py v2` may launch the offline replay. It invokes the pinned
`sr_legacy.py` directly; no device or independent replay command. The companion
`usda_lookup.py` illustrates the item audit and is not a second scoring path.
`v2_sources.json` records evidence identities, not food names or targets.
Payload digests cover the exact UTF-8 `nano_rows.payload` strings. The host
verifies and supplies original records; `v2_plan.json` pins comparison rules.
Do not launch from the source index alone. Commit and push before build or test.

Keep V1 receipts immutable. Require publication of each stage before the next.
For replay retain the original run ID, full implementation SHA, raw record
digest, exact item names and masses, and independent calculator commit, source
digest, FDC IDs, units and missingness. Preserve original exposure and split
restrictions. Do not treat unreceipted, truncated or missing inputs as complete.
