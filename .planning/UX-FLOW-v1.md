---
title: "Tastimate UX Flow — v1"
date: 2026-03-23
tags:
  - tastimate
  - ux-design
  - user-flows
  - spec
---

# Tastimate UX Flow — v1

> [!abstract] Purpose
> Source of truth for Tastimate's navigation structure and user flows. Iterate on this until final, then use as spec for implementation.

## Current Issues (driving this redesign)

1. Home screen tap on diary item triggers re-log directly (no context menu)
2. Add food screen missing barcode option (only photo-related)
3. No way to copy/repeat meals from previous days
4. Diary item long press crashes instead of showing actions

## Design Principles

Based on [[UX Research - Competitor Analysis]]:

1. **Diary IS the home screen** — industry consensus
2. **Tap = detail, long press = actions** — Android convention
3. **Barcode always visible** when adding food
4. **Speed of logging** — minimize taps to log
5. **Adherence-neutral** — no shame, no red zones

---

## Navigation Structure

```mermaid
graph TD
    subgraph "Bottom Navigation"
        NAV_TODAY["Today\n(Diary)"]
        NAV_ADD["+ Add\n(FAB)"]
        NAV_INSIGHTS["Insights"]
        NAV_PROFILE["Profile"]
    end

    NAV_TODAY --> DIARY["Diary Screen"]
    NAV_ADD --> ADD_FLOW["Add Food Flow"]
    NAV_INSIGHTS --> INSIGHTS["Insights Screen"]
    NAV_PROFILE --> PROFILE["Profile & Settings"]
```

---

## Screen: Today (Diary) — Home Screen

```mermaid
flowchart TD
    subgraph DIARY["Today's Diary"]
        HEADER["Header\n📊 Remaining Cal | P ░░ | C ░░ | F ░░"]
        DATE_NAV["◀ Mar 22 | Today | Mar 24 ▶"]

        subgraph MEALS["Meal Groups"]
            BF["🌅 Breakfast — 450 kcal"]
            BF_ITEMS["  Oatmeal w/ berries  320 kcal\n  Coffee w/ milk       130 kcal"]
            LN["☀️ Lunch — 680 kcal"]
            LN_ITEMS["  Chicken salad       520 kcal\n  Apple                 95 kcal\n  Sparkling water       65 kcal"]
            DN["🌙 Dinner — empty"]
            SN["🍿 Snacks — empty"]
        end

        BF --> BF_ITEMS
        LN --> LN_ITEMS
    end

    HEADER --> DATE_NAV --> MEALS
```

### Interactions

| Element | Tap | Long Press |
|---------|-----|------------|
| **Date header** | Calendar picker | — |
| **Meal group header** (e.g. "Breakfast") | Expand/collapse items | Three-dot menu: Copy from date, Copy yesterday's, Save as meal |
| **Food item** | Bottom sheet: nutritional detail + edit | Context menu (see below) |
| **"+" on meal group** | Add Food screen (pre-selects meal) | — |
| **Camera FAB** | Camera → AI scan flow | — |

### Long Press Context Menu (on food item)

```
┌─────────────────────────┐
│  Chicken Salad          │
├─────────────────────────┤
│  📋 Copy to clipboard   │
│  📅 Copy to another day │
│  🔄 Move to other meal  │
│  ⭐ Save as favorite    │
│  🗑️ Delete              │
└─────────────────────────┘
```

---

## Screen: Add Food

Opened via "+" on any meal group, or via the center FAB.

```mermaid
flowchart TD
    subgraph ADD["Add Food Screen"]
        SEARCH["🔍 Search food...  📷  🎤  ▦"]

        subgraph TABS["Quick Access Tabs"]
            TAB_RECENT["Recent"]
            TAB_FREQUENT["Frequent"]
            TAB_FAVORITES["Favorites"]
            TAB_RECIPES["My Recipes"]
        end

        subgraph ACTIONS["Entry Methods"]
            SCAN_PHOTO["📸 Scan Photo"]
            SCAN_BARCODE["▦ Scan Barcode"]
            QUICK_ADD["⚡ Quick Add Macros"]
            GALLERY["🖼️ From Gallery"]
        end
    end

    SEARCH --> TABS
    SEARCH --> ACTIONS
```

### Search Bar Icons (always visible)

| Icon | Position | Action |
|------|----------|--------|
| 🔍 | Left | Text search (auto-focus) |
| 📷 | Right-1 | Camera: take photo for AI scan |
| 🎤 | Right-2 | Voice describe meal |
| ▦ | Right-3 | Barcode scanner |

### Quick Access Tabs

- **Recent**: Last 20 logged items, most recent first
- **Frequent**: Time-of-day-aware (show breakfast foods in morning)
- **Favorites**: User-saved foods with preferred portions
- **My Recipes**: Saved custom recipes

---

## Flow: AI Photo Scan

```mermaid
flowchart TD
    CAPTURE["📸 Capture / Gallery Select"] --> PROCESSING["⏳ On-device AI\n(Gemini Nano)"]
    PROCESSING --> RESULTS["Results Screen"]

    subgraph RESULTS_DETAIL["Results Screen"]
        R_PHOTO["Photo thumbnail"]
        R_DISHES["Identified dishes:"]
        R_D1["🍛 Chicken Curry  —  480 kcal\n   P 32g  C 28g  F 22g"]
        R_D1_ING["   ├ chicken breast  150g  248 kcal\n   ├ curry sauce     80g   142 kcal\n   └ rice            100g   90 kcal"]
        R_D2["🥗 Side Salad  —  85 kcal\n   P 3g  C 8g  F 4g"]
        R_MEAL_SELECT["Meal: [Lunch ▼]"]
        R_LOG["[ Log Meal ]"]
    end

    R_DISHES --> R_D1 --> R_D1_ING
    R_DISHES --> R_D2
    R_D1_ING --> R_MEAL_SELECT --> R_LOG
```

### Result Item Interactions

| Element | Tap | Action |
|---------|-----|--------|
| Dish name | Edit dish name | Text input |
| Ingredient row | Edit ingredient | Portion slider + swap/delete |
| "+" below ingredients | Add missing ingredient | Search sheet |
| Meal selector | Change target meal | Dropdown |
| Log Meal button | Save to diary | Navigate to diary |

---

## Flow: Barcode Scan

```mermaid
flowchart LR
    SCAN["▦ Open Scanner"] --> CAMERA["Camera viewfinder\nwith barcode overlay"]
    CAMERA --> MATCH{"Match\nfound?"}
    MATCH -->|Yes| PRODUCT["Product Detail\n+ Set portion"]
    MATCH -->|No| SEARCH["Fallback to\ntext search"]
    PRODUCT --> LOG["Log to diary"]
```

---

## Flow: Item Detail (Bottom Sheet)

Opened when tapping a food item in the diary.

```
┌─────────────────────────────────────┐
│  Chicken Salad          ⭐  🗑️  ✏️ │
│  Logged at 12:34 PM                 │
├─────────────────────────────────────┤
│  Total: 520 kcal                    │
│  P 38g  ·  C 22g  ·  F 28g         │
├─────────────────────────────────────┤
│  Ingredients:                       │
│  ┌─────────────────────────────┐    │
│  │ Grilled chicken    180g     │    │
│  │ 280 kcal P42 C0 F12        │    │
│  ├─────────────────────────────┤    │
│  │ Mixed greens       100g     │    │
│  │ 25 kcal  P2 C4 F0          │    │
│  ├─────────────────────────────┤    │
│  │ Caesar dressing     30g     │    │
│  │ 165 kcal P1 C2 F18         │    │
│  ├─────────────────────────────┤    │
│  │ Croutons            20g     │    │
│  │ 50 kcal  P1 C8 F2          │    │
│  └─────────────────────────────┘    │
│  [+ Add ingredient]                 │
├─────────────────────────────────────┤
│  ▸ Show micronutrients              │
│  ▸ Nutrition source: USDA           │
│  ▸ View photo                       │
└─────────────────────────────────────┘
```

---

## Revision Log

| Version | Date | Changes |
|---------|------|---------|
| v1 | 2026-03-23 | Initial flow based on competitor analysis |
