#!/usr/bin/env python3
"""
Eval Chrome's built-in Gemini Nano (multimodal) on the labeled food dataset.

Connects over CDP to the RUNNING windowed Chrome (started separately with
--remote-debugging-port=9223), so eligibility checks run in a real GPU session.

Usage:
    python3 eval_nano_chrome_cdp.py [--prompt v5] [--limit N] [--out results.json]
"""
import argparse
import base64
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from food_metric import score_detailed

DATASET_DIR = Path(__file__).parent / "dataset"
FOOD_PROMPT = (
    'Look at this food photo. First identify each dish, then list ingredients with gram estimates.\n'
    'Return only valid JSON:\n'
    '{"dishes":[{"name":string,"cuisine":string,"ingredients":[{"name":string,"amount_g":number}]}]}\n'
    'For weights: a standard dinner plate is ~25cm, a cup is ~240ml, a fist-sized portion is ~150g.\n'
    '\n'
    'Examples:\n'
    'Fried rice → {"dishes":[{"name":"fried rice","cuisine":"Asian","ingredients":[{"name":"cooked white rice","amount_g":250},{"name":"chicken","amount_g":80},{"name":"soy sauce","amount_g":20},{"name":"green onion","amount_g":10},{"name":"egg","amount_g":50},{"name":"sesame oil","amount_g":5}]}]}\n'
    'Ramen → {"dishes":[{"name":"ramen","cuisine":"Japanese","ingredients":[{"name":"ramen noodles","amount_g":200},{"name":"pork broth","amount_g":350},{"name":"chashu pork","amount_g":80},{"name":"soft-boiled egg","amount_g":50},{"name":"nori seaweed","amount_g":5},{"name":"green onion","amount_g":10}]}]}\n'
    'Salad → {"dishes":[{"name":"greek salad","cuisine":"Mediterranean","ingredients":[{"name":"frisee lettuce","amount_g":60},{"name":"feta cheese","amount_g":50},{"name":"cherry tomatoes","amount_g":40},{"name":"kalamata olives","amount_g":25},{"name":"red bell pepper","amount_g":30},{"name":"olive oil","amount_g":10}]}]}'
)

JS_MM = """async ([b64, mime, prompt, maxTokens]) => {
    const binary = atob(b64);
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
    const blob = new Blob([bytes], {type: mime});
    const bitmap = await createImageBitmap(blob);
    const s = await LanguageModel.create({expectedInputs: [{type: "image"}]});
    const r = await s.prompt([{role: "user", content: [
        {type: "image", value: bitmap},
        {type: "text", value: prompt},
    ]}], {maxTokens});
    s.destroy();
    return r;
}"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=str(Path(__file__).parent / "grid_results_nano4_chrome.json"))
    ap.add_argument("--max-tokens", type=int, default=1024)
    args = ap.parse_args()

    from playwright.sync_api import sync_playwright

    pw = sync_playwright().start()
    browser = pw.chromium.connect_over_cdp("http://127.0.0.1:9223")
    ctx = browser.contexts[0]
    page = ctx.pages[0] if ctx.pages else ctx.new_page()
    page.bring_to_front()

    avail = page.evaluate(
        "async () => await LanguageModel.availability()"
    )
    print(f"availability: {avail}", flush=True)
    if avail != "available":
        print("Model not available — aborting", flush=True)
        sys.exit(2)

    items = sorted(DATASET_DIR.glob("*.json"))
    if args.limit:
        items = items[: args.limit]
    print(f"evaluating {len(items)} items", flush=True)

    results = []
    for i, item_path in enumerate(items):
        gt = json.loads(item_path.read_text())
        img_path = (DATASET_DIR / gt["image"]).resolve()
        if not img_path.exists():
            print(f"[{i}] MISSING image {img_path}", flush=True)
            continue
        b64 = base64.b64encode(img_path.read_bytes()).decode()
        mime = "image/png" if img_path.suffix.lower() == ".png" else "image/jpeg"
        t0 = time.time()
        try:
            raw = page.evaluate(JS_MM, [b64, mime, FOOD_PROMPT, args.max_tokens])
            dur = time.time() - t0
        except Exception as e:
            raw = f"ERROR:{type(e).__name__}:{str(e)[:200]}"
            dur = time.time() - t0
        score = score_detailed(raw, gt["dishes"])
        results.append({
            "item": item_path.name,
            "latency_s": round(dur, 2),
            "raw_output": raw[:2000],
            "composite": score["composite"],
            "dish_name_f1": score.get("dish_name_f1"),
            "ingredient_recall": score.get("ingredient_recall"),
            "ingredient_precision": score.get("ingredient_precision"),
            "weight_mae_score": score.get("weight_mae_score"),
        })
        print(f"[{i+1}/{len(items)}] {item_path.stem}: composite={score['composite']:.3f} "
              f"f1={score.get('dish_name_f1')} rec={score.get('ingredient_recall')} "
              f"prec={score.get('ingredient_precision')} {dur:.1f}s", flush=True)

    Path(args.out).write_text(json.dumps(results, indent=1))
    n = len(results)
    if n:
        avg = sum(r["composite"] for r in results) / n
        print(f"\nAVERAGE composite: {avg:.3f} over {n} items", flush=True)
        print(f"results → {args.out}", flush=True)
    pw.stop()


if __name__ == "__main__":
    main()