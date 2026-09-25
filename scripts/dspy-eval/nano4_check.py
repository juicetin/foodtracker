#!/usr/bin/env python3
"""
Verify the Gemini Nano model inside a Chrome profile: availability,
model version (chrome://on-device-internals), and a multimodal smoke test.

Usage:
    python3 nano4_check.py [--chrome /usr/bin/google-chrome-canary]
                           [--profile ~/.media/...]
                           [--image path/to.jpg] [--fresh] [--headless]

Notes:
  - --fresh  : use a brand-new profile dir (triggers ~4GB model download)
  - default  : reuse existing profile (model already downloaded)
"""

import argparse
import base64
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from gemini_nano_chrome_lm import (
    PROFILE_DIR,
    _ensure_flags_in_local_state,
    JS_CHECK_AVAILABILITY,
    JS_MULTIMODAL_PROMPT,
    JS_TEXT_PROMPT,
)

JS_ON_DEVICE_INTERNALS = """
async () => {
    // chrome://on-device-internals is a WebUI page; read the model status table text
    const el = document.body;
    return el ? el.innerText.slice(0, 4000) : "";
}
"""


def launch(chrome_bin, profile_dir):
    from playwright.sync_api import sync_playwright

    _ensure_flags_in_local_state(profile_dir)
    pw = sync_playwright().start()
    ctx = pw.chromium.launch_persistent_context(
        user_data_dir=str(profile_dir),
        executable_path=chrome_bin,
        headless=False,
        ignore_default_args=True,
        args=[
            # new headless = full Chrome (WebUI + component updater available).
            # NOTE: use the real binary (/opt/google/chrome-canary/google-chrome-canary),
            # NOT the /usr/bin wrapper — wrapper-launched instances hang on external TCP.
            "--headless=new",
            "--remote-debugging-pipe",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-background-timer-throttling",
            "--disable-renderer-backgrounding",
            "--disable-backgrounding-occluded-windows",
            f"--user-data-dir={profile_dir}",
        ],
    )
    page = ctx.new_page()
    # LanguageModel API needs a secure context — use a real https page.
    # example.com is tiny; allow a generous timeout for cold Chrome starts.
    for attempt in range(3):
        try:
            page.goto("https://example.com", wait_until="domcontentloaded", timeout=60000)
            break
        except Exception as e:
            print(f"[goto] attempt {attempt+1} failed: {e}")
    page.wait_for_timeout(3000)
    return pw, ctx, page


def get_model_version(page):
    """Best-effort model version extraction from chrome://on-device-internals."""
    try:
        page.goto("chrome://on-device-internals", wait_until="domcontentloaded")
        page.wait_for_timeout(2000)
        text = page.evaluate(JS_ON_DEVICE_INTERNALS)
        # Look for model/version lines
        lines = [
            ln.strip()
            for ln in text.splitlines()
            if ln.strip() and any(k in ln.lower() for k in ("nano", "model", "version", "status"))
        ]
        return lines[:25]
    except Exception as e:
        return [f"version probe failed: {e}"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chrome", default="/usr/bin/google-chrome-canary")
    ap.add_argument("--profile", default=None)
    ap.add_argument("--image", default=None)
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--max-wait", type=float, default=1200.0)
    args = ap.parse_args()

    if args.fresh:
        profile_dir = Path(f"/tmp/nano4-fresh-profile-{int(time.time())}")
        print(f"[fresh profile] {profile_dir}")
    else:
        profile_dir = Path(args.profile) if args.profile else PROFILE_DIR
    print(f"[chrome] {args.chrome}")
    print(f"[profile] {profile_dir}")

    pw, ctx, page = launch(args.chrome, profile_dir)
    try:
        # 1. Availability
        avail = json.loads(page.evaluate(JS_CHECK_AVAILABILITY))
        print(f"[availability] {avail}")

        # 2. Trigger download if needed, poll until available
        if avail.get("status") != "available" and avail.get("status") not in ("unsupported", "error"):
            print("[download] triggering model download...")
            try:
                res = json.loads(page.evaluate(
                    """async () => {
                        const s = await LanguageModel.create({ monitor: m => {
                            m.addEventListener('downloadprogress', e => console.log(e));
                        }});
                        s.destroy();
                        return {status: 'created'};
                    }"""
                ))
                print(f"[download] {res}")
            except Exception as e:
                print(f"[download] pending: {e}")

            start = time.time()
            while time.time() - start < args.max_wait:
                a = json.loads(page.evaluate(JS_CHECK_AVAILABILITY))
                elapsed = time.time() - start
                print(f"  [{elapsed:.0f}s] {a}")
                if a.get("status") == "available":
                    break
                time.sleep(20)
            avail = json.loads(page.evaluate(JS_CHECK_AVAILABILITY))
            print(f"[availability final] {avail}")

        if avail.get("status") != "available":
            print("MODEL NOT AVAILABLE — aborting")
            sys.exit(2)

        # 3. Model version from chrome://on-device-internals
        print("[version] chrome://on-device-internals:")
        for ln in get_model_version(page):
            print(f"  {ln}")
        page.goto("about:blank", wait_until="domcontentloaded")

        # 4. Text smoke test
        t0 = time.time()
        res = json.loads(page.evaluate(JS_TEXT_PROMPT, ["Reply with exactly: OK"]))
        print(f"[text smoke] {time.time()-t0:.1f}s → {res.get('result', res.get('error'))}")

        # 5. Multimodal smoke test
        if args.image:
            img = Path(args.image)
            b64 = base64.b64encode(img.read_bytes()).decode()
            mime = "image/png" if img.suffix.lower() == ".png" else "image/jpeg"
            t0 = time.time()
            res = json.loads(page.evaluate(
                JS_MULTIMODAL_PROMPT,
                ["What food is in this image? Reply in one short sentence.", b64, mime],
            ))
            print(f"[image smoke] {time.time()-t0:.1f}s → {res.get('result') or res.get('error')}")
    finally:
        ctx.close()
        pw.stop()


if __name__ == "__main__":
    main()
