# Gemini Nano & Android AICore for Third-Party Apps

**Date:** 2026-03-12
**Updated:** 2026-09-25 (see "September 2026 Update" at the end)
**Related:** ADR-005 (Local-First Architecture)

## Architecture

**Gemini Nano** is Google's on-device LLM, distilled from the larger Gemini family:
- **Nano-1:** 1.8B parameters (low-memory devices)
- **Nano-2:** 3.25B parameters (high-memory devices)
- Both 4-bit quantized, designed for sub-8GB inference
- **Nano-v3** (late 2025): ~2x performance improvement, same parameter count

**AICore** is an Android system service (Android 14+) that manages AI foundation models:
- Shared model instance across all apps on a device
- Routes inference to device NPU/TPU (Tensor, Hexagon, APU)
- Runs inside Android's Private Compute Core (isolated, no data stored after processing)
- Model updated via system-level updates, independent of app updates

## Device Availability

| OEM | Devices |
|---|---|
| Google | Pixel 10 series, Pixel 9 series, Pixel 8 Pro, Pixel 8, Pixel 8a |
| Samsung | Galaxy S26 series, Galaxy S25 series, Galaxy S24 series, Galaxy Z Fold 6, Galaxy Z Flip 6 |
| Motorola | Razr 60 Ultra |
| Xiaomi | Xiaomi 15, Xiaomi 14T |
| OnePlus | OnePlus 13 |
| HONOR | Magic 7 |

**Multimodal (image+text) support** initially Pixel 9 exclusive, expanded to Galaxy S25 and Pixel 10 (nano-v3). Not all listed devices necessarily support multimodal.

**Requires:** Android 14+ with AICore support. ML Kit GenAI library targets API 26+.

## Third-Party API Surface

Access via **ML Kit GenAI APIs** (the Google AI Edge SDK is deprecated):

### High-Level APIs (beta)
- **Summarization** -- condense text
- **Proofreading** -- grammar/spelling
- **Rewriting** -- rephrase text
- **Image Description** -- alt-text/short descriptions (English only)
- **Speech Recognition** -- transcribe audio

### Low-Level API (alpha)
- **Prompt API** -- arbitrary natural language prompts:
  - Text-only input -> text output
  - Multimodal (image + text) -> text output
  - Streaming responses
  - Session-based context retention

### NOT Available
- No fine-tuning API (Google uses internal LoRA for Pixel Recorder etc.)
- No embedding generation
- No function calling / tool use
- No audio/video input (only image+text or text-only)

## Limitations

| Constraint | Value |
|---|---|
| Per-prompt tokens | 1,024 |
| Session context | 4,096 tokens |
| Usage | **Foreground-only** (top app). Background returns `BACKGROUND_USE_BLOCKED` |
| Rate limit | Per-app inference quota; exceeding returns `BUSY` |
| Battery | Per-app daily battery quota; exceeding returns `PER_APP_BATTERY_USE_QUOTA_EXCEEDED` |
| Modalities | Text-in/text-out, image+text-in/text-out only |
| Language | English-focused (Image Description English only) |
| Offline | Yes, fully offline |

## Food Recognition Case Study: Atomic Robot "Can I Eat It?"

Atomic Robot built a food classification app using Gemini Nano Prompt API:
- Accepts food image + text prompt asking about food content
- **Structured JSON output: <1.36s** (vs freeform text: 5.9-8.35s)
- Initial version misclassified foods and was case-sensitive
- Required significant prompt engineering for accuracy
- Demonstrates feasibility but highlights quality limitations of a 3.25B model

## Alternative On-Device AI Services

| Service | API for 3rd Party? | Notes |
|---|---|---|
| Samsung Galaxy AI | No | System features only (Circle to Search, Live Translate) |
| Qualcomm AI Hub | Yes (bring your own model) | NexaSDK for Android; Snapdragon NPU optimized |
| MediaTek NeuroPilot | Yes (model deployment) | LiteRT NeuroPilot Accelerator; supports Qwen3, Gemma 3n |
| Google LiteRT | Yes | General-purpose; more flexibility but more work |

**Gemini Nano via AICore is the only system-level, zero-setup, shared-model approach.** All alternatives require bundling/downloading your own models.

## 2026 Update: Gemini Nano 4 / Gemma 4 (Sep 2026)

> Update 2026-09-25 — research pass ahead of the Phase 02.7 re-test. Original findings above retained.

Since our Phase 02.7 experiments (Feb–Mar 2026, `genai-prompt:1.0.0-beta1`, nano-v2), Google shipped a full model generation plus major Prompt API upgrades:

### Gemini Nano 4 / Gemma 4
- **Apr 2, 2026:** Gemma 4 released into the **AICore Developer Preview**; Nano 4 is built on its architecture ("code you write today for Gemma 4 will automatically work on Gemini Nano 4"). Claims: up to 4x faster, up to 60% less battery vs prior gen.
- Two variants selectable via `ModelPreference.FULL` / `FAST` and `ModelReleaseStage.PREVIEW` / `STABLE`.
- Specifically improved at **multimodal image understanding: OCR and visual data extraction**. Google's Jetpacker demo does on-device **receipt parsing from photos** via the Structured Output API — same shape as our food-ID use case.
- Ships on: Galaxy Z Fold8/Flip8 (Jul 22, 2026), Pixel 11 series (Aug 2026). **Gated to 12GB-RAM flagships** — Pixel 10 / Galaxy S26 stay on nano-v3. Nano 4 NOT coming to Pixel 9 generation for production; use the AICore Developer Preview to test it there.
- Now on 140M+ devices.

### ML Kit GenAI Prompt API (beta1 → beta4)
| Added | Version | Impact for us |
|---|---|---|
| Model selection (`ModelConfig`: release stage + preference) | beta2 (Apr 2026) | Target Nano 4 preview explicitly |
| **Structured Output API** (`genai-schema` + KSP) | beta3 (Jul 14, 2026) | Typed `@Generable` data classes → schema-guaranteed JSON. Kills our salvage/multi-pass complexity |
| System Instructions | beta3 | Proper system prompt (replaces prompt-in-user-prompt) |
| Thinking Mode | beta3 | CoT reasoning before answer |
| **Multi-image input** | beta3 | Multiple meal photos per request |
| **Output token limit raised to 4K** (was 1,024) | beta3 | Richer ingredient lists in one pass |
| Nano v4 compat fixes (checkStatus on non-Pixel, streaming) | beta4 (Jul 21, 2026) | Skip beta3 (regression: feature ID 636→648 broke Pixel 10) |
| Speech Recognition (alpha) | Jan 2026 | Not needed |

New constraints (unchanged or clarified): input ≤ 4,000 tokens; output ≤ 4,096 tokens; per-app inference + battery quotas; foreground-only; unlocked bootloader unsupported.

### Structured Output API (the big one for us)
- `@Generable` Kotlin data classes + `@Guide` annotations; KSP compiler (`genai-schema-compiler:1.0.0-alpha1`, requires KSP 2.3.6+)
- `generateTypedContentRequest(request, T::class)` → `candidate.response` is the parsed object. `TypedFinishReason.STOP/MAX_TOKENS/PARSE_CLASS_ERROR/...`
- Errors: `-104 STRUCTURED_OUTPUT_INVALID_CLASS` (schema config), `-105 STRUCTURED_OUTPUT_INVALID_VALUE` (relax constraints / refine prompt)
- ProGuard keep rules required for annotated classes in release builds
- Requires Nano v3+; check with `isStructuredOutputFeatureAvailable()`

### Device rollout (Nano 4)
- First devices: Galaxy Z Fold8 / Flip8 (Jul 22, 2026), Pixel 11 series (Aug 2026). Requires 12GB RAM. Pixel 10 / Galaxy S26 remain on nano-v3; Gemini Intelligence (cloud+device feature tier) requires Nano 3+.
- AICore Developer Preview program: opt in via the AICore app → download preview models (e.g. Nano 4 E4B) on devices that support the Prompt API → our Pixel 9 Pro can test Nano 4 before any hardware upgrade.

### Off-device testing (the "real Nano without a Pixel" question)
- **Android Emulator: ❌** AICore is a device system service; does not ship on emulators.
- **Gemma 4 open weights** (Nano 4's foundation): Ollama `gemma4`, HF `google/gemma-4-*`, LM Studio. E2B/E4B edge variants are natively multimodal (text+image). Same family, different artifact (Google's AICore builds add their own quantization/safety/context clamps). Good for prompt/schema iteration only. **Decision: not used** — we want the real Nano.
- **Chrome Built-in AI (Prompt API, Chrome 148 stable, May 2026)**: same Gemini Nano family, same LiteRT-LM runtime as AICore, now with **multimodal image input + structured output**. But: separate distribution (component updater, "Optimization Guide On Device Model"), separate builds (dated snapshots like `v3Nano 2025.06.30.1229`), hardware-variant selection differs (GPU shader benchmark → 2B vs 4B variant vs AICore's per-SoC variants), and **no official statement that Chrome weights == AICore weights for any generation**. Verdict: same family, near-same generation, **distinct artifact** — usable as an approximate on-device-nano proxy; final gate remains the Pixel.
- Empirical note: Chromium builds (incl. our Arch `chromium` 153) **cannot download** the Nano component — branded Chrome only. On this machine, `google-chrome-canary` 148.0.7755.0 exposes `LanguageModel` (with `chrome://flags` Local State entries) but Playwright-launched instances need Playwright's default args for working TCP; with all-defaults the GPU/perf check then fails (`availability(): "unavailable"`) — investigation ongoing; see Obsidian debug log.
- Chrome vs AICore weight identity: **unverified**. Version strings comparable via `chrome://on-device-internals` (Chrome) vs `getBaseModelName()` (AICore — we logged `model:nano-v2 tokenLimit:4352` in Phase 02.7).

### Implementation (branch `feat/gemini-nano4-beta4`)
- `genai-prompt` 1.0.0-beta1 → **beta4**; added `genai-schema` + `genai-schema-compiler` (KSP 2.3.6+)
- New `identifyFoodStructured()` native fn: `SystemInstruction` + `@Generable FoodIdentification/Dish/Ingredient` schema → guaranteed `VlmFoodResult`-shaped JSON; 2,048-token output budget (was 256)
- Preview-model client (Nano 4) with automatic stable fallback; `getModelInfo()` capability probe
- TS service: structured-first, legacy multi-pass kept as fallback
- Tests: 22/22 pass (4 new structured-path tests). Not compiled (no Android SDK on dev box) — device session must build + run

### Re-test plan (Pixel 9 Pro, tonight)
1. AICore Dev Preview opt-in → download Nano 4 preview model (Pixel 9 Pro supports the preview program; Nano 4 stable needs Pixel 11)
2. Compare `getBaseModelName()`/`getTokenLimit()` (expect nano-v4, higher token limits) vs Chrome's `chrome://on-device-internals` model version
3. Run the labeled 12-image eval via the structured path vs the v5 prompt baseline (scripts/dspy-eval, metric = food_metric_bridge)
4. Watch for the beta3-class regressions (feature-ID mismatches) when AICore/ML Kit versions move

## Sources (2026-09 research)

- Announcing Gemma 4 in the AICore Developer Preview (Android Developers Blog, Apr 2, 2026)
- Build intelligent Android apps: On-device inference (Android Developers Blog, Jul 2026 — receipt-parsing demo, ModelPreference usage)
- ML Kit Release Notes (genai-prompt beta2 Apr 2 / beta3 Jul 14 / beta4 Jul 21, 2026; structured output, system instructions, multi-image, 4K output)
- ML Kit Structured Output / Select a model / System instructions docs
- 9to5google: Gemini Intelligence requires Nano 3, first Nano 4 phones (Aug 27, 2026)
- TPS Report: Gemini Nano 4 model card (Galaxy Z Fold8 launch, Jul 22, 2026)
- Chrome for Developers: Prompt API (updated May 2026), model management docs, I/O 2026 updates (Chrome 148 stable multimodal + structured output)
- winbuzzer: Gemini Nano 4 preview details; 9to5google: Nano 4 device list

## Implications for Food Tracker

**Opportunity:** Zero app size cost, hardware-optimized, offline. Can use Prompt API with multimodal input for food identification on supported devices.

**Constraints:**
- 1,024 token limit per prompt -- sufficient for food ID but limits complex reasoning
- Foreground-only -- cannot process photos in background gallery scan
- Battery quota -- limits how many food photos can be analyzed per day
- Device coverage growing but not universal -- need fallback regardless

## Sources

- Gemini Nano - Android Developers (developer.android.com/ai/gemini-nano)
- ML Kit GenAI APIs Overview (developers.google.com/ml-kit/genai)
- ML Kit Prompt API alpha release (Android Developers Blog, Oct 2025)
- Atomic Robot: On-Device AI with Gemini Nano (atomicrobot.com/blog)
- Atomic Robot: Gemini Nano Kept Getting It Wrong (atomicrobot.com/blog)
- Android Police: Every phone that supports Gemini Nano
- Android Authority: Gemini Nano features and supported phones
- SamMobile: Samsung devices supporting Gemini Nano
