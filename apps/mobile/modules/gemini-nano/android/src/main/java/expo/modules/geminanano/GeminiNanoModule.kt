package expo.modules.geminanano

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import com.google.mlkit.genai.common.DownloadStatus
import com.google.mlkit.genai.common.FeatureStatus
import com.google.mlkit.genai.common.GenAiException
import com.google.mlkit.genai.prompt.GenerateContentRequest
import com.google.mlkit.genai.prompt.Generation
import com.google.mlkit.genai.prompt.ImagePart
import com.google.mlkit.genai.prompt.ModelPreference
import com.google.mlkit.genai.prompt.ModelReleaseStage
import com.google.mlkit.genai.prompt.SystemInstruction
import com.google.mlkit.genai.prompt.TextPart
import com.google.mlkit.genai.prompt.generateContentRequest
import com.google.mlkit.genai.prompt.generateTypedContentRequest
import com.google.mlkit.genai.prompt.generationConfig
import com.google.mlkit.genai.prompt.modelConfig
import expo.modules.kotlin.functions.Coroutine
import expo.modules.kotlin.modules.Module
import expo.modules.kotlin.modules.ModuleDefinition
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.withContext

class GeminiNanoModule : Module() {

    // Initialized eagerly on the main thread (module construction happens on main thread in Expo).
    // lazy { } would defer init to the first background coroutine caller — AICore binding
    // appears to require a main-looper context.
    private val stableModel = Generation.getClient()

    // Gemini Nano 4 preview client (AICore Developer Preview). Safe to construct on any
    // device — the SDK defers errors to checkStatus(); we fall back to stableModel when
    // the preview model is unavailable.
    private val previewModel = Generation.getClient(
        generationConfig {
            modelConfig = modelConfig {
                releaseStage = ModelReleaseStage.PREVIEW
                preference = ModelPreference.FULL
            }
        },
    )

    private suspend fun preferredModel(): com.google.mlkit.genai.prompt.GenerativeModel {
        return try {
            if (previewModel.checkStatus() == FeatureStatus.AVAILABLE) previewModel else stableModel
        } catch (e: Exception) {
            stableModel
        }
    }

    override fun definition() = ModuleDefinition {
        Name("GeminiNano")

        // Returns: "available" | "downloading" | "downloadable" | "unavailable" | "needs_update"
        // "needs_update"  = AICore version too old; RC01 (versionCode < 382178) has an inference NPE bug
        // "downloadable"  = device supports Gemini Nano, model not yet downloaded — call requestDownload()
        // "unavailable"   = device does not support Gemini Nano (no AICore / wrong device)
        AsyncFunction("checkAvailability") Coroutine { ->
            try {
                val aiCoreVersion = try {
                    appContext.reactContext!!.packageManager
                        .getPackageInfo("com.google.android.aicore", 0).longVersionCode
                } catch (e: Exception) { -1L }

                // RC01 (382100) has a NullPointerException in AiCoreIsolatedService that causes
                // all generateContent() calls to fail with INFERENCE_ERROR for third-party apps.
                // RC02 (382178) fixes this. Minimum known-working versionCode: 382178.
                if (aiCoreVersion in 1 until 382178) return@Coroutine "needs_update"

                when (stableModel.checkStatus()) {
                    FeatureStatus.AVAILABLE    -> "available"
                    FeatureStatus.DOWNLOADING  -> "downloading"
                    FeatureStatus.DOWNLOADABLE -> "downloadable"
                    else                       -> "unavailable"
                }
            } catch (e: Exception) {
                // Handles: unlocked bootloader, AICore not initialized, binding errors
                "unavailable"
            }
        }

        // Triggers AICore to download the Gemini Nano model.
        // Returns: "started" | "already_available" | "unavailable" | "error:<message>"
        AsyncFunction("requestDownload") Coroutine { ->
            try {
                when (stableModel.checkStatus()) {
                    FeatureStatus.AVAILABLE -> "already_available"
                    FeatureStatus.UNAVAILABLE -> "unavailable"
                    else -> {
                        // Collect the first event from the download flow to kick it off.
                        // The flow emits DownloadStatus events; we return after the first one fires.
                        val firstStatus = stableModel.download().first()
                        when (firstStatus) {
                            is DownloadStatus.DownloadStarted   -> "started"
                            is DownloadStatus.DownloadCompleted -> "already_available"
                            is DownloadStatus.DownloadFailed    -> "error:${firstStatus.e.message}"
                            else                                -> "started"
                        }
                    }
                }
            } catch (e: Exception) {
                "error:${e.message}"
            }
        }

        // Diagnostic probe — reports warmup result, model name, token limit, then tries inference.
        AsyncFunction("testTextOnly") Coroutine { prompt: String ->
            val sb = StringBuilder()
            val model = preferredModel()
            try {
                try {
                    val name = model.getBaseModelName()
                    sb.append("model:$name ")
                } catch (e: Exception) {
                    sb.append("model:ERR:${e.message} ")
                }
                try {
                    val limit = model.getTokenLimit()
                    sb.append("tokenLimit:$limit ")
                } catch (e: Exception) {
                    sb.append("tokenLimit:ERR ")
                }
                // Use the simple String overload — bypass GenerateContentRequest entirely.
                // The Builder path triggers a NullPointerException inside AICore's isolated service.
                val response = withContext(Dispatchers.Main) { model.generateContent(prompt) }
                val text = response.candidates.firstOrNull()?.text
                sb.append("result:${text ?: "empty"}")
            } catch (e: com.google.mlkit.genai.common.GenAiException) {
                sb.append("infer:FAIL:code=${e.errorCode}:${e.message}")
            } catch (e: Exception) {
                sb.append("infer:FAIL:${e.javaClass.simpleName}:${e.message}")
            }
            sb.toString()
        }

        AsyncFunction("identifyFood") Coroutine { imageUri: String, prompt: String ->
            try {
                val androidUri = Uri.parse(imageUri)
                val stream = if (androidUri.scheme == "content") {
                    appContext.reactContext!!.contentResolver.openInputStream(androidUri)!!
                } else {
                    java.io.FileInputStream(androidUri.path!!)
                }

                // Decode bitmap as ARGB_8888 — BitmapFactory returns HARDWARE config by default
                // on Android 8+ which is GPU-only and unreadable by ML Kit CPU inference.
                val opts = BitmapFactory.Options().apply { inPreferredConfig = Bitmap.Config.ARGB_8888 }
                val rawBitmap = BitmapFactory.decodeStream(stream, null, opts)
                    ?: return@Coroutine "ERROR:decode_failed:null bitmap from stream"
                val bitmap = scaleBitmapIfNeeded(rawBitmap, 512)

                val requestBuilder = GenerateContentRequest.Builder(ImagePart(bitmap), TextPart(prompt))
                requestBuilder.temperature = 0.2f
                // ML Kit Prompt API hard-limits maxOutputTokens to 256 on older Nano builds.
                // Multi-pass identification in geminiNanoService.ts handles this constraint.
                requestBuilder.maxOutputTokens = 256
                requestBuilder.topK = 10
                val request = requestBuilder.build()

                val response = withContext(Dispatchers.Main) { stableModel.generateContent(request) }
                val text = response.candidates.firstOrNull()?.text
                if (text.isNullOrEmpty()) {
                    "ERROR:empty_response candidates=${response.candidates.size} finishReason=${response.candidates.firstOrNull()?.finishReason}"
                } else {
                    text
                }
            } catch (e: com.google.mlkit.genai.common.GenAiException) {
                "ERROR:GenAiException:code=${e.errorCode}:${e.message}"
            } catch (e: Exception) {
                "ERROR:${e.javaClass.simpleName}:${e.message}"
            }
        }

        /**
         * Structured-output food identification (genai-prompt 1.0.0-beta3+, Nano v3+).
         *
         * Uses the Structured Output API with a @Generable schema (FoodSchema.kt) and a
         * SystemInstruction, so the response is schema-guaranteed JSON in the VlmFoodResult
         * shape — no markdown fences, no truncation salvage, no multi-pass needed.
         *
         * Returns a JSON string {"dishes":[...]} or "ERROR:..." on failure.
         */
        AsyncFunction("identifyFoodStructured") Coroutine { imageUri: String, prompt: String ->
            try {
                val bitmap = decodeAndScaleBitmap(imageUri, 768)
                    ?: return@Coroutine "ERROR:decode_failed:null bitmap from stream"

                val model = preferredModel()
                val request = generateContentRequest(
                    SYSTEM_INSTRUCTION,
                    ImagePart(bitmap),
                    TextPart(prompt),
                ) {
                    temperature = 0.2f
                    // Output limit raised to 4K tokens in genai-prompt beta3 (Jul 2026).
                    // Older AICore builds clamp to 256 — the API clamps, never throws.
                    maxOutputTokens = 2048
                }
                val typedRequest = generateTypedContentRequest(request, FoodIdentification::class)

                val response = withContext(Dispatchers.Main) { model.generateContent(typedRequest) }
                val candidate = response.candidates.firstOrNull()
                val result: FoodIdentification? = candidate?.response
                if (result == null) {
                    "ERROR:structured_parse_failed finishReason=${candidate?.finishReason}"
                } else {
                    result.toJsonString()
                }
            } catch (e: GenAiException) {
                // -104 STRUCTURED_OUTPUT_INVALID_CLASS (schema config error)
                // -105 STRUCTURED_OUTPUT_INVALID_VALUE (model violated constraints)
                "ERROR:GenAiException:code=${e.errorCode}:${e.message}"
            } catch (e: Exception) {
                "ERROR:${e.javaClass.simpleName}:${e.message}"
            }
        }

        /**
         * Capability probe — JSON string:
         * {"previewStatus":..., "stableStatus":..., "structuredOutput":bool,
         *  "baseModel":..., "tokenLimit":...}
         */
        AsyncFunction("getModelInfo") Coroutine { ->
            suspend fun statusOf(m: com.google.mlkit.genai.prompt.GenerativeModel): String = try {
                when (m.checkStatus()) {
                    FeatureStatus.AVAILABLE    -> "\"available\""
                    FeatureStatus.DOWNLOADING  -> "\"downloading\""
                    FeatureStatus.DOWNLOADABLE -> "\"downloadable\""
                    else                       -> "\"unavailable\""
                }
            } catch (e: Exception) {
                "\"unavailable\""
            }
            val sb = StringBuilder("{")
            sb.append("\"previewStatus\":").append(statusOf(previewModel))
            sb.append(",\"stableStatus\":").append(statusOf(stableModel))
            val structured = try {
                preferredModel().isStructuredOutputFeatureAvailable()
            } catch (e: Exception) {
                false
            }
            sb.append(",\"structuredOutput\":").append(structured)
            try {
                sb.append(",\"baseModel\":\"").append(preferredModel().getBaseModelName()).append('\"')
            } catch (e: Exception) {
                sb.append(",\"baseModel\":null")
            }
            try {
                sb.append(",\"tokenLimit\":").append(preferredModel().getTokenLimit())
            } catch (e: Exception) {
                sb.append(",\"tokenLimit\":null")
            }
            sb.append("}")
            sb.toString()
        }
    }

    /**
     * SystemInstruction used for structured food identification. Kept short (<150 words)
     * per ML Kit guidance. The portion-estimation anchors moved here from the TS prompt
     * so they apply with higher priority.
     */
    private val SYSTEM_INSTRUCTION = SystemInstruction(
        "You are a food identification assistant analyzing photos of meals. " +
            "Identify every dish or food item visible. Use specific names " +
            "(e.g. 'pad thai', not 'noodles'; 'basmati rice', not 'rice'). " +
            "Estimate each ingredient's weight in grams using visual references: " +
            "a standard dinner plate is ~25cm, a cup is ~240ml, a fist-sized portion is ~150g. " +
            "If no food is visible, return an empty dishes list."
    )

    /** Decode image URI as software ARGB_8888 bitmap, scaled so longest edge <= maxPx. */
    private fun decodeAndScaleBitmap(imageUri: String, maxPx: Int): Bitmap? {
        val androidUri = Uri.parse(imageUri)
        val stream = if (androidUri.scheme == "content") {
            appContext.reactContext!!.contentResolver.openInputStream(androidUri) ?: return null
        } else {
            java.io.FileInputStream(androidUri.path!!)
        }
        stream.use { s ->
            // BitmapFactory returns HARDWARE config by default on Android 8+ — GPU-only
            // memory, unreadable by ML Kit inference. Force ARGB_8888.
            val opts = BitmapFactory.Options().apply { inPreferredConfig = Bitmap.Config.ARGB_8888 }
            val raw = BitmapFactory.decodeStream(s, null, opts) ?: return null
            return scaleBitmapIfNeeded(raw, maxPx)
        }
    }

    /**
     * Always returns a software ARGB_8888 bitmap — createScaledBitmap can produce
     * hardware-config bitmaps on newer Android, which AICore CPU inference can't read.
     */
    private fun scaleBitmapIfNeeded(bitmap: Bitmap, maxPx: Int): Bitmap {
        val maxEdge = maxOf(bitmap.width, bitmap.height)
        val (targetW, targetH) = if (maxEdge <= maxPx) {
            bitmap.width to bitmap.height
        } else {
            val scale = maxPx.toFloat() / maxEdge
            (bitmap.width * scale).toInt() to (bitmap.height * scale).toInt()
        }
        // Copy via Canvas to guarantee software ARGB_8888 regardless of source config.
        val out = Bitmap.createBitmap(targetW, targetH, Bitmap.Config.ARGB_8888)
        val canvas = android.graphics.Canvas(out)
        canvas.drawBitmap(bitmap, null, android.graphics.RectF(0f, 0f, targetW.toFloat(), targetH.toFloat()), null)
        return out
    }
}
