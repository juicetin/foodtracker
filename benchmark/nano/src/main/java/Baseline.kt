package dev.foodtracker.nanobaseline

import android.app.Activity
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.os.Bundle
import android.os.SystemClock
import android.view.WindowManager
import android.widget.TextView
import com.google.mlkit.genai.common.FeatureStatus
import com.google.mlkit.genai.common.GenAiException
import com.google.mlkit.genai.prompt.*
import kotlinx.coroutines.*
import org.json.JSONObject
import java.io.File
import java.security.MessageDigest

class Baseline : Activity() {
    private val scope = MainScope()
    private var focusLost = false

    override fun onWindowFocusChanged(hasFocus: Boolean) {
        super.onWindowFocusChanged(hasFocus)
        if (!hasFocus) focusLost = true
    }

    override fun onDestroy() {
        scope.cancel()
        super.onDestroy()
    }

    private fun digest(data: ByteArray) = MessageDigest.getInstance("SHA-256")
        .digest(data).joinToString("") { "%02x".format(it) }

    override fun onCreate(state: Bundle?) {
        super.onCreate(state)
        val token = intent.getStringExtra("job")
        if (token == null) {
            setContentView(TextView(this).apply { text = "Foodtracker • Ready for verified pilot" })
            return
        }
        if (!token.matches(Regex("[a-f0-9]{32}"))) {
            finish()
            return
        }
        val dir = File(filesDir, token)
        if (!dir.isDirectory || !File(dir, "started").createNewFile()) {
            finish()
            return
        }
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        val view = TextView(this).apply { text = "Foodtracker • Nano baseline running" }
        setContentView(view)
        scope.launch {
            val out = JSONObject()
            val start = SystemClock.elapsedRealtime()
            try {
                withTimeout(90000) {
                    withTimeout(10000) {
                        while (!hasWindowFocus()) delay(100)
                        delay(500)
                        check(hasWindowFocus()) { "Lost foreground before model initialization" }
                    }
                    val job = JSONObject(File(dir, "job.json").readText())
                    val image = File(dir, "image.png").readBytes()
                    val hash = digest(image)
                    require(hash == job.getString("sha256"))
                    out.put("sha256", hash)
                    out.put("id", job.getString("id"))
                    val prompt = assets.open("prompt.txt").bufferedReader().use { it.readText() } +
                        if (job.has("name")) "Meal name: " + job.getString("name") else ""
                    out.put("prompt_sha256", digest(prompt.toByteArray()))
                    val model = Generation.getClient()
                    try {
                        val status = model.checkStatus()
                        out.put("status", status)
                        check(status == FeatureStatus.AVAILABLE)
                        val actual = model.getBaseModelName()
                        out.put("model", actual)
                        check(actual == job.getString("model"))
                        out.put("limit", model.getTokenLimit())
                        val raw = requireNotNull(BitmapFactory.decodeByteArray(image, 0, image.size))
                        val scale = minOf(1.0, 512.0 / maxOf(raw.width, raw.height))
                        val bmp = Bitmap.createScaledBitmap(raw, (raw.width*scale).toInt(),
                            (raw.height*scale).toInt(), true)
                        val request = generateContentRequest(ImagePart(bmp), TextPart(prompt)) {
                            temperature = 0.2f
                            topK = 10
                            maxOutputTokens = 256
                        }
                        out.put("foreground_before", hasWindowFocus())
                        check(hasWindowFocus() && !focusLost) { "Lost foreground before inference" }
                        val sent = SystemClock.elapsedRealtime()
                        val candidate = try {
                            model.generateContent(request).candidates.firstOrNull()
                        } finally {
                            out.put("latency_ms", SystemClock.elapsedRealtime() - sent)
                            out.put("foreground_after", hasWindowFocus())
                        }
                        out.put("finish", candidate?.finishReason.toString())
                        out.put("raw", candidate?.text.orEmpty())
                    } finally {
                        model.close()
                    }
                }
            } catch (e: Exception) {
                out.put("error", e.toString())
                if (e is GenAiException) {
                    out.put("code", e.errorCode)
                    out.put("retry_delay_ms", e.retryDelay.toMillis())
                }
            }
            out.put("focus_lost", focusLost)
            out.put("elapsed_ms", SystemClock.elapsedRealtime() - start)
            val temp = File(dir, "output.tmp")
            temp.writeText(out.toString())
            check(temp.renameTo(File(dir, "output.json")))
            view.text = "Foodtracker • Capture complete"
            window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        }
    }
}
