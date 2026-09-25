package expo.modules.geminanano

import com.google.mlkit.genai.schema.annotations.Generable
import com.google.mlkit.genai.schema.annotations.Guide

/**
 * Structured output schema for on-device food identification (ML Kit GenAI
 * Structured Output API, genai-prompt 1.0.0-beta3+ / genai-schema 1.0.0-alpha1).
 *
 * The generated JSON mirrors VlmFoodResult on the TS side:
 *   {"dishes":[{"name":...,"cuisine":...,"ingredients":[{"name":...,"amount_g":...}]}]}
 *
 * ProGuard: keep rules for these classes live in proguard-rules.pro (deserialization
 * reflection breaks without them in release builds).
 */

@Generable("Food dishes identified in the photo")
data class FoodIdentification(
    @Guide(description = "Dishes or food items visible in the photo", minItems = 1, maxItems = 8)
    val dishes: List<Dish>,
)

@Generable("A single dish or food item shown in the photo")
data class Dish(
    @Guide(description = "Common, specific name of the dish or food item, e.g. 'pad thai' not 'noodles'")
    val name: String,
    @Guide(description = "Cuisine style if identifiable, empty string if unknown")
    val cuisine: String,
    @Guide(description = "Visible ingredients with estimated gram weights", minItems = 1, maxItems = 20)
    val ingredients: List<Ingredient>,
)

@Generable("One ingredient component of the dish")
data class Ingredient(
    @Guide(description = "Specific ingredient name, e.g. 'basmati rice' not 'rice'")
    val name: String,
    @Guide(
        description = "Estimated portion weight in grams, judged against visible references " +
            "(a standard dinner plate is ~25cm, a cup is ~240ml, a fist-sized portion is ~150g)",
        minimum = 1.0,
        maximum = 2000.0,
    )
    val amountG: Int,
)

/**
 * Manual JSON serialization to the VlmFoodResult shape consumed by the TS side:
 *   {"dishes":[{"name":...,"cuisine":...,"ingredients":[{"name":...,"amount_g":...}]}]}
 *
 * Deliberately dependency-free (no kotlinx-serialization in this Expo module) — the
 * schema is tiny and fixed.
 */
fun FoodIdentification.toJsonString(): String {
    val sb = StringBuilder("{\"dishes\":[")
    dishes.forEachIndexed { i, dish ->
        if (i > 0) sb.append(',')
        sb.append("{\"name\":").append(dish.name.toJson())
        sb.append(",\"cuisine\":").append((dish.cuisine ?: "").toJson())
        sb.append(",\"ingredients\":[")
        dish.ingredients.forEachIndexed { j, ing ->
            if (j > 0) sb.append(',')
            sb.append("{\"name\":").append(ing.name.toJson())
            sb.append(",\"amount_g\":").append(ing.amountG)
            sb.append('}')
        }
        sb.append("]}")
    }
    sb.append("]}")
    return sb.toString()
}

private fun String.toJson(): String {
    val sb = StringBuilder(length + 8)
    sb.append('"')
    for (ch in this) {
        when (ch) {
            '\\' -> sb.append("\\\\")
            '"' -> sb.append("\\\"")
            '\n' -> sb.append("\\n")
            '\r' -> sb.append("\\r")
            '\t' -> sb.append("\\t")
            else -> {
                if (ch < ' ') {
                    sb.append("\\u%04x".format(ch.code))
                } else {
                    sb.append(ch)
                }
            }
        }
    }
    sb.append('"')
    return sb.toString()
}
