"""
Test SmolVLM JSON output with llama-cpp-python.

Reproduces the same prompt + response_format used by vlmService.ts
to diagnose why the model outputs plain text instead of JSON.
"""

import json
from llama_cpp import Llama
from llama_cpp.llama_chat_format import Llava16ChatHandler

MODEL_DIR = "/home/me/media/foodtracker/models"
MODEL_PATH = f"{MODEL_DIR}/SmolVLM-256M-Instruct-Q8_0.gguf"
MMPROJ_PATH = f"{MODEL_DIR}/mmproj-SmolVLM-256M-Instruct-f16.gguf"
IMAGE_PATH = "/home/me/repos/personal/foodtracker/testassets/real-food/12-fruit.jpg"

# Same prompt as vlmPrompts.ts
BASE_PROMPT = """Identify all food items visible in this image. For each food item, provide:
- name: the specific dish or food name (e.g., "massaman curry" not just "curry")
- cuisine: the cuisine type (e.g., "Thai", "Italian", "Japanese")
- ingredients: list of likely main ingredients
- portion_hint: estimated portion description (e.g., "large bowl", "single serving")"""

# Same JSON schema as vlmTypes.ts FOOD_IDENTIFICATION_SCHEMA
FOOD_SCHEMA = {
    "type": "json_object",
    "schema": {
        "type": "object",
        "properties": {
            "dishes": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "cuisine": {"type": "string"},
                        "ingredients": {
                            "type": "array",
                            "items": {"type": "string"},
                        },
                        "portion_hint": {"type": "string"},
                    },
                    "required": ["name", "cuisine", "ingredients"],
                },
            },
        },
        "required": ["dishes"],
    },
}

import base64

def image_to_data_uri(path: str) -> str:
    with open(path, "rb") as f:
        data = base64.b64encode(f.read()).decode()
    return f"data:image/jpeg;base64,{data}"

def test_with_grammar():
    """Test 1: With response_format (grammar-constrained JSON)."""
    print("=" * 60)
    print("TEST 1: With response_format (grammar-constrained)")
    print("=" * 60)

    # Try SmolVLM chat handler first, fall back to Llava16
    chat_handler = Llava16ChatHandler(clip_model_path=MMPROJ_PATH)
    print("Using Llava16ChatHandler")

    llm = Llama(
        model_path=MODEL_PATH,
        chat_handler=chat_handler,
        n_ctx=2048,
        n_gpu_layers=-1,
    )

    image_uri = image_to_data_uri(IMAGE_PATH)

    response = llm.create_chat_completion(
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": image_uri}},
                    {"type": "text", "text": BASE_PROMPT},
                ],
            }
        ],
        response_format=FOOD_SCHEMA,
        max_tokens=256,
        temperature=0.1,
    )

    raw_text = response["choices"][0]["message"]["content"]
    print(f"\nRaw output ({len(raw_text)} chars):")
    print(raw_text[:500])
    print()

    try:
        parsed = json.loads(raw_text)
        print(f"JSON parse SUCCESS: {len(parsed.get('dishes', []))} dishes")
        print(json.dumps(parsed, indent=2)[:500])
    except json.JSONDecodeError as e:
        print(f"JSON parse FAILED: {e}")

def test_without_grammar():
    """Test 2: Without response_format (free-form text)."""
    print("\n" + "=" * 60)
    print("TEST 2: Without response_format (free-form text)")
    print("=" * 60)

    try:
        chat_handler = SmolVLMChatHandler(clip_model_path=MMPROJ_PATH)
    except Exception:
        chat_handler = Llava16ChatHandler(clip_model_path=MMPROJ_PATH)

    llm = Llama(
        model_path=MODEL_PATH,
        chat_handler=chat_handler,
        n_ctx=2048,
        n_gpu_layers=-1,
    )

    image_uri = image_to_data_uri(IMAGE_PATH)

    response = llm.create_chat_completion(
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": image_uri}},
                    {"type": "text", "text": BASE_PROMPT},
                ],
            }
        ],
        max_tokens=256,
        temperature=0.1,
    )

    raw_text = response["choices"][0]["message"]["content"]
    print(f"\nRaw output ({len(raw_text)} chars):")
    print(raw_text[:800])

def test_json_prompt():
    """Test 3: Explicit JSON instructions in prompt (no grammar)."""
    print("\n" + "=" * 60)
    print("TEST 3: JSON instructions in prompt (no grammar constraint)")
    print("=" * 60)

    json_prompt = """List the food items in this image as JSON. Output ONLY a JSON object with this exact format, no other text:
{"dishes": [{"name": "food name", "cuisine": "cuisine type", "ingredients": ["ingredient1"]}]}"""

    try:
        chat_handler = SmolVLMChatHandler(clip_model_path=MMPROJ_PATH)
    except Exception:
        chat_handler = Llava16ChatHandler(clip_model_path=MMPROJ_PATH)

    llm = Llama(
        model_path=MODEL_PATH,
        chat_handler=chat_handler,
        n_ctx=2048,
        n_gpu_layers=-1,
    )

    image_uri = image_to_data_uri(IMAGE_PATH)

    response = llm.create_chat_completion(
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": image_uri}},
                    {"type": "text", "text": json_prompt},
                ],
            }
        ],
        max_tokens=256,
        temperature=0.1,
    )

    raw_text = response["choices"][0]["message"]["content"]
    print(f"\nRaw output ({len(raw_text)} chars):")
    print(raw_text[:800])

    try:
        parsed = json.loads(raw_text)
        print(f"\nJSON parse SUCCESS: {len(parsed.get('dishes', []))} dishes")
        print(json.dumps(parsed, indent=2)[:500])
    except json.JSONDecodeError as e:
        print(f"\nJSON parse FAILED: {e}")


if __name__ == "__main__":
    test_with_grammar()
    test_without_grammar()
    test_json_prompt()
