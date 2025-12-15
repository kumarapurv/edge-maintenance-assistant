import sys
import os
from llama_cpp import Llama
from llama_cpp.llama_chat_format import Llava15ChatHandler

# 1. Configuration (Updated for Llava 1.5)
MODEL_PATH = "./models/ggml-model-q4_k.gguf"
CLIP_PATH = "./models/mmproj-model-f16.gguf"

print(f"Loading Brain: {MODEL_PATH}...")
print(f"Loading Eyes:  {CLIP_PATH}...")

# 2. Initialize
try:
    chat_handler = Llava15ChatHandler(clip_model_path=CLIP_PATH)
    
    llm = Llama(
        model_path=MODEL_PATH,
        chat_handler=chat_handler,
        n_ctx=2048,
        n_gpu_layers=-1, # -1 forces all layers to the M2 GPU
        verbose=False
    )
    print("SUCCESS: System is online.")

except Exception as e:
    print(f"CRITICAL ERROR: {e}")
    sys.exit(1)

# 3. The Test
image_path = "test_image.jpg"
if not os.path.exists(image_path):
    print(f"Error: {image_path} not found. Please add a test image.")
    sys.exit(1)

prompt = "Describe this image in technical detail. If it is a part, what is it?"

print("\n--- ANALYZING IMAGE ---")
response = llm.create_chat_completion(
    messages=[
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"file://{os.path.abspath(image_path)}"}}
            ]
        }
    ],
    max_tokens=300,
    temperature=0.1
)

print(response["choices"][0]["message"]["content"])
