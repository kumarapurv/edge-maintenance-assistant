from huggingface_hub import hf_hub_download
import os

# Create directory
if not os.path.exists("models"):
    os.makedirs("models")

print("--- Downloading Ungated Vision Stack (Llava 1.5) ---")

# 1. Download the Main Model (The Brain)
# Using Q4_K quantization which is the perfect balance of speed/accuracy for M2
print("\nDownloading Model Weights...")
hf_hub_download(
    repo_id="mys/ggml_llava-v1.5-7b",
    filename="ggml-model-q4_k.gguf",
    local_dir="./models",
    local_dir_use_symlinks=False
)

# 2. Download the Vision Projector (The Eyes)
print("\nDownloading Vision Projector...")
hf_hub_download(
    repo_id="mys/ggml_llava-v1.5-7b",
    filename="mmproj-model-f16.gguf",
    local_dir="./models",
    local_dir_use_symlinks=False
)

print("\nSUCCESS: Files are ready in ./models/")
