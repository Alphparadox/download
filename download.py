import os
from transformers import AutoProcessor, LlavaForConditionalGeneration

# =============================================================================
# ⚡ This is the 13B model ID you wanted
# =============================================================================
MODEL_ID = "llava-hf/llava-v1.6-vicuna-13b-hf"

# =============================================================================
# ⚡ This is the NEW save path for the 13B model
# =============================================================================
SAVE_PATH = "/home/naveenkumar/load/llava-v1.6-vicuna-13b"


if os.path.exists(SAVE_PATH):
    print(f"Directory {SAVE_PATH} already exists. Skipping download.")
else:
    print(f"Downloading model {MODEL_ID} to {SAVE_PATH}...")
    
    # Download and save processor
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    processor.save_pretrained(SAVE_PATH)
    
    # Download and save model
    # ❗ This is a very large download (over 25GB) and will take time.
    model = LlavaForConditionalGeneration.from_pretrained(MODEL_ID)
    model.save_pretrained(SAVE_PATH)
    
    print("Download complete!")