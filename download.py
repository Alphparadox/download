import os
from transformers import AutoProcessor, LlavaForConditionalGeneration

# =============================================================================
# ⚡ NEW "BEST" 13B MODEL ⚡
# This is the LLaVA 1.6 model, which has the best reasoning.
# =============================================================================
MODEL_ID = "llava-hf/llava-v1.6-vicuna-13b-hf"

# A new save path for the 13B model
SAVE_PATH = "/home/naveenkumar/load/llava-v1.6-vicuna-13b"
# =============================================================================


if os.path.exists(SAVE_PATH):
    print(f"Directory {SAVE_PATH} already exists. Skipping download.")
else:
    print(f"Downloading model {MODEL_ID} to {SAVE_PATH}...")
    
    # Download and save processor
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    processor.save_pretrained(SAVE_PATH)
    
    # Download and save model
    model = LlavaForConditionalGeneration.from_pretrained(MODEL_ID)
    model.save_pretrained(SAVE_PATH)
    
    print("Download complete!")