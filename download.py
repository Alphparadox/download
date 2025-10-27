import os
from transformers import AutoProcessor, LlavaForConditionalGeneration

MODEL_ID = "llava-hf/llava-1.5-7b-hf"
# Use an absolute path in your home directory
SAVE_PATH = "/home/naveenkumar/load/llava-model-local"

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