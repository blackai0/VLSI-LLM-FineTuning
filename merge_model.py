import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE_MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
ADAPTER_PATH = "./chip-design-model-adapter"
MERGED_PATH = "./merged-chip-model"

print("1. Loading base model into system RAM (BF16)...")
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    torch_dtype=torch.bfloat16,
    device_map="cpu" 
)
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

print("2. Attaching your custom adapter...")
model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)

print("3. Merging weights permanently... (This takes a minute)")
model = model.merge_and_unload()

print("4. Saving the standalone merged model...")
model.save_pretrained(MERGED_PATH)
tokenizer.save_pretrained(MERGED_PATH)
print("Success! Model merged into the ./merged-chip-model folder.")