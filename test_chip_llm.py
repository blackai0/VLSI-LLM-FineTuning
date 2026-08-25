import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

# 1. Paths
BASE_MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
ADAPTER_PATH = "./chip-design-model-adapter"

# 2. Configure 4-bit Loading 
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16
)

print("Loading Base Model & Tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
tokenizer.pad_token = tokenizer.eos_token

base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL, 
    quantization_config=bnb_config, 
    device_map={"": 0},
    torch_dtype=torch.bfloat16
)

# 3. Attach Your Trained Adapter
print("Attaching your custom Chip Design LoRA adapter...")
model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)

# 4. The Prompt 
prompt = [
    {"role": "system", "content": "You are an expert design verification engineer and IC designer."},
    {"role": "user", "content": "Write a SystemVerilog assertion to check that signal 'req' is followed by 'ack' within 1 to 3 clock cycles."}
]

# 5. Format and Generate
print("\n--- Generating Response ---\n")

# THE FIX: 2-step tokenization to bypass the dictionary shape error
formatted_prompt = tokenizer.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(formatted_prompt, return_tensors="pt").to("cuda")

# Unpack the inputs using ** to feed both input_ids and attention_mask cleanly
outputs = model.generate(
    **inputs, 
    max_new_tokens=150, 
    temperature=0.2,
    do_sample=True,
    pad_token_id=tokenizer.eos_token_id
)

# THE CLEANUP: Slice the output so it only prints the new code, not the original prompt
input_length = inputs["input_ids"].shape[1]
generated_tokens = outputs[0][input_length:]
print(tokenizer.decode(generated_tokens, skip_special_tokens=True))