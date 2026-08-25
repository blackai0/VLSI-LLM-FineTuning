from datasets import load_dataset
import json

# 1. Download the pre-compiled dataset from Hugging Face
print("Downloading Verilog dataset from Hugging Face... (This might take a minute)")
# We are using 'emilgoh/verilog-dataset-v2' which contains instruction-to-code pairs
dataset = load_dataset("emilgoh/verilog-dataset-v2", split="train")

# 2. Open a JSONL file to save the formatted data
formatted_data_path = "chip_dataset.jsonl"
print(f"Formatting and saving to {formatted_data_path}...")

valid_count = 0

with open(formatted_data_path, "w", encoding="utf-8") as f:
    for row in dataset:
        # Extract the prompt instruction and the output Verilog code
        instruction = row.get("instruction", "")
        verilog_code = row.get("output", "")
        
        # STRICT FILTERING FOR 4GB VRAM:
        # 1 token is roughly 4 characters. We limit sequence length to ~512 tokens.
        # Therefore, we skip examples where the Verilog code is longer than 1500 characters.
        if len(verilog_code) > 1500 or len(verilog_code) < 50:
            continue
            
        # Format strictly into ChatML (System, User, Assistant)
        chatml_format = {
            "messages": [
                {"role": "system", "content": "You are an expert design verification engineer and IC designer."},
                {"role": "user", "content": instruction},
                {"role": "assistant", "content": f"```systemverilog\n{verilog_code}\n```"}
            ]
        }
        
        # Write the JSON string to the file
        f.write(json.dumps(chatml_format) + "\n")
        valid_count += 1
        
        # Stop after collecting 2,000 high-quality, short examples. 
        # This is enough data to teach the model syntax without taking 24 hours to train.
        if valid_count >= 2000:
            break

print(f"Successfully saved {valid_count} formatted Verilog examples to {formatted_data_path}!")
print("You are now ready to run the training script.")