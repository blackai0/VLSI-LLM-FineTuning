from huggingface_hub import hf_hub_download

repo_id = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
target_dir = "./merged-chip-model"

print("Downloading pristine tokenizer files...")
files_to_fix = ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"]

for file in files_to_fix:
    hf_hub_download(
        repo_id=repo_id, 
        filename=file, 
        local_dir=target_dir, 
        local_dir_use_symlinks=False
    )
    print(f"Successfully replaced: {file}")

print("\nDone! The corrupted files are gone. You are ready to convert.")