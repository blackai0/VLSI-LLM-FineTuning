import torch
import gc
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, TrainingArguments
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer

# --- Clear out GPU memory before starting ---
torch.cuda.empty_cache()
gc.collect()

# 1. Model Configuration
MODEL_ID = "Qwen/Qwen2.5-Coder-1.5B-Instruct"

# 2. Configure 4-bit Quantization 
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16
)

# 3. Load Tokenizer & Model
print("Loading the 1.5B model... This will take a moment.")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    device_map={"": 0} 
)

# 4. Prepare for LoRA
model = prepare_model_for_kbit_training(model)

lora_config = LoraConfig(
    r=8,                     
    lora_alpha=16,
    target_modules=["q_proj", "v_proj"], 
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# 5. Load Dataset
dataset = load_dataset("json", data_files="chip_dataset.jsonl", split="train")

# 6. Classic Training Arguments 
training_args = TrainingArguments(
    output_dir="./chip-design-model",
    per_device_train_batch_size=1,       
    gradient_accumulation_steps=8,       
    optim="paged_adamw_8bit",            
    logging_steps=10,                    # Updated to log every 10 steps to keep the console clean
    learning_rate=2e-4,
    bf16=True,                           
    fp16=False,                          
    max_grad_norm=0.3,
    num_train_epochs=3,                  # <--- INCREASED TO 3 EPOCHS
    gradient_checkpointing=True         
)

# 7. Initialize Trainer
trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    args=training_args,
    processing_class=tokenizer  
)

# 8. Train & Save
print("Starting 3-Epoch training! Grab a coffee, this will take about an hour...")
trainer.train()

print("Saving your upgraded chip design adapter...")
trainer.model.save_pretrained("./chip-design-model-adapter")
tokenizer.save_pretrained("./chip-design-model-adapter")
print("Training Complete! Upgraded adapter saved.")