import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, TrainingArguments, Trainer, DataCollatorForLanguageModeling
from peft import LoraConfig, get_peft_model, TaskType

# 1. Load dataset
dataset = load_dataset("json", data_files="data/sentigold_sample.jsonl", split="train")

model_name = "Qwen/Qwen3-0.6B-MLX-4bit"
tokenizer = AutoTokenizer.from_pretrained(model_name)

def tokenize(example):
    return tokenizer(example["text"], truncation=True, padding="max_length", max_length=128)

tokenized_ds = dataset.map(tokenize, batched=True, remove_columns=["text"])

# 2. Load 4-bit quantized model
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
)
model = AutoModelForCausalLM.from_pretrained(model_name, quantization_config=bnb_config, device_map="auto")

# 3. LoRA configuration
lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type=TaskType.CAUSAL_LM,
)
model = get_peft_model(model, lora_config)

# 4. Data collator
data_collator = DataCollatorForLanguageModeling(tokenizer, mlm=False)

# 5. Training arguments
training_args = TrainingArguments(
    output_dir="./results",
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    logging_steps=50,
    save_strategy="epoch",
    evaluation_strategy="epoch",
    learning_rate=2e-4,
    num_train_epochs=1,
    fp16=True,
)

# 6. Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_ds,
    eval_dataset=tokenized_ds.select(range(1000)),
    data_collator=data_collator,
)

trainer.train()

# 7. Save LoRA adapters
model.save_pretrained("./bangla_lora_model")
tokenizer.save_pretrained("./bangla_lora_model")
print("✅ Fine-tuning complete. LoRA adapters saved to ./bangla_lora_model")
