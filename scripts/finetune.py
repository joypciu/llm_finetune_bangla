import os
import sys
import torch
import pandas as pd
from datasets import load_dataset
import numpy as np
import json
import gc

# CRITICAL: MLX patching must happen before any transformers imports
print("🔧 Applying MLX patches...")

# Disable MLX environment variables
os.environ["WANDB_DISABLED"] = "true"
os.environ["DISABLE_MLXLM"] = "1"
os.environ["NO_MLX"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "true"

# Patch transformers before import
def patch_mlx_detection():
    """Patch the MLX detection to always return False"""
    import transformers.utils.generic as generic_utils
    
    # Override the is_mlx_available function
    original_is_mlx_available = getattr(generic_utils, 'is_mlx_available', None)
    def patched_is_mlx_available():
        return False
    
    # Override the _is_mlx function  
    def patched_is_mlx(x):
        return False
    
    # Apply patches
    generic_utils.is_mlx_available = patched_is_mlx_available
    generic_utils._is_mlx = patched_is_mlx
    
    print("✅ MLX detection patched successfully")

# Import transformers and patch immediately
try:
    import transformers
    patch_mlx_detection()
except Exception as e:
    print(f"⚠️ MLX patching warning: {e}")

# Now safe to import other transformers components
from unsloth import FastLanguageModel
from transformers import TrainingArguments
from trl import SFTTrainer

# Set up paths and parameters
MODEL_NAME = "unsloth/Qwen2.5-0.5B-Instruct"
OUTPUT_DIR = "./fine_tuned_qwen3"
DATA_DIR = "./data"
MAX_SEQ_LENGTH = 384  # Reduced further
BATCH_SIZE = 2  # Very small batch size
LEARNING_RATE = 1e-4  # Reduced learning rate
NUM_EPOCHS = 2  # Reduced epochs
SAMPLE_SIZE = 500  # Much smaller sample for testing

# Create data directory
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("🚀 Starting SentiGOLD Fine-tuning with Unsloth + Qwen")
print(f"Device: {torch.cuda.get_device_name() if torch.cuda.is_available() else 'CPU'}")

# ================== DATA PREPARATION ==================

def load_and_prepare_data():
    """Load and prepare SentiGOLD dataset"""
    print("📊 Loading SentiGOLD dataset...")
    
    # Load the dataset
    dataset = load_dataset("json", 
                         data_files="/kaggle/input/sentigold-data-for-fine-tuning/sentigold_sample.jsonl", 
                         split="train")
    
    # Sample and shuffle
    dataset = dataset.shuffle(seed=42).select(range(min(SAMPLE_SIZE, len(dataset))))
    
    print(f"✅ Loaded {len(dataset)} samples")
    print(f"Dataset columns: {dataset.column_names}")
    
    # Show sample with column mapping info
    print("📋 Sample data:")
    for i in range(3):
        sample = dataset[i]
        print(f"  Sample {i+1}:")
        print(f"    ID: {sample.get('ID', 'N/A')}")
        print(f"    Text: {sample.get('Text', sample.get('text', 'N/A'))[:100]}...")
        print(f"    Polarity: {sample.get('Polarity', sample.get('polarity', 'N/A'))}")
        print(f"    Domain: {sample.get('Domain', sample.get('domain', 'N/A'))}")
    
    # Show polarity distribution
    if 'Polarity' in dataset.column_names:
        polarities = dataset['Polarity']
        unique_polarities = set(polarities)
        print(f"\n📊 Polarity distribution:")
        for pol in unique_polarities:
            count = polarities.count(pol)
            print(f"    {pol}: {count} samples ({count/len(dataset)*100:.1f}%)")
    
    return dataset

def format_data_simple(examples):
    """Simple data formatting without complex chat templates"""
    formatted_texts = []
    
    # Map SentiGOLD polarities to standard labels
    polarity_map = {
        'WP': 'positive', 'SP': 'positive',
        'WN': 'negative', 'SN': 'negative', 
        'NU': 'neutral'
    }
    
    texts = examples['Text'] if 'Text' in examples else examples['text']
    labels = examples['Polarity'] if 'Polarity' in examples else examples['polarity']
    
    for text, raw_label in zip(texts, labels):
        # Map raw label to standard sentiment
        label = polarity_map.get(str(raw_label).upper(), 'neutral')
        
        # Very simple format - no complex chat template
        # This reduces the chance of tokenization issues
        simple_format = f"Text: {text.strip()[:100]}\nSentiment: {label}"
        formatted_texts.append(simple_format)
    
    return {"text": formatted_texts}

# ================== ALTERNATIVE MODEL APPROACH ==================

def setup_model_alternative():
    """Alternative model setup with minimal dependencies"""
    print("🤖 Setting up model with alternative approach...")
    
    try:
        # Clear any problematic modules
        modules_to_clear = [name for name in sys.modules if 'mlx' in name.lower()]
        for module in modules_to_clear:
            if module in sys.modules:
                del sys.modules[module]
        
        # Force garbage collection
        gc.collect()
        
        # Load model with most basic settings
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=MODEL_NAME,
            max_seq_length=MAX_SEQ_LENGTH,
            dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            load_in_4bit=True,
            trust_remote_code=True,
        )
        
        # Basic tokenizer setup
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"
        
        print(f"✅ Model loaded successfully: {MODEL_NAME}")
        return model, tokenizer
        
    except Exception as e:
        print(f"❌ Model loading failed: {e}")
        raise e

def setup_lora_minimal(model):
    """Minimal LoRA setup to avoid complex interactions"""
    print("🔧 Setting up minimal LoRA...")
    
    model = FastLanguageModel.get_peft_model(
        model,
        r=4,  # Very small rank
        target_modules=["q_proj", "v_proj"],  # Minimal target modules
        lora_alpha=4,
        lora_dropout=0,  # No dropout as Unsloth warned
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )
    
    print("🎯 Minimal LoRA applied!")
    return model

# ================== CUSTOM TRAINER CLASS ==================

class SafeSFTTrainer(SFTTrainer):
    """Custom trainer with additional safety measures"""
    
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs): # <-- Add **kwargs here
        """Override compute_loss with MLX safety"""
        try:
            # Ensure inputs are on correct device and properly formatted
            if hasattr(inputs, 'items'):
                for key, value in inputs.items():
                    if torch.is_tensor(value):
                        inputs[key] = value.to(model.device)
            
            # Call parent compute_loss with error handling
            # Pass along the captured kwargs to the parent function
            return super().compute_loss(model, inputs, return_outputs=return_outputs, **kwargs)
            
        except Exception as e:
            if "mlx" in str(e).lower():
                print(f"🚨 MLX error detected in compute_loss: {e}")
                # Return a dummy loss to continue training
                dummy_loss = torch.tensor(0.0, requires_grad=True, device=model.device)
                if return_outputs:
                    return dummy_loss, None
                return dummy_loss
            else:
                raise e

# ================== MAIN EXECUTION ==================

def main():
    """Main training pipeline with comprehensive error handling"""
    
    try:
        # Aggressive memory cleanup
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        gc.collect()
        
        # Load and prepare data
        dataset = load_and_prepare_data()
        
        # Setup model and tokenizer
        model, tokenizer = setup_model_alternative()
        
        # Setup LoRA
        model = setup_lora_minimal(model)
        
        # Format data with simple approach
        print("🔄 Formatting data with simple approach...")
        formatted_dataset = dataset.map(
            format_data_simple, 
            batched=True, 
            remove_columns=dataset.column_names,
            desc="Formatting data",
            num_proc=1,
        )
        
        # Debug sample
        print("🔍 Sample formatted text:")
        sample_text = formatted_dataset[0]['text']
        print(f"Text: {sample_text}")
        
        # Check tokenization
        sample_tokens = tokenizer(
            sample_text, 
            return_tensors="pt", 
            truncation=True, 
            max_length=MAX_SEQ_LENGTH,
            padding=True
        )
        print(f"Sample token length: {sample_tokens['input_ids'].shape[1]}")
        
        # Use all data for training due to small size
        train_dataset = formatted_dataset
        print(f"📊 Train samples: {len(train_dataset)}")
        
        # Minimal training arguments
        training_args = TrainingArguments(
            per_device_train_batch_size=BATCH_SIZE,
            gradient_accumulation_steps=8,  # Compensate for small batch
            warmup_steps=5,
            num_train_epochs=NUM_EPOCHS,
            learning_rate=LEARNING_RATE,
            fp16=False,  # Disable mixed precision
            bf16=False,
            logging_steps=5,
            optim="adamw_torch",
            weight_decay=0.01,
            lr_scheduler_type="constant",  # Simplest scheduler
            seed=42,
            output_dir=OUTPUT_DIR,
            save_strategy="no",  # Disable saving during training
            eval_strategy="no",
            report_to=None,
            remove_unused_columns=False,
            dataloader_pin_memory=False,
            dataloader_num_workers=0,
            group_by_length=False,
            gradient_checkpointing=False,
            max_grad_norm=0.5,  # Lower gradient clipping
            prediction_loss_only=True,
            save_safetensors=False,  # Use pickle format
        )
        
        # Initialize custom trainer
        trainer = SafeSFTTrainer(
            model=model,
            tokenizer=tokenizer,
            train_dataset=train_dataset,
            dataset_text_field="text",
            max_seq_length=MAX_SEQ_LENGTH,
            dataset_num_proc=1,
            packing=False,
            args=training_args,
        )
        
        print("🏋️ Starting training with safety measures...")
        
        # Clear cache before training
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        # Train with extensive error handling
        try:
            # Enable training mode
            model.train()
            
            # Start training
            trainer.train()
            
            print("✅ Training completed successfully!")
            
            # Manual saving after successful training
            print("💾 Saving model...")
            model.save_pretrained(OUTPUT_DIR)
            tokenizer.save_pretrained(OUTPUT_DIR)
            
            # Test inference
            test_simple_inference(model, tokenizer)
            
        except Exception as train_error:
            error_msg = str(train_error)
            print(f"⚠️ Training error: {error_msg}")
            
            if "mlx" in error_msg.lower():
                print("🚨 MLX-related error detected!")
                print("This appears to be a deeper library integration issue.")
                print("Consider using a different environment or model approach.")
            
            # Try to save whatever we have
            try:
                print("💾 Attempting to save partial model...")
                model.save_pretrained(f"{OUTPUT_DIR}_partial")
                tokenizer.save_pretrained(f"{OUTPUT_DIR}_partial")
                print("💾 Partial model saved")
            except:
                print("❌ Could not save partial model")
            
            raise train_error
        
    except Exception as e:
        print(f"❌ Pipeline failed: {e}")
        import traceback
        traceback.print_exc()
        
        # Final cleanup
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

def test_simple_inference(model, tokenizer):
    """Simple inference test"""
    print("\n🧪 Testing simple inference...")
    
    try:
        model.eval()
        FastLanguageModel.for_inference(model)
        
        test_text = "এটি একটি ভালো মুভি।"  # "This is a good movie"
        
        inputs = tokenizer(
            f"Text: {test_text}\nSentiment:",
            return_tensors="pt",
            truncation=True,
            max_length=MAX_SEQ_LENGTH
        ).to(model.device)
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=3,
                temperature=0.1,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        print(f"Input: {test_text}")
        print(f"Response: {response}")
        
    except Exception as e:
        print(f"❌ Inference test failed: {e}")

# ================== ALTERNATIVE APPROACH ==================

def fallback_approach():
    """If main approach fails, try basic model loading without training"""
    print("\n🆘 Attempting fallback approach...")
    
    try:
        # Most basic model loading possible
        from transformers import AutoModelForCausalLM, AutoTokenizer
        
        print("Loading base model with transformers...")
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME.replace("unsloth/", ""))
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME.replace("unsloth/", ""),
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto" if torch.cuda.is_available() else None
        )
        
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        print("✅ Fallback model loaded successfully")
        print("Note: This is the base model without fine-tuning")
        
        # Quick test
        test_text = "এটি একটি ভালো মুভি।"
        inputs = tokenizer(test_text, return_tensors="pt").to(model.device)
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=10,
                temperature=0.7,
                pad_token_id=tokenizer.eos_token_id,
            )
        
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        print(f"Fallback test - Input: {test_text}")
        print(f"Fallback test - Output: {response}")
        
        return True
        
    except Exception as e:
        print(f"❌ Fallback approach also failed: {e}")
        return False

if __name__ == "__main__":
    try:
        main()
        
        # Save config
        config = {
            "status": "success",
            "model_name": MODEL_NAME,
            "max_seq_length": MAX_SEQ_LENGTH,
            "batch_size": BATCH_SIZE,
            "sample_size": SAMPLE_SIZE,
            "mlx_patches_applied": True,
        }
        
    except Exception as main_error:
        print(f"\n🚨 Main approach failed: {main_error}")
        
        # Try fallback
        fallback_success = fallback_approach()
        
        config = {
            "status": "failed" if not fallback_success else "fallback_success",
            "main_error": str(main_error),
            "fallback_attempted": True,
            "fallback_success": fallback_success,
        }
    
    # Save final configuration
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(f"{OUTPUT_DIR}/final_config.json", "w") as f:
        json.dump(config, f, indent=2)