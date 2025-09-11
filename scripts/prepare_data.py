from datasets import load_dataset
import pandas as pd

# Load the SentiGOLD dataset
dataset = load_dataset("SayedShaun/sentigold", split="train")

# Save a subset for fine-tuning
# dataset = dataset.shuffle(seed=42).select(range(5000))  # 5k samples for quick training
dataset.to_json("data/sentigold_sample.jsonl")


# Convert JSONL to CSV
df = pd.read_json("data/sentigold_sample.jsonl", lines=True)
df.to_csv("data/sentigold_sample.csv", index=False)

