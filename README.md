# Fine-Tune Qwen LLM for Bangla Sentiment Analysis

This project demonstrates fine-tuning the Qwen2.5-0.5B-Instruct model on the SentiGOLD dataset for Bangla sentiment analysis using Unsloth for efficient training.

## Description

This repository contains scripts and configurations for fine-tuning a large language model (LLM) specifically for sentiment analysis in the Bangla language. The project uses the SentiGOLD dataset, which is a comprehensive sentiment analysis dataset for Bangla text, and fine-tunes the Qwen2.5-0.5B-Instruct model using the Unsloth library for optimized performance.

The fine-tuning process includes:
- Data preparation and preprocessing
- Model fine-tuning with LoRA (Low-Rank Adaptation)
- Inference testing
- Comprehensive error handling and fallback mechanisms

## Features

- **Efficient Fine-Tuning**: Uses Unsloth library for 2x faster training and 50% less memory usage
- **Bangla Language Support**: Specialized for Bangla sentiment analysis
- **LoRA Implementation**: Parameter-efficient fine-tuning with minimal computational requirements
- **Comprehensive Error Handling**: Includes MLX patching and fallback mechanisms
- **Modular Scripts**: Separate scripts for data preparation, fine-tuning, and inference
- **Sample Dataset**: Includes sample data for quick testing and development

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd fine-tune-llm
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Ensure you have the required hardware:
   - GPU recommended for faster training
   - At least 8GB RAM for CPU training

## Dataset

The project uses the SentiGOLD dataset, which contains Bangla text samples with sentiment labels.

### Dataset Details
- **Source**: SentiGOLD dataset from Hugging Face (`SayedShaun/sentigold`)
- **Language**: Bangla
- **Task**: Sentiment Analysis
- **Labels**: Positive, Negative, Neutral
- **Format**: JSONL and CSV formats included

### Kaggle Dataset Link
For more information and access to the full dataset, visit: [5K Bangla Corpus Data](https://www.kaggle.com/code/joy11117/5k-bangla-corpus-data)

The dataset includes:
- Text samples in Bangla
- Sentiment polarity labels (WP/SP for positive, WN/SN for negative, NU for neutral)
- Domain information
- Sample files: `data/sentigold_sample.jsonl` and `data/sentigold_sample.csv`

## Fine-Tuning

The fine-tuning process uses the Qwen2.5-0.5B-Instruct model with the following configuration:

### Model Configuration
- **Base Model**: `unsloth/Qwen2.5-0.5B-Instruct`
- **Max Sequence Length**: 384 tokens
- **Batch Size**: 2 (with gradient accumulation)
- **Learning Rate**: 1e-4
- **Epochs**: 2
- **LoRA Rank**: 4
- **Target Modules**: q_proj, v_proj

### Kaggle Fine-Tune Link
For a complete Kaggle notebook demonstrating the fine-tuning process, visit: [Fine-Tune Qwen](https://www.kaggle.com/code/joy11117/finetune-qwen)

### Training Process
1. **Data Preparation**: Load and format the SentiGOLD dataset
2. **Model Setup**: Initialize Qwen model with Unsloth optimizations
3. **LoRA Configuration**: Apply parameter-efficient fine-tuning
4. **Training**: Fine-tune on sentiment analysis task
5. **Evaluation**: Test inference on sample texts

## Usage

### Data Preparation
Prepare the dataset by running:
```bash
python scripts/prepare_data.py
```

### Fine-Tuning
Start the fine-tuning process:
```bash
python scripts/finetune.py
```

### Inference
Run inference on new texts (inference script to be implemented):
```bash
python scripts/infer.py
```

## Requirements

The project requires the following Python packages:

- `transformers` - For model and tokenizer handling
- `datasets` - For dataset loading and processing
- `accelerate` - For distributed training
- `evaluate` - For model evaluation
- `peft` - For parameter-efficient fine-tuning
- `bitsandbytes` - For 4-bit quantization
- `torch` - PyTorch framework
- `mlx-lm` - MLX language model support
- `unsloth` - Optimized training library
- `pandas` - Data manipulation

## Project Structure

```
fine-tune-llm/
├── README.md
├── requirements.txt
├── data/
│   ├── sentigold_sample.jsonl
│   └── sentigold_sample.csv
├── scripts/
│   ├── finetune.py
│   ├── prepare_data.py
│   └── infer.py
└── .gitignore
```

## Key Scripts

- **`scripts/finetune.py`**: Main fine-tuning script with comprehensive error handling
- **`scripts/prepare_data.py`**: Data preparation and conversion script
- **`scripts/infer.py`**: Inference script for testing the fine-tuned model

## Configuration

Key parameters can be modified in `scripts/finetune.py`:

- `MODEL_NAME`: Base model to fine-tune
- `MAX_SEQ_LENGTH`: Maximum sequence length for tokenization
- `BATCH_SIZE`: Training batch size
- `LEARNING_RATE`: Learning rate for optimization
- `NUM_EPOCHS`: Number of training epochs
- `SAMPLE_SIZE`: Number of samples to use for training

## Troubleshooting

### Common Issues

1. **MLX Errors**: The script includes automatic MLX patching to handle compatibility issues
2. **Memory Issues**: Reduce batch size or use gradient accumulation
3. **CUDA Errors**: Ensure proper CUDA installation and GPU availability

### Fallback Mechanisms

The fine-tuning script includes:
- Automatic MLX detection patching
- Memory cleanup routines
- Fallback model loading if primary approach fails
- Partial model saving on training interruption

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- [Unsloth](https://github.com/unslothai/unsloth) for optimized training
- [Qwen](https://github.com/QwenLM/Qwen) for the base model
- [SentiGOLD Dataset](https://huggingface.co/datasets/SayedShaun/sentigold) for training data
- [Kaggle](https://kaggle.com) for hosting the dataset and fine-tuning notebooks