# Qwen-VL Fine-tuning with Attention-based Bounding Box Loss

This extension to the original qwen-vl-finetune repository adds support for computing an additional loss based on the attention weights of visual tokens compared to bounding box coordinates.

## Overview

The modified training pipeline includes:

1. **Custom Trainer**: `CustomQwenVLTrainer` extends the standard HuggingFace Trainer to compute an additional loss term based on attention weights and bounding box coordinates.
2. **Attention Loss**: Computes the difference between the attention weights of visual tokens and the expected attention based on bounding box locations.
3. **Data Processing**: Modified data processing to include bounding box coordinates in the training data.

## Key Modifications

### 1. Custom Trainer (`qwenvl/train/custom_trainer.py`)

- Extends the standard Trainer class
- Computes attention-based loss using the 15th layer of the model
- Combines the attention loss with the standard language modeling loss

### 2. Data Processing (`qwenvl/data/data_processor.py`)

- Modified `preprocess_qwen_visual` to handle `bbox_coords` in the source data
- Updated `DataCollatorForSupervisedDataset` and `FlattenedDataCollatorForSupervisedDataset` to handle bounding box coordinates
- Added support for bounding box data in the batch

### 3. Training Script (`qwenvl/train/train_qwen.py`)

- Uses the custom trainer instead of the standard one
- Accepts additional training arguments for attention loss weight and layer index

## Data Format

To use the attention-based bounding box loss, your training data should include `bbox_coords` in each sample:

```json
[
  {
    "id": "sample_001",
    "image": "/path/to/image.jpg",
    "conversations": [
      {
        "from": "human",
        "value": "<image>\nWhat is the red car?"
      },
      {
        "from": "gpt",
        "value": "The red car is a sports car."
      }
    ],
    "bbox_coords": [
      [0.1, 0.2, 0.4, 0.6],  // Normalized coordinates [x1, y1, x2, y2]
      [0.5, 0.3, 0.8, 0.9],
      ...
    ]
  }
]
```

Bounding box coordinates should be normalized to [0, 1] range where:
- x1, y1: top-left corner
- x2, y2: bottom-right corner

## Training

To train with the attention-based loss, use the standard training script with additional arguments:

```bash
python -m torch.distributed.launch --nproc_per_node=8 qwenvl/train/train_qwen.py \
    --model_name_or_path path/to/qwen2.5-vl-7b-instruct \
    --data_path path/to/your/data.json \
    --output_dir path/to/output \
    --attention_loss_weight 0.1 \
    --attention_layer_idx 14  # 15th layer (0-indexed)
```

## Parameters

- `attention_loss_weight`: Weight for the attention-based loss term (default: 0.1)
- `attention_layer_idx`: Index of the transformer layer to extract attention from (default: 14 for 15th layer)

## How It Works

1. During forward pass, the model computes attention weights for all layers
2. The custom trainer extracts attention weights from the specified layer (default: 15th layer)
3. For visual tokens, it computes the average attention across all heads
4. It reshapes the attention weights to match the visual grid dimensions
5. It compares the attention map with the expected attention based on bounding box locations
6. The MSE loss between actual and expected attention maps is added to the total loss

This approach encourages the model to attend to relevant visual regions (defined by bounding boxes) when generating answers.