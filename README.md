# Fruit Detection & Classification System

A comprehensive deep learning project for fruit detection and classification, designed as a **scientific learning resource** with extensive documentation.

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Project Structure](#project-structure)
- [Model Architectures](#model-architectures)
- [Training Guide](#training-guide)
- [Detection Guide](#detection-guide)
- [Evaluation Guide](#evaluation-guide)
- [Configuration Reference](#configuration-reference)
- [Scientific Background](#scientific-background)
- [API Reference](#api-reference)
- [Troubleshooting](#troubleshooting)

## 🔬 Overview

This project implements a complete pipeline for:
1. **Training** CNN models for fruit classification (100 classes)
2. **Detecting** fruits in real-time video
3. **Evaluating** model performance with comprehensive metrics

### Educational Focus

Every module includes:
- 📚 Mathematical foundations
- 💡 Design rationale ("Why This Matters")
- 📖 References to academic papers
- 🔍 Step-by-step explanations

## ✨ Features

### Model Training
- 5 CNN architectures (CustomCNN, VGG16, ResNet50, EfficientNet, MobileNet)
- Transfer learning with ImageNet pre-trained weights
- Fine-tuning support for improved accuracy
- Comprehensive data augmentation
- Early stopping, learning rate scheduling, model checkpointing

### Real-time Detection
- Video and webcam support
- FPS counter and performance metrics
- Contour-based object localization
- Non-maximum suppression (NMS)
- Output video saving

### Evaluation & Visualization
- Confusion matrix analysis
- ROC-AUC curves (multi-class)
- Top-K accuracy
- Cohen's Kappa, Matthews Correlation Coefficient
- Automated report generation

## 🛠️ Installation

### Prerequisites

- Python 3.8+
- CUDA 11.x (optional, for GPU acceleration)

### Install Dependencies

```bash
# Clone the repository
git clone <repository-url>
cd fruit_detection

# Create virtual environment (recommended)
python -m venv .venv
.venv\Scripts\activate  # Windows
# source .venv/bin/activate  # Linux/macOS

# Install dependencies
pip install -r requirements.txt
```

### Verify Installation

```bash
python -c "from src import setup_logger; print('✓ Installation successful')"
```

### Download Dataset

The dataset is not included in this repository due to size. Download the **Fruits-100** dataset:

1. **Option A: Kaggle** (Recommended)
   ```bash
   # Install Kaggle CLI
   pip install kaggle
   
   # Download dataset (requires Kaggle API key)
   kaggle datasets download -d marquis03/fruits-100
   unzip fruits-100.zip -d dataset/
   ```

2. **Option B: Manual Download**
   - Download from [Kaggle Fruits-100](https://www.kaggle.com/datasets/marquis03/fruits-100)
   - Extract to `dataset/` folder

3. **Expected Structure**
   ```
   dataset/
   ├── train1/          # Training images (100 class folders)
   ├── val1/            # Validation images
   ├── test1/           # Test images
   └── classname.txt    # List of 100 class names
   ```

## 🚀 Quick Start

### 1. Train a Model

```bash
# Train with default settings (VGG16)
python train.py

# Train with specific architecture
python train.py --model ResNet50 --epochs 30

# Dry run (check configuration without training)
python train.py --model EfficientNetB0 --dry-run
```

### 2. Run Detection

```bash
# Webcam detection
python detect.py --source 0

# Video file detection
python detect.py --source video.mp4 --save --output result.mp4
```

### 3. Evaluate Model

```bash
# Evaluate trained model
python evaluate.py --model checkpoints/best_model.h5 --report
```

## 📁 Project Structure

```
fruit_detection/
├── config/
│   └── config.yaml              # Centralized configuration
├── src/
│   ├── data/
│   │   ├── data_loader.py       # Data loading utilities
│   │   └── augmentation.py      # Augmentation policies
│   ├── models/
│   │   ├── architectures.py     # CNN architectures
│   │   └── callbacks.py         # Training callbacks
│   ├── training/
│   │   └── trainer.py           # Training pipeline
│   ├── evaluation/
│   │   ├── metrics.py           # Evaluation metrics
│   │   └── reporter.py          # Report generation
│   ├── detection/
│   │   └── detector.py          # Real-time detection
│   ├── visualization/
│   │   └── plots.py             # Plotting utilities
│   └── utils/
│       ├── logger.py            # Logging system
│       └── config_loader.py     # Configuration management
├── train.py                     # CLI: Train models
├── detect.py                    # CLI: Run detection
├── evaluate.py                  # CLI: Evaluate models
├── dataset/                     # Dataset directory
│   ├── train1/
│   ├── val1/
│   ├── test1/
│   └── classname.txt
└── requirements.txt
```

## 🧠 Model Architectures

| Model | Parameters | ImageNet Accuracy | Best For |
|-------|------------|-------------------|----------|
| CustomCNN | ~45M | N/A | Learning/debugging |
| VGG16 | 138M | 71.3% | High accuracy |
| ResNet50 | 25.6M | 75.9% | Good balance |
| EfficientNetB0 | 5.3M | 77.1% | Best accuracy/size |
| MobileNetV2 | 3.4M | 72.0% | Fast inference |

### Architecture Selection Guide

```python
# For highest accuracy
python train.py --model EfficientNetB0

# For fastest inference (mobile/edge)
python train.py --model MobileNetV2

# For learning CNN fundamentals
python train.py --model CustomCNN

# For classical deep learning
python train.py --model VGG16
```

## 📖 Training Guide

### Basic Training

```bash
python train.py --model VGG16 --epochs 20
```

### Advanced Training

```bash
python train.py \
    --model ResNet50 \
    --epochs 50 \
    --lr 0.0001 \
    --batch-size 32 \
    --fine-tune \
    --output-dir results/my_experiment
```

### Training Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--model` | VGG16 | Architecture to use |
| `--epochs` | 20 | Number of training epochs |
| `--lr` | 1e-4 | Learning rate |
| `--batch-size` | 32 | Samples per batch |
| `--fine-tune` | False | Enable fine-tuning |
| `--no-freeze` | False | Train all layers |

### Monitoring Training

TensorBoard is enabled by default:

```bash
tensorboard --logdir results/experiment/tensorboard
```

## 🎥 Detection Guide

### Video Detection

```bash
# Webcam
python detect.py --source 0

# Video file
python detect.py --source video.mp4

# Save output
python detect.py --source video.mp4 --save --output output.mp4
```

### Image Detection

```bash
python detect.py --source image.jpg --image
```

### Detection Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--source` | 0 | Video source (0=webcam) |
| `--confidence` | 0.6 | Detection threshold |
| `--model` | config | Path to trained model |
| `--save` | False | Save output video |
| `--no-nms` | False | Disable NMS |

## 📊 Evaluation Guide

### Run Evaluation

```bash
python evaluate.py --model checkpoints/best_model.h5
```

### Generate Report

```bash
python evaluate.py \
    --model checkpoints/best_model.h5 \
    --report \
    --save-plots \
    --output-dir results/evaluation
```

### Available Metrics

- **Basic**: Accuracy, Precision, Recall, F1 Score
- **Advanced**: Cohen's Kappa, Matthews Correlation Coefficient
- **Multi-class**: Top-K Accuracy, ROC-AUC
- **Per-class**: Confusion Matrix Analysis

## ⚙️ Configuration Reference

The `config/config.yaml` file provides centralized configuration with these sections:

### Data Configuration

```yaml
data:
  train_dir: "dataset/train1"
  val_dir: "dataset/val1"
  img_height: 224
  img_width: 224
  batch_size: 32
```

### Model Configuration

```yaml
model:
  name: "VGG16"
  pretrained: true
  freeze_base: true
  fine_tune: false
  dropout_rate: 0.5
```

### Training Configuration

```yaml
training:
  epochs: 20
  learning_rate: 0.0001
  optimizer: "adam"
  early_stopping: true
  early_stopping_patience: 5
```

## 🔬 Scientific Background

### Transfer Learning

We use pre-trained ImageNet weights because:
1. Lower layers learn generic features (edges, textures)
2. These features transfer well to new tasks
3. Significantly faster training and better results with limited data

### Data Augmentation

Augmentation prevents overfitting by creating synthetic variations:
- **Rotation**: Handle objects at different orientations
- **Shift**: Robustness to object position
- **Zoom**: Scale invariance
- **Flip**: Symmetric objects

### Evaluation Metrics

- **Accuracy**: Correct predictions / Total predictions
- **Precision**: TP / (TP + FP) - "How accurate are positive predictions?"
- **Recall**: TP / (TP + FN) - "How many positives did we find?"
- **F1 Score**: Harmonic mean of Precision and Recall

## 📚 API Reference

### Training Pipeline

```python
from src.training.trainer import Trainer
from src.utils.config_loader import load_config

config = load_config('config/config.yaml')
trainer = Trainer(config)
trainer.setup()
history = trainer.train()
trainer.save_model('model.h5')
```

### Detection

```python
from src.detection.detector import FruitDetector

detector = FruitDetector('model.h5', 'classes.txt')
detector.run_video(0)  # Webcam
```

### Evaluation

```python
from src.evaluation.metrics import evaluate_model

results = evaluate_model(model, test_data, class_names)
print(f"Accuracy: {results['basic']['accuracy']:.4f}")
```

## ❓ Troubleshooting

### CUDA Out of Memory

Reduce batch size:
```bash
python train.py --batch-size 16
```

### Model Not Found

Ensure you've trained a model first:
```bash
python train.py --model VGG16
```

### Slow Training

- Enable GPU: Ensure CUDA is installed and detected
- Reduce image size: Set `img_height/width: 128` in config
- Use smaller model: `--model MobileNetV2`

### Poor Accuracy

- Increase epochs: `--epochs 50`
- Enable fine-tuning: `--fine-tune`
- Try different architecture: `--model EfficientNetB0`
- Check data quality and class balance

## 📄 License

This project is for educational purposes.

## 🙏 Acknowledgments

- TensorFlow and Keras teams
- ImageNet dataset and pre-trained models
- Academic papers referenced in code documentation
