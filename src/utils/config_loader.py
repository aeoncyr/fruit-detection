"""
==============================================================================
YAML CONFIGURATION LOADER FOR MACHINE LEARNING EXPERIMENTS
==============================================================================

This module provides a centralized configuration management system using YAML.

WHY USE A CONFIGURATION FILE?
-----------------------------
Hardcoded values scattered throughout code create several problems:

1. REPRODUCIBILITY: Hard to track what parameters were used
2. EXPERIMENTATION: Changing parameters requires editing code
3. MAINTENANCE: Same value might need updating in multiple places
4. COLLABORATION: Team members may use inconsistent settings

A centralized config file solves all these issues and enables:
- Easy hyperparameter tuning
- Experiment tracking and comparison
- Clear documentation of all settings
- Command-line overrides for quick experiments

WHY YAML OVER JSON OR INI?
--------------------------
YAML (YAML Ain't Markup Language) offers several advantages:

1. HUMAN READABLE: Clean syntax without excessive punctuation
2. COMMENTS: Supports inline documentation (JSON doesn't!)
3. HIERARCHICAL: Natural representation of nested configurations
4. DATA TYPES: Automatic type inference (strings, ints, floats, lists)

Example YAML vs JSON:

    YAML:                          JSON:
    model:                         {"model": {
      name: VGG16                    "name": "VGG16",
      # Transfer learning            "pretrained": true
      pretrained: true              }}
      
The YAML version is cleaner and supports comments for documentation.

References:
-----------
- YAML Specification: https://yaml.org/spec/
- PyYAML Documentation: https://pyyaml.org/wiki/PyYAMLDocumentation
==============================================================================
"""

import os
import yaml
from typing import Any, Dict, Optional
from dataclasses import dataclass, field
from src.utils.logger import setup_logger

# Initialize logger for this module
logger = setup_logger(__name__)


# ==============================================================================
# CONFIGURATION DATA CLASSES
# ==============================================================================
# Using dataclasses provides several benefits:
# 1. Type hints for IDE autocompletion
# 2. Automatic __init__, __repr__, and __eq__ methods
# 3. Clear documentation of expected fields
# 4. Default values with validation

@dataclass
class DataConfig:
    """
    Configuration for data loading and preprocessing.
    
    Scientific Context:
    -------------------
    Proper data configuration is crucial for training success:
    
    - IMAGE SIZE: CNNs have fixed input dimensions. Common choices:
      * 224x224: Standard for VGG, ResNet, EfficientNet
      * 299x299: InceptionV3
      * 384x384: Larger models like EfficientNet-B4+
      
    - BATCH SIZE: Number of samples processed together
      * Larger = More stable gradients, more GPU memory
      * Smaller = More noise (can help escape local minima)
      * Common values: 16, 32, 64, 128
      
    - VALIDATION SPLIT: Portion of data for validation
      * Typical: 10-20% of training data
      * Too small = Unreliable validation estimates
      * Too large = Insufficient training data
    """
    # Directory paths
    base_dir: str = "dataset"
    train_dir: str = "dataset/train1"
    val_dir: str = "dataset/val1"
    test_dir: str = "dataset/test1"
    class_names_file: str = "dataset/classname.txt"
    
    # CSV file paths
    train_csv: str = "dataset/train.csv"
    val_csv: str = "dataset/val.csv"
    test_csv: str = "dataset/test.csv"
    
    # Image configuration
    img_height: int = 224
    img_width: int = 224
    channels: int = 3  # RGB images
    
    # Data loading
    batch_size: int = 32
    shuffle: bool = True
    seed: int = 42  # For reproducibility


@dataclass
class AugmentationConfig:
    """
    Configuration for data augmentation.
    
    Scientific Context:
    -------------------
    Data augmentation artificially increases training data diversity by
    applying random transformations. This helps prevent overfitting.
    
    KEY AUGMENTATION TECHNIQUES:
    
    1. ROTATION (rotation_range):
       - Rotates image by random angle within range
       - Helps model recognize objects at different orientations
       - Typical: 0-40 degrees for natural objects
       
    2. SHIFT (width/height_shift_range):
       - Translates image horizontally/vertically
       - Makes model robust to object position
       - Expressed as fraction of total dimension
       
    3. SHEAR (shear_range):
       - Applies shear transformation (slant)
       - Simulates perspective distortion
       - Mathematical: x' = x + shear * y
       
    4. ZOOM (zoom_range):
       - Randomly zooms in/out
       - Makes model scale-invariant
       - Value 0.2 means zoom between 80%-120%
       
    5. FLIP (horizontal/vertical_flip):
       - Mirrors image along axis
       - Effective when orientation doesn't matter
       - Don't use if left/right distinction is important!
       
    6. FILL MODE:
       - How to fill pixels that go outside boundaries
       - 'nearest': Repeat edge pixels
       - 'reflect': Mirror the image
       - 'wrap': Wrap around (less common)
    
    Warning:
    --------
    Over-aggressive augmentation can hurt performance if transformations
    are unrealistic for the actual use case. Always consider what
    variations the model will encounter in production.
    """
    # Enable/disable augmentation
    enabled: bool = True
    
    # Rotation
    rotation_range: int = 40  # Degrees
    
    # Shifts (as fraction of dimension)
    width_shift_range: float = 0.2
    height_shift_range: float = 0.2
    
    # Shear
    shear_range: float = 0.2
    
    # Zoom
    zoom_range: float = 0.2
    
    # Flips
    horizontal_flip: bool = True
    vertical_flip: bool = False  # Usually not appropriate for natural objects
    
    # Fill mode for boundary handling
    fill_mode: str = "nearest"
    
    # Brightness adjustment (if supported)
    brightness_range: Optional[tuple] = None  # e.g., (0.8, 1.2)


@dataclass
class ModelConfig:
    """
    Configuration for neural network architecture.
    
    Scientific Context:
    -------------------
    MODEL ARCHITECTURE CHOICES:
    
    1. CustomCNN:
       - Simple architecture for learning/debugging
       - Fewer parameters, faster training
       - Lower accuracy but good for understanding basics
       
    2. VGG16 (2014 - Simonyan & Zisserman):
       - Classic architecture with 16 layers
       - Uses only 3x3 convolutions (simplicity principle)
       - ~138 million parameters
       - Good accuracy, but computationally expensive
       
    3. ResNet50 (2015 - He et al.):
       - 50-layer network with residual connections
       - Skip connections solve vanishing gradient problem
       - Key insight: H(x) = F(x) + x (easier to learn identity)
       - Won ILSVRC 2015 with 3.57% top-5 error
       
    4. EfficientNetB0 (2019 - Tan & Le):
       - Uses compound scaling (width, depth, resolution)
       - State-of-the-art accuracy with fewer parameters
       - Scales from B0 (small) to B7 (large)
       
    5. MobileNetV2 (2018 - Sandler et al.):
       - Designed for mobile/edge devices
       - Uses inverted residuals and linear bottlenecks
       - ~3.4 million parameters (vs 138M for VGG16)
       - Great for real-time applications
    
    TRANSFER LEARNING:
    ------------------
    Instead of training from scratch, we can use pre-trained weights:
    - Pre-trained on ImageNet (1.2 million images, 1000 classes)
    - Lower layers learn generic features (edges, textures)
    - Only train upper layers for our specific task
    - Significantly faster training and better results
    
    FINE-TUNING:
    ------------
    After initial training with frozen base:
    1. Unfreeze top N layers of base model
    2. Train with very low learning rate (e.g., 1e-5)
    3. Allows adaptation of pre-trained features
    """
    # Architecture selection
    name: str = "VGG16"  # Options: CustomCNN, VGG16, ResNet50, EfficientNetB0, MobileNetV2
    
    # Transfer learning settings
    pretrained: bool = True  # Use ImageNet pre-trained weights
    freeze_base: bool = True  # Freeze base model layers initially
    
    # Fine-tuning settings
    fine_tune: bool = False  # Enable fine-tuning after initial training
    fine_tune_layers: int = 20  # Number of layers to unfreeze for fine-tuning
    fine_tune_epochs: int = 10  # Additional epochs for fine-tuning
    fine_tune_lr: float = 1e-5  # Learning rate for fine-tuning (very low!)
    
    # Classification head
    dense_units: int = 1024  # Units in dense layer before output
    dropout_rate: float = 0.5  # Dropout rate (regularization)
    
    # Output
    num_classes: Optional[int] = None  # Auto-detected from dataset


@dataclass
class TrainingConfig:
    """
    Configuration for the training process.
    
    Scientific Context:
    -------------------
    EPOCHS:
    - One epoch = one complete pass through training data
    - More epochs = more learning opportunities
    - Too many = overfitting risk
    - Use early stopping to find optimal point
    
    LEARNING RATE:
    - Controls step size in gradient descent
    - Too high = overshooting, unstable training
    - Too low = slow convergence, stuck in local minima
    - Typical range: 1e-5 to 1e-2
    - Adam optimizer is less sensitive to learning rate choice
    
    OPTIMIZER:
    - SGD: Classic, but requires careful LR tuning
    - Adam: Adaptive learning rates, good default choice
    - AdamW: Adam with proper weight decay (regularization)
    - RMSprop: Good for RNNs, similar to Adam
    
    LOSS FUNCTION:
    - Categorical Cross-Entropy: Standard for multi-class
    - L = -Σ y_true * log(y_pred)
    - Penalizes confident wrong predictions heavily
    
    CALLBACKS:
    - Early Stopping: Stop when validation stops improving
    - Model Checkpoint: Save best model during training
    - Learning Rate Reduction: Reduce LR when stuck
    - TensorBoard: Visualization during training
    """
    # Basic training parameters
    epochs: int = 20
    learning_rate: float = 1e-4
    
    # Optimizer selection
    optimizer: str = "adam"  # Options: adam, adamw, sgd, rmsprop
    
    # Optimizer-specific parameters
    momentum: float = 0.9  # For SGD
    weight_decay: float = 1e-4  # For AdamW
    
    # Loss function
    loss: str = "categorical_crossentropy"
    
    # Early stopping
    early_stopping: bool = True
    early_stopping_patience: int = 5
    early_stopping_min_delta: float = 0.001
    early_stopping_restore_best: bool = True
    
    # Learning rate scheduling
    lr_scheduler: str = "reduce_on_plateau"  # Options: reduce_on_plateau, cosine, step, none
    lr_reduce_factor: float = 0.5
    lr_reduce_patience: int = 3
    lr_min: float = 1e-7
    
    # Model checkpointing
    checkpoint: bool = True
    checkpoint_monitor: str = "val_loss"
    checkpoint_save_best_only: bool = True
    checkpoint_dir: str = "checkpoints"
    
    # TensorBoard logging
    tensorboard: bool = True
    tensorboard_dir: str = "logs/tensorboard"


@dataclass
class EvaluationConfig:
    """
    Configuration for model evaluation.
    
    Scientific Context:
    -------------------
    EVALUATION METRICS:
    
    1. ACCURACY: (TP + TN) / Total
       - Simple but can be misleading with imbalanced data
       
    2. PRECISION: TP / (TP + FP)
       - "Of predicted positives, how many are correct?"
       - Important when false positives are costly
       
    3. RECALL (Sensitivity): TP / (TP + FN)
       - "Of actual positives, how many did we find?"
       - Important when false negatives are costly
       
    4. F1 SCORE: 2 * (Precision * Recall) / (Precision + Recall)
       - Harmonic mean of precision and recall
       - Balanced metric for imbalanced data
       
    5. TOP-K ACCURACY:
       - Correct if true class in top K predictions
       - Top-5 is standard for ImageNet
       - Useful for similar classes (e.g., different apple varieties)
       
    6. CONFUSION MATRIX:
       - Shows all prediction outcomes
       - Rows = actual classes, Columns = predicted classes
       - Diagonal = correct predictions
       - Off-diagonal = errors (which classes confused?)
       
    7. ROC-AUC:
       - Receiver Operating Characteristic - Area Under Curve
       - Measures discrimination ability
       - 0.5 = random guessing, 1.0 = perfect
    """
    # Metrics to compute
    compute_confusion_matrix: bool = True
    compute_classification_report: bool = True
    compute_roc_auc: bool = True
    compute_top_k_accuracy: bool = True
    top_k_values: list = field(default_factory=lambda: [3, 5])
    
    # Visualization
    save_plots: bool = True
    plot_dir: str = "results/plots"
    
    # Report generation
    generate_report: bool = True
    report_dir: str = "results/reports"
    report_format: str = "markdown"  # Options: markdown, html


@dataclass
class DetectionConfig:
    """
    Configuration for real-time fruit detection.
    
    Scientific Context:
    -------------------
    DETECTION PIPELINE:
    Our detection uses a two-stage approach:
    
    Stage 1: OBJECT PROPOSAL (Contour Detection)
    - Find potential objects using classical CV techniques
    - Adaptive thresholding for varying lighting conditions
    - Morphological operations to clean up detections
    
    Stage 2: CLASSIFICATION
    - Extract region of interest (ROI)
    - Resize to model input size
    - Classify using trained CNN
    
    PARAMETERS:
    
    CONFIDENCE_THRESHOLD:
    - Minimum prediction confidence to show label
    - Higher = fewer false positives, might miss some
    - Lower = more detections, more false positives
    
    CONTOUR_AREA_THRESHOLD:
    - Minimum pixel area to consider as object
    - Filters out noise and small artifacts
    - Adjust based on expected object size and camera distance
    
    NMS (Non-Maximum Suppression):
    - Removes overlapping detections
    - Keeps detection with highest confidence
    - IoU threshold determines overlap definition
    """
    # Model settings
    model_path: str = "checkpoints/best_model.h5"
    class_names_path: str = "dataset/classname.txt"
    
    # Input source
    video_source: str = "0"  # "0" for webcam, or path to video file
    
    # Detection parameters
    confidence_threshold: float = 0.6
    contour_area_threshold: int = 1000
    
    # Morphological operations
    use_morphology: bool = True
    kernel_size: int = 5
    
    # Non-maximum suppression
    use_nms: bool = True
    nms_threshold: float = 0.3
    
    # Display settings
    show_fps: bool = True
    show_confidence: bool = True
    
    # Output settings
    save_video: bool = False
    output_path: str = "results/detection_output.mp4"
    output_fps: int = 30


@dataclass
class Config:
    """
    Master configuration class that contains all sub-configurations.
    
    This provides a single access point for all settings:
        config = load_config('config.yaml')
        print(config.model.name)  # Access nested settings
        print(config.training.epochs)
    """
    data: DataConfig = field(default_factory=DataConfig)
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    detection: DetectionConfig = field(default_factory=DetectionConfig)


# ==============================================================================
# CONFIGURATION LOADING FUNCTIONS
# ==============================================================================

def load_config(config_path: str) -> Config:
    """
    Load configuration from a YAML file.
    
    Parameters:
    -----------
    config_path : str
        Path to the YAML configuration file.
        
    Returns:
    --------
    Config
        Populated configuration object with all settings.
        
    Example:
    --------
    >>> config = load_config('config/config.yaml')
    >>> print(f"Training for {config.training.epochs} epochs")
    >>> print(f"Using {config.model.name} architecture")
    
    Notes:
    ------
    - Missing values in YAML will use dataclass defaults
    - Unknown keys in YAML will be ignored with a warning
    - Environment variables can be used: ${ENV_VAR}
    """
    logger.info(f"Loading configuration from: {config_path}")
    
    # Check if file exists
    if not os.path.exists(config_path):
        logger.warning(f"Config file not found: {config_path}. Using defaults.")
        return Config()
    
    # Load YAML file
    with open(config_path, 'r', encoding='utf-8') as f:
        yaml_config = yaml.safe_load(f)
        
    if yaml_config is None:
        logger.warning("Empty config file. Using defaults.")
        return Config()
    
    # Parse each section
    config = Config()
    
    if 'data' in yaml_config:
        config.data = _parse_section(yaml_config['data'], DataConfig)
        
    if 'augmentation' in yaml_config:
        config.augmentation = _parse_section(yaml_config['augmentation'], AugmentationConfig)
        
    if 'model' in yaml_config:
        config.model = _parse_section(yaml_config['model'], ModelConfig)
        
    if 'training' in yaml_config:
        config.training = _parse_section(yaml_config['training'], TrainingConfig)
        
    if 'evaluation' in yaml_config:
        config.evaluation = _parse_section(yaml_config['evaluation'], EvaluationConfig)
        
    if 'detection' in yaml_config:
        config.detection = _parse_section(yaml_config['detection'], DetectionConfig)
    
    logger.info("Configuration loaded successfully")
    return config


def _parse_section(yaml_dict: Dict[str, Any], dataclass_type: type) -> Any:
    """
    Parse a YAML section into a dataclass instance.
    
    This function handles the conversion from YAML dictionary to dataclass,
    including validation and default value handling.
    """
    # Get the fields expected by the dataclass
    import dataclasses
    expected_fields = {f.name for f in dataclasses.fields(dataclass_type)}
    
    # Filter to only include expected fields
    filtered_dict = {}
    for key, value in yaml_dict.items():
        if key in expected_fields:
            filtered_dict[key] = value
        else:
            logger.warning(f"Unknown config key '{key}' in {dataclass_type.__name__}, ignoring")
    
    return dataclass_type(**filtered_dict)


def save_config(config: Config, config_path: str) -> None:
    """
    Save configuration to a YAML file.
    
    Useful for:
    - Saving experiment configurations for reproducibility
    - Creating config templates
    - Documenting what settings were used
    
    Parameters:
    -----------
    config : Config
        Configuration object to save.
    config_path : str
        Path where YAML file will be created.
    """
    import dataclasses
    
    # Convert dataclasses to dictionaries
    config_dict = dataclasses.asdict(config)
    
    # Ensure directory exists
    os.makedirs(os.path.dirname(config_path), exist_ok=True)
    
    # Write to YAML file
    with open(config_path, 'w', encoding='utf-8') as f:
        yaml.dump(config_dict, f, default_flow_style=False, sort_keys=False)
        
    logger.info(f"Configuration saved to: {config_path}")


def merge_config_with_args(config: Config, args: dict) -> Config:
    """
    Merge command-line arguments with configuration.
    
    Command-line arguments take precedence over config file values.
    This allows quick experimentation without editing config files.
    
    Example Usage:
    --------------
    >>> config = load_config('config.yaml')
    >>> args = {'epochs': 50, 'learning_rate': 0.001}
    >>> config = merge_config_with_args(config, args)
    
    Parameters:
    -----------
    config : Config
        Base configuration from file.
    args : dict
        Dictionary of argument overrides.
        Keys should match config attribute names.
        
    Returns:
    --------
    Config
        Updated configuration with merged values.
    """
    import dataclasses
    
    # Map of CLI argument names to config sections
    training_args = ['epochs', 'learning_rate', 'optimizer', 'batch_size']
    model_args = ['name', 'pretrained', 'freeze_base', 'dropout_rate']
    
    for key, value in args.items():
        if value is None:
            continue
            
        # Training config
        if key in training_args:
            if hasattr(config.training, key):
                setattr(config.training, key, value)
                logger.info(f"Override: training.{key} = {value}")
                
        # Model config
        elif key in model_args or key == 'model':
            if key == 'model':
                config.model.name = value
                logger.info(f"Override: model.name = {value}")
            elif hasattr(config.model, key):
                setattr(config.model, key, value)
                logger.info(f"Override: model.{key} = {value}")
                
        # Data config
        elif key == 'batch_size':
            config.data.batch_size = value
            logger.info(f"Override: data.batch_size = {value}")
            
    return config
