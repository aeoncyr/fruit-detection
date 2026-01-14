"""
==============================================================================
DATA LOADING PIPELINE FOR IMAGE CLASSIFICATION
==============================================================================

This module provides comprehensive data loading utilities for training
deep learning models on image classification tasks.

DEEP LEARNING DATA PIPELINE OVERVIEW:
-------------------------------------
1. DATA LOADING: Read images from disk efficiently
2. PREPROCESSING: Normalize pixel values, resize images
3. BATCHING: Group samples for efficient GPU processing
4. AUGMENTATION: Apply random transformations (training only)
5. PREFETCHING: Load next batch while GPU is computing

WHY PROPER DATA LOADING MATTERS:
--------------------------------
A slow data pipeline creates a "data bottleneck" where the GPU sits idle
waiting for data. Proper pipeline design keeps the GPU fully utilized.

Key techniques:
- Lazy loading: Don't load all images into memory
- Parallel processing: Use multiple CPU cores
- Prefetching: Overlap data loading with computation
- Caching: Store preprocessed data for reuse

IMAGE PREPROCESSING:
--------------------
Raw images need preprocessing before entering a neural network:

1. RESIZING: CNNs require fixed input dimensions
   - Most pre-trained models expect 224x224
   - Use bilinear interpolation for smooth resizing

2. NORMALIZATION: Scale pixel values
   - Original: [0, 255] integer values
   - Normalized: [0, 1] float values (divide by 255)
   - Some models use [-1, 1] or ImageNet statistics

3. COLOR SPACE: Ensure consistent color representation
   - Most models expect RGB order
   - OpenCV reads BGR (need to convert!)

References:
-----------
- Keras ImageDataGenerator: https://keras.io/api/data_loading/image/
- PyTorch DataLoader: https://pytorch.org/docs/stable/data.html
==============================================================================
"""

import os
import pandas as pd
import numpy as np
from typing import Tuple, List, Optional, Dict, Any
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from src.utils.config_loader import Config, DataConfig, AugmentationConfig
from src.utils.logger import setup_logger

# Initialize logger for this module
logger = setup_logger(__name__)


# ==============================================================================
# CLASS NAME LOADING
# ==============================================================================

def load_class_names(file_path: str) -> List[str]:
    """
    Load class names from a text file.
    
    Each line in the file should contain one class name.
    Lines are stripped of whitespace and empty lines are ignored.
    
    Parameters:
    -----------
    file_path : str
        Path to the text file containing class names.
        
    Returns:
    --------
    List[str]
        List of class names in order (index = class ID).
        
    Example File Format:
    -------------------
    apple
    banana
    cherry
    ...
    
    Example Usage:
    --------------
    >>> class_names = load_class_names('dataset/classname.txt')
    >>> print(f"Found {len(class_names)} classes")
    >>> print(f"Class 0: {class_names[0]}")
    
    Scientific Note:
    ----------------
    The order of class names determines the class index used in training.
    Consistency is crucial - using a different order during inference
    will produce incorrect predictions. Always save and load class names
    from the same file to ensure consistency.
    """
    logger.info(f"Loading class names from: {file_path}")
    
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Class names file not found: {file_path}")
    
    with open(file_path, 'r', encoding='utf-8') as f:
        # Read lines, strip whitespace, filter empty lines
        class_names = [line.strip() for line in f.readlines() if line.strip()]
    
    logger.info(f"Loaded {len(class_names)} class names")
    logger.debug(f"First 5 classes: {class_names[:5]}")
    
    return class_names


# ==============================================================================
# DATASET STATISTICS
# ==============================================================================

def analyze_dataset(
    data_dir: str,
    class_names: Optional[List[str]] = None
) -> Dict[str, Any]:
    """
    Analyze a dataset directory and compute statistics.
    
    This function examines a directory-organized image dataset and computes:
    - Total number of images
    - Number of images per class
    - Class balance metrics
    - Image file format distribution
    
    Parameters:
    -----------
    data_dir : str
        Path to the dataset directory.
        Expected structure: data_dir/class_name/*.jpg
        
    class_names : List[str], optional
        List of expected class names. If provided, will check for missing classes.
        
    Returns:
    --------
    Dict[str, Any]
        Dictionary containing:
        - total_images: Total image count
        - num_classes: Number of classes found
        - class_distribution: Dict mapping class name to count
        - balance_ratio: Min/max ratio (1.0 = perfectly balanced)
        - file_formats: Dict mapping extension to count
        
    Example Usage:
    --------------
    >>> stats = analyze_dataset('dataset/train1')
    >>> print(f"Total images: {stats['total_images']}")
    >>> print(f"Balance ratio: {stats['balance_ratio']:.2f}")
    
    Scientific Note:
    ----------------
    CLASS IMBALANCE is a critical issue in classification:
    
    - Balanced: Each class has similar number of samples
    - Imbalanced: Some classes have many more samples
    
    Imbalance causes problems:
    1. Model biases toward majority classes
    2. Minority class accuracy suffers
    3. Accuracy metric becomes misleading
    
    Solutions to imbalance:
    1. Oversampling: Duplicate minority class samples
    2. Undersampling: Remove majority class samples
    3. Class weights: Weight loss by inverse class frequency
    4. SMOTE: Synthesize new minority class samples
    """
    logger.info(f"Analyzing dataset: {data_dir}")
    
    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")
    
    stats = {
        'total_images': 0,
        'num_classes': 0,
        'class_distribution': {},
        'balance_ratio': 0.0,
        'file_formats': {},
        'missing_classes': [],
        'empty_classes': []
    }
    
    # Get all subdirectories (each subdirectory is a class)
    class_dirs = [d for d in os.listdir(data_dir) 
                  if os.path.isdir(os.path.join(data_dir, d))]
    
    stats['num_classes'] = len(class_dirs)
    
    # Image file extensions to look for
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.gif', '.webp'}
    
    # Analyze each class
    for class_name in class_dirs:
        class_path = os.path.join(data_dir, class_name)
        
        # Count images and track formats
        image_count = 0
        for filename in os.listdir(class_path):
            ext = os.path.splitext(filename)[1].lower()
            if ext in image_extensions:
                image_count += 1
                stats['file_formats'][ext] = stats['file_formats'].get(ext, 0) + 1
        
        stats['class_distribution'][class_name] = image_count
        stats['total_images'] += image_count
        
        if image_count == 0:
            stats['empty_classes'].append(class_name)
            logger.warning(f"Empty class directory: {class_name}")
    
    # Check for missing classes (if class_names provided)
    if class_names:
        for expected_class in class_names:
            if expected_class not in class_dirs:
                stats['missing_classes'].append(expected_class)
                logger.warning(f"Missing class directory: {expected_class}")
    
    # Calculate class balance metrics
    if stats['class_distribution']:
        counts = list(stats['class_distribution'].values())
        min_count = min(counts)
        max_count = max(counts)
        
        # Balance ratio: 1.0 = perfectly balanced, lower = more imbalanced
        stats['balance_ratio'] = min_count / max_count if max_count > 0 else 0
        stats['min_class_count'] = min_count
        stats['max_class_count'] = max_count
        stats['mean_class_count'] = np.mean(counts)
        stats['std_class_count'] = np.std(counts)
    
    # Log summary
    logger.info(f"Dataset Analysis Summary:")
    logger.info(f"  - Total images: {stats['total_images']}")
    logger.info(f"  - Number of classes: {stats['num_classes']}")
    logger.info(f"  - Balance ratio: {stats['balance_ratio']:.3f}")
    logger.info(f"  - Min/Max per class: {stats.get('min_class_count', 0)}/{stats.get('max_class_count', 0)}")
    
    if stats['balance_ratio'] < 0.5:
        logger.warning("Dataset is significantly imbalanced! Consider using class weights.")
    
    return stats


def compute_class_weights(class_distribution: Dict[str, int]) -> Dict[int, float]:
    """
    Compute balanced class weights to handle class imbalance.
    
    The weights are computed such that minority classes receive higher
    weights, compensating for their underrepresentation.
    
    Formula:
    --------
    weight(class) = n_samples / (n_classes * n_samples_for_class)
    
    Parameters:
    -----------
    class_distribution : Dict[str, int]
        Dictionary mapping class name to sample count.
        
    Returns:
    --------
    Dict[int, float]
        Dictionary mapping class index to weight.
        
    Scientific Note:
    ----------------
    Class weights modify the loss function:
    
    Unweighted loss: L = -Σ log(p_correct)
    Weighted loss:   L = -Σ w_class * log(p_correct)
    
    Higher weight = error for this class contributes more to loss
    
    This makes the model pay more attention to minority classes,
    at the cost of potentially worse performance on majority classes.
    
    Alternative approaches:
    - Focal Loss: γ parameter focuses on hard examples
    - Cost-sensitive learning: Different misclassification costs
    """
    counts = list(class_distribution.values())
    n_samples = sum(counts)
    n_classes = len(counts)
    
    # Balanced class weights: sklearn formula
    weights = {}
    for idx, count in enumerate(counts):
        weights[idx] = n_samples / (n_classes * count) if count > 0 else 1.0
    
    logger.info("Computed class weights for balanced training")
    logger.debug(f"Weight range: [{min(weights.values()):.3f}, {max(weights.values()):.3f}]")
    
    return weights


# ==============================================================================
# DATA GENERATORS
# ==============================================================================

def create_data_generators(
    config: Config
) -> Tuple[ImageDataGenerator, ImageDataGenerator, ImageDataGenerator]:
    """
    Create Keras ImageDataGenerator instances for train, validation, and test.
    
    ImageDataGenerator performs real-time data augmentation:
    - Images are augmented on-the-fly as they are loaded
    - Each epoch sees different augmentations of the same images
    - This effectively creates infinite training data
    
    Parameters:
    -----------
    config : Config
        Configuration object containing data and augmentation settings.
        
    Returns:
    --------
    Tuple of three ImageDataGenerator instances:
        - train_datagen: With augmentation for training
        - val_datagen: Without augmentation for validation
        - test_datagen: Without augmentation for testing
        
    Example Usage:
    --------------
    >>> config = load_config('config/config.yaml')
    >>> train_gen, val_gen, test_gen = create_data_generators(config)
    >>> train_flow = train_gen.flow_from_directory('train/', ...)
    
    Scientific Note:
    ----------------
    IMPORTANT: Only apply augmentation to training data!
    
    Validation and test data should be evaluated without augmentation
    to get consistent, reproducible metrics. If you augment validation
    data, the validation loss will be noisy and less useful for
    monitoring training progress or early stopping.
    """
    logger.info("Creating data generators")
    
    data_cfg = config.data
    aug_cfg = config.augmentation
    
    # ==========================================================================
    # TRAINING DATA GENERATOR (with augmentation)
    # ==========================================================================
    if aug_cfg.enabled:
        logger.info("Augmentation enabled for training data")
        
        train_datagen = ImageDataGenerator(
            # ----------------------------------------------------------------
            # NORMALIZATION
            # ----------------------------------------------------------------
            # rescale: Multiply each pixel by this value
            # 1./255 converts [0, 255] to [0, 1]
            # Neural networks train better with small input values
            rescale=1./255,
            
            # ----------------------------------------------------------------
            # GEOMETRIC TRANSFORMATIONS
            # ----------------------------------------------------------------
            # rotation_range: Random rotation in degrees
            rotation_range=aug_cfg.rotation_range,
            
            # width/height_shift_range: Random translation as fraction of dimension
            width_shift_range=aug_cfg.width_shift_range,
            height_shift_range=aug_cfg.height_shift_range,
            
            # shear_range: Shear intensity (angle in counter-clockwise direction)
            shear_range=aug_cfg.shear_range,
            
            # zoom_range: Random zoom (can be list [low, high] or scalar)
            zoom_range=aug_cfg.zoom_range,
            
            # ----------------------------------------------------------------
            # FLIP TRANSFORMATIONS
            # ----------------------------------------------------------------
            # horizontal_flip: Randomly flip inputs horizontally
            horizontal_flip=aug_cfg.horizontal_flip,
            
            # vertical_flip: Randomly flip inputs vertically
            vertical_flip=aug_cfg.vertical_flip,
            
            # ----------------------------------------------------------------
            # FILL MODE
            # ----------------------------------------------------------------
            # Points outside boundaries are filled according to:
            # 'nearest': aaa|abcd|ddd
            # 'constant': 000|abcd|000 (fill with cval)
            # 'reflect': dcb|abcd|cba
            # 'wrap': bcd|abcd|abc
            fill_mode=aug_cfg.fill_mode
        )
    else:
        logger.info("Augmentation disabled, using only rescaling for training")
        train_datagen = ImageDataGenerator(rescale=1./255)
    
    # ==========================================================================
    # VALIDATION/TEST DATA GENERATOR (no augmentation)
    # ==========================================================================
    # Only apply normalization - no random transformations
    # This ensures consistent, reproducible evaluation metrics
    val_test_datagen = ImageDataGenerator(rescale=1./255)
    
    logger.info("Data generators created successfully")
    
    return train_datagen, val_test_datagen, val_test_datagen


def create_data_flows(
    train_datagen: ImageDataGenerator,
    val_datagen: ImageDataGenerator,
    test_datagen: ImageDataGenerator,
    config: Config
) -> Tuple:
    """
    Create flowing data generators from directories.
    
    flow_from_directory automatically:
    - Loads images from subdirectories
    - Assigns labels based on subdirectory names
    - Resizes images to target size
    - Applies transformations from ImageDataGenerator
    
    Parameters:
    -----------
    train_datagen : ImageDataGenerator
        Generator for training data (with augmentation).
    val_datagen : ImageDataGenerator
        Generator for validation data.
    test_datagen : ImageDataGenerator
        Generator for test data.
    config : Config
        Configuration object.
        
    Returns:
    --------
    Tuple of (train_flow, val_flow, test_flow)
        DirectoryIterator instances that yield batches of (images, labels).
        
    Scientific Note:
    ----------------
    CLASS MODE OPTIONS:
    
    'categorical': One-hot encoded labels
        Example: [0, 1, 0] for class 1 of 3
        Use with: categorical_crossentropy loss
        
    'sparse': Integer labels
        Example: 1 for class 1 of 3
        Use with: sparse_categorical_crossentropy loss
        
    'binary': Single 0/1 label
        Use for binary classification
        
    SHUFFLING:
    - Training: shuffle=True (required for SGD convergence)
    - Validation/Test: shuffle=False (consistent evaluation order)
    """
    data_cfg = config.data
    img_size = (data_cfg.img_height, data_cfg.img_width)
    
    logger.info(f"Creating data flows with image size {img_size}")
    
    # ==========================================================================
    # TRAINING FLOW
    # ==========================================================================
    train_flow = train_datagen.flow_from_directory(
        directory=data_cfg.train_dir,
        target_size=img_size,
        batch_size=data_cfg.batch_size,
        class_mode='categorical',  # One-hot encoded
        shuffle=True,  # Essential for training!
        seed=data_cfg.seed  # For reproducibility
    )
    
    logger.info(f"Training set: {train_flow.samples} samples, {train_flow.num_classes} classes")
    
    # ==========================================================================
    # VALIDATION FLOW
    # ==========================================================================
    val_flow = val_datagen.flow_from_directory(
        directory=data_cfg.val_dir,
        target_size=img_size,
        batch_size=data_cfg.batch_size,
        class_mode='categorical',
        shuffle=False  # Consistent evaluation order
    )
    
    logger.info(f"Validation set: {val_flow.samples} samples")
    
    # ==========================================================================
    # TEST FLOW
    # ==========================================================================
    if os.path.exists(data_cfg.test_dir):
        test_flow = test_datagen.flow_from_directory(
            directory=data_cfg.test_dir,
            target_size=img_size,
            batch_size=1,  # Process one at a time for accurate predictions
            class_mode=None,  # No labels for test set
            shuffle=False  # Maintain order for submission
        )
        logger.info(f"Test set: {test_flow.samples} samples")
    else:
        test_flow = None
        logger.warning(f"Test directory not found: {data_cfg.test_dir}")
    
    # Store class mapping for later use
    logger.info(f"Class indices: {train_flow.class_indices}")
    
    return train_flow, val_flow, test_flow


# ==============================================================================
# DATAFRAME-BASED LOADING
# ==============================================================================

def prepare_dataframes(config: Config) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load and prepare dataframes from CSV files.
    
    Some datasets provide labels in CSV files rather than directory structure.
    This function handles loading and preprocessing of such CSV-based datasets.
    
    Parameters:
    -----------
    config : Config
        Configuration object with CSV file paths.
        
    Returns:
    --------
    Tuple of (train_df, val_df, test_df)
        DataFrames with columns: 'filepath', 'class', 'category'
        
    Expected CSV Format:
    --------------------
    image:FILE,category
    train/apple/img001.jpg,0
    train/banana/img002.jpg,1
    ...
    """
    data_cfg = config.data
    
    logger.info("Loading dataframes from CSV files")
    
    # Load CSVs
    train_df = pd.read_csv(data_cfg.train_csv, sep=',', header=0)
    val_df = pd.read_csv(data_cfg.val_csv, sep=',', header=0)
    test_df = pd.read_csv(data_cfg.test_csv, sep=',', header=0)
    
    logger.info(f"Loaded {len(train_df)} training, {len(val_df)} validation, {len(test_df)} test samples")
    
    # Extract class names from path
    if 'image:FILE' in train_df.columns:
        train_df['class'] = train_df['image:FILE'].apply(lambda x: x.split('/')[1])
        val_df['class'] = val_df['image:FILE'].apply(lambda x: x.split('/')[1])
        
        if 'image:FILE' in test_df.columns:
            # Test CSV may have different path structure
            test_df['label_index'] = test_df['image:FILE'].apply(
                lambda x: int(x.split('/')[1]) if x.split('/')[1].isdigit() else -1
            )
    
    # Ensure category column is string (for ImageDataGenerator)
    if 'category' in train_df.columns:
        train_df['category'] = train_df['category'].astype(str)
        val_df['category'] = val_df['category'].astype(str)
    
    return train_df, val_df, test_df


# ==============================================================================
# UTILITY FUNCTIONS
# ==============================================================================

def get_sample_batch(flow, num_samples: int = 5) -> Tuple[np.ndarray, np.ndarray]:
    """
    Get a sample batch from a data flow for visualization.
    
    Useful for:
    - Verifying data loading is correct
    - Checking augmentations are reasonable
    - Debugging image preprocessing issues
    
    Parameters:
    -----------
    flow : DirectoryIterator
        Data flow from ImageDataGenerator
    num_samples : int
        Number of samples to retrieve
        
    Returns:
    --------
    Tuple of (images, labels)
        images: Array of shape (num_samples, height, width, channels)
        labels: Array of shape (num_samples, num_classes) or (num_samples,)
    """
    # Get a batch
    images, labels = next(flow)
    
    # Return only requested number of samples
    return images[:num_samples], labels[:num_samples]


def preprocess_single_image(
    image_path: str,
    target_size: Tuple[int, int] = (224, 224)
) -> np.ndarray:
    """
    Load and preprocess a single image for inference.
    
    This function mirrors the preprocessing applied during training:
    1. Load image
    2. Resize to target size
    3. Normalize to [0, 1]
    4. Add batch dimension
    
    Parameters:
    -----------
    image_path : str
        Path to the image file.
    target_size : Tuple[int, int]
        Target (height, width) for resizing.
        
    Returns:
    --------
    np.ndarray
        Preprocessed image with shape (1, height, width, channels)
        Ready for model.predict()
    """
    from tensorflow.keras.preprocessing.image import load_img, img_to_array
    
    # Load and resize image
    img = load_img(image_path, target_size=target_size)
    
    # Convert to array
    img_array = img_to_array(img)
    
    # Normalize to [0, 1]
    img_array = img_array / 255.0
    
    # Add batch dimension: (H, W, C) -> (1, H, W, C)
    img_batch = np.expand_dims(img_array, axis=0)
    
    return img_batch
