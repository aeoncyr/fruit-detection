"""
==============================================================================
NEURAL NETWORK ARCHITECTURES FOR IMAGE CLASSIFICATION
==============================================================================

This module provides multiple CNN architectures for image classification,
with comprehensive scientific documentation of each architecture's design
principles and mathematical foundations.

TABLE OF CONTENTS:
------------------
1. Convolutional Neural Networks (CNN) - Theory
2. CustomCNN - Simple architecture for learning
3. VGG16 - Classic deep architecture
4. ResNet50 - Residual learning
5. EfficientNetB0 - Compound scaling
6. MobileNetV2 - Mobile-optimized

CONVOLUTIONAL NEURAL NETWORKS - FUNDAMENTALS:
==============================================

WHY CNNs FOR IMAGES?
-------------------
Traditional fully-connected networks have two problems with images:

1. TOO MANY PARAMETERS
   A 224x224x3 image has 150,528 pixels
   Fully-connected to 1000 neurons = 150 million parameters in one layer!
   
2. NO SPATIAL AWARENESS
   Flattening destroys spatial relationships
   The network can't learn that "eyes are above nose"

CNNs solve both problems through:
- LOCAL CONNECTIVITY: Each neuron connects to a small local region
- WEIGHT SHARING: Same filter applied across entire image
- HIERARCHICAL FEATURES: Early layers → edges; Later layers → objects

CONVOLUTION OPERATION:
---------------------
Given input I and kernel K, the convolution at position (i,j) is:

    (I * K)[i,j] = Σ_m Σ_n I[i+m, j+n] · K[m,n]

This is a weighted sum of local input values.
The kernel "slides" across the image, performing this operation everywhere.

KEY CNN COMPONENTS:
------------------

1. CONVOLUTIONAL LAYER
   - Applies learnable filters to detect features
   - Output: Feature maps showing where features are found
   - Formula: output = activation(input * kernel + bias)

2. POOLING LAYER
   - Reduces spatial dimensions (downsampling)
   - Provides translation invariance
   - Types: Max pooling (most common), Average pooling

3. ACTIVATION FUNCTIONS
   - ReLU: f(x) = max(0, x)
     * Solves vanishing gradient problem
     * Computationally efficient
     * Can cause "dying ReLU" (neurons never activate)
   
   - Softmax (output layer): σ(z)_i = e^{z_i} / Σ_j e^{z_j}
     * Converts logits to probabilities
     * Sum of outputs equals 1

4. BATCH NORMALIZATION
   - Normalizes layer inputs to have zero mean and unit variance
   - Allows higher learning rates
   - Acts as regularization
   - Formula: x_norm = (x - μ) / √(σ² + ε)

5. DROPOUT
   - Randomly sets neurons to zero during training
   - Prevents co-adaptation of neurons
   - Probability p = fraction of neurons to drop

References:
-----------
- LeCun et al. (1989): Backpropagation applied to handwritten zip codes
- Krizhevsky et al. (2012): ImageNet Classification with Deep CNNs
- Ioffe & Szegedy (2015): Batch Normalization
==============================================================================
"""

import os
from typing import Tuple, Optional, List
import numpy as np

import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, Flatten, Dense, Dropout, 
    GlobalAveragePooling2D, BatchNormalization, Input,
    DepthwiseConv2D, Add, ReLU
)
from tensorflow.keras.applications import (
    VGG16, ResNet50, EfficientNetB0, MobileNetV2
)
from tensorflow.keras.regularizers import l2

from src.utils.config_loader import Config, ModelConfig
from src.utils.logger import setup_logger

# Initialize logger
logger = setup_logger(__name__)


# ==============================================================================
# CUSTOM CNN ARCHITECTURE
# ==============================================================================

def build_custom_cnn(
    num_classes: int,
    input_shape: Tuple[int, int, int] = (224, 224, 3),
    dropout_rate: float = 0.5
) -> Model:
    """
    Build a custom CNN from scratch for learning purposes.
    
    Architecture Overview:
    ----------------------
    This is a simple 3-block CNN designed to illustrate core concepts:
    
    Block 1: Conv(32) → ReLU → MaxPool
    Block 2: Conv(64) → ReLU → MaxPool
    Block 3: Conv(128) → ReLU → MaxPool
    Classifier: Flatten → Dense(512) → Dropout → Dense(num_classes)
    
    DESIGN RATIONALE:
    -----------------
    1. INCREASING FILTER COUNTS (32 → 64 → 128)
       - Early layers: Detect simple features (edges), need fewer filters
       - Later layers: Detect complex features, need more filters
       - Rule of thumb: Double filters when spatial size halves
       
    2. 3x3 KERNELS
       - Small kernels are computationally efficient
       - Two 3x3 layers have same receptive field as one 5x5
       - But with fewer parameters: 2×(3×3) = 18 vs 5×5 = 25
       
    3. MAX POOLING (2x2)
       - Reduces spatial dimensions by 2x
       - Provides translation invariance
       - After 3 pooling: 224 → 112 → 56 → 28
       
    4. DROPOUT (0.5)
       - Regularization to prevent overfitting
       - 50% dropout is standard for fully-connected layers
    
    Parameters Table:
    -----------------
    Assuming input 224×224×3:
    
    Layer           Output Shape        Parameters
    ----------------------------------------------------------------
    Conv2D(32)      (222, 222, 32)      864 + 32 = 896
    MaxPool         (111, 111, 32)      0
    Conv2D(64)      (109, 109, 64)      18,432 + 64 = 18,496
    MaxPool         (54, 54, 64)        0
    Conv2D(128)     (52, 52, 128)       73,728 + 128 = 73,856
    MaxPool         (26, 26, 128)       0
    Flatten         (86,528)            0
    Dense(512)      (512)               44,271,104
    Dense(num)      (num_classes)       512 × num + num
    ----------------------------------------------------------------
    
    Note: Most parameters are in the Dense layer! This is why we use
    GlobalAveragePooling in modern architectures.
    
    Parameters:
    -----------
    num_classes : int
        Number of output classes.
    input_shape : Tuple[int, int, int]
        Input image shape (height, width, channels).
    dropout_rate : float
        Dropout rate for regularization.
        
    Returns:
    --------
    Model
        Compiled Keras model.
        
    Example Usage:
    --------------
    >>> model = build_custom_cnn(num_classes=100)
    >>> model.summary()
    """
    logger.info(f"Building CustomCNN with {num_classes} classes")
    
    model = Sequential([
        # ================================================================
        # BLOCK 1: First convolutional block
        # ================================================================
        # Input: 224×224×3, Output: 222×222×32 (valid padding reduces size)
        # Receptive field: 3×3 pixels of original image
        Conv2D(
            filters=32,               # Number of filters (feature detectors)
            kernel_size=(3, 3),       # 3×3 sliding window
            activation='relu',         # ReLU activation
            input_shape=input_shape,  # Only needed for first layer
            name='conv1'
        ),
        # MaxPooling: 222×222 → 111×111 (halves spatial dimensions)
        MaxPooling2D(pool_size=(2, 2), name='pool1'),
        
        # ================================================================
        # BLOCK 2: Second convolutional block
        # ================================================================
        # Input: 111×111×32, Output: 109×109×64
        # These filters learn combinations of Block 1 features
        Conv2D(
            filters=64,
            kernel_size=(3, 3),
            activation='relu',
            name='conv2'
        ),
        MaxPooling2D(pool_size=(2, 2), name='pool2'),
        
        # ================================================================
        # BLOCK 3: Third convolutional block
        # ================================================================
        # Input: 54×54×64, Output: 52×52×128
        # Higher-level features (object parts)
        Conv2D(
            filters=128,
            kernel_size=(3, 3),
            activation='relu',
            name='conv3'
        ),
        MaxPooling2D(pool_size=(2, 2), name='pool3'),
        
        # ================================================================
        # CLASSIFIER: Fully connected layers
        # ================================================================
        # Flatten: Convert 3D feature maps to 1D vector
        # This is necessary before Dense layers
        Flatten(name='flatten'),
        
        # Dense layer: Learn non-linear combinations of features
        Dense(512, activation='relu', name='fc1'),
        
        # Dropout: Regularization
        # During training, randomly set 50% of neurons to 0
        # This prevents neurons from co-adapting
        Dropout(rate=dropout_rate, name='dropout'),
        
        # Output layer: One neuron per class
        # Softmax converts to probability distribution
        Dense(num_classes, activation='softmax', name='output')
    ])
    
    logger.info(f"CustomCNN built with {model.count_params():,} parameters")
    
    return model


# ==============================================================================
# VGG16 ARCHITECTURE (TRANSFER LEARNING)
# ==============================================================================

def build_vgg16(
    num_classes: int,
    input_shape: Tuple[int, int, int] = (224, 224, 3),
    freeze_base: bool = True,
    dense_units: int = 1024,
    dropout_rate: float = 0.5
) -> Model:
    """
    Build VGG16 model with transfer learning.
    
    VGG16 ARCHITECTURE EXPLAINED:
    =============================
    Developed by Visual Geometry Group at Oxford (Simonyan & Zisserman, 2014).
    Won 2nd place in ILSVRC-2014 classification.
    
    Key Innovation: Use of very small (3×3) convolution filters throughout.
    
    Architecture (16 weight layers):
    --------------------------------
    Block 1: 2× Conv(64, 3×3) + MaxPool
    Block 2: 2× Conv(128, 3×3) + MaxPool
    Block 3: 3× Conv(256, 3×3) + MaxPool
    Block 4: 3× Conv(512, 3×3) + MaxPool
    Block 5: 3× Conv(512, 3×3) + MaxPool
    Classifier: FC(4096) → FC(4096) → FC(1000)
    
    WHY 3×3 CONVOLUTIONS?
    --------------------
    Two 3×3 conv layers have the same receptive field as one 5×5:
    
    Layer 1 output depends on 3×3 input region
    Layer 2 output depends on 3×3 region of layer 1
    → First layer: 3×3 of input
    → Second layer: 5×5 of original input (overlapping 3×3s)
    
    Benefits of stacking small kernels:
    1. More non-linearities (more ReLUs)
    2. Fewer parameters: 2 × (3² × C²) = 18C² vs 1 × (5² × C²) = 25C²
    3. Easier to train (fewer parameters = less overfitting)
    
    TRANSFER LEARNING STRATEGY:
    ---------------------------
    We use pre-trained ImageNet weights because:
    1. VGG16 was trained on 1.2 million images
    2. Lower layers learn generic features (edges, textures)
    3. These features transfer well to new tasks
    
    Our approach:
    1. Load VGG16 without top (classifier) layers
    2. Freeze convolutional layers (optionally)
    3. Add new classifier for our num_classes
    4. Train only the new classifier initially
    
    Parameters: 138,357,544 total (138 million!)
    -----------
    Most parameters are in FC layers:
    - Conv layers: ~15 million
    - FC layers: ~123 million
    
    We replace FC layers with GlobalAveragePooling + Dense,
    significantly reducing parameters.
    
    Parameters:
    -----------
    num_classes : int
        Number of output classes.
    input_shape : Tuple[int, int, int]
        Input image dimensions.
    freeze_base : bool
        If True, freeze pre-trained layers (recommended for fine-tuning).
    dense_units : int
        Neurons in dense layer.
    dropout_rate : float
        Dropout rate for regularization.
        
    Returns:
    --------
    Model
        VGG16-based model ready for training.
        
    Reference:
    ----------
    Simonyan & Zisserman (2014): "Very Deep Convolutional Networks
    for Large-Scale Image Recognition"
    https://arxiv.org/abs/1409.1556
    """
    logger.info(f"Building VGG16 with {num_classes} classes, freeze_base={freeze_base}")
    
    # Load VGG16 pre-trained on ImageNet, without classification layers
    # include_top=False removes the 3 FC layers (4096-4096-1000)
    base_model = VGG16(
        weights='imagenet',       # Pre-trained weights
        include_top=False,        # Exclude original classifier
        input_shape=input_shape
    )
    
    # Freeze base model layers if specified
    # When frozen, gradients don't flow through these layers
    # They keep their pre-trained values
    base_model.trainable = not freeze_base
    
    if freeze_base:
        logger.info(f"Frozen {len(base_model.layers)} base layers")
    else:
        logger.warning("Base model is trainable - ensure learning rate is low!")
    
    # Build new classification head
    # GlobalAveragePooling: Replaces Flatten, adds spatial invariance
    x = base_model.output
    
    # =========================================================================
    # GLOBAL AVERAGE POOLING vs FLATTEN
    # =========================================================================
    # Flatten: (7, 7, 512) → (25,088)
    #   - Preserves all spatial information
    #   - Many parameters when followed by Dense
    #
    # GlobalAveragePooling: (7, 7, 512) → (512)
    #   - Averages each feature map to single value
    #   - Much fewer parameters in Dense layer
    #   - Adds translation invariance (position doesn't matter)
    #   - Acts as structural regularizer
    x = GlobalAveragePooling2D(name='global_avg_pool')(x)
    
    # Dense layer for classification
    x = Dense(dense_units, activation='relu', name='fc1')(x)
    x = Dropout(rate=dropout_rate, name='dropout')(x)
    
    # Output layer
    output = Dense(num_classes, activation='softmax', name='predictions')(x)
    
    # Create the complete model
    model = Model(inputs=base_model.input, outputs=output, name='VGG16_transfer')
    
    # Log parameter counts
    trainable = sum([tf.keras.backend.count_params(w) for w in model.trainable_weights])
    non_trainable = sum([tf.keras.backend.count_params(w) for w in model.non_trainable_weights])
    logger.info(f"VGG16 built: {trainable:,} trainable, {non_trainable:,} non-trainable params")
    
    return model


# ==============================================================================
# RESNET50 ARCHITECTURE (TRANSFER LEARNING)
# ==============================================================================

def build_resnet50(
    num_classes: int,
    input_shape: Tuple[int, int, int] = (224, 224, 3),
    freeze_base: bool = True,
    dense_units: int = 1024,
    dropout_rate: float = 0.5
) -> Model:
    """
    Build ResNet50 model with transfer learning.
    
    RESNET ARCHITECTURE EXPLAINED:
    ==============================
    ResNet (Residual Network) introduced the revolutionary concept of
    SKIP CONNECTIONS (residual connections).
    
    THE VANISHING GRADIENT PROBLEM:
    -------------------------------
    In very deep networks (50+ layers), gradients become extremely small
    as they propagate backwards. This is because:
    
    gradient = ∂L/∂w = ∂L/∂y_n × ∂y_n/∂y_{n-1} × ... × ∂y_2/∂y_1 × ∂y_1/∂w
    
    If each ∂y_i/∂y_{i-1} < 1, the product → 0 exponentially!
    
    THE RESIDUAL SOLUTION:
    ----------------------
    Instead of learning H(x), learn the RESIDUAL F(x) = H(x) - x
    
    Output of a residual block:
        y = F(x) + x
    
    This is easier because:
    1. If identity mapping is optimal, just learn F(x) = 0
    2. Gradient flows directly through the skip connection:
       ∂y/∂x = ∂F(x)/∂x + 1
       
    The "+1" ensures gradients never vanish completely!
    
    RESNET50 ARCHITECTURE:
    ----------------------
    - 50 layers deep (49 conv + 1 FC)
    - Uses "bottleneck" blocks to reduce computation:
      
      Bottleneck Block:
      ┌─────────────────────────────────────┐
      │ 1×1 Conv (reduce channels)          │
      │ 3×3 Conv (process)                  │
      │ 1×1 Conv (restore channels)         │
      └─────────────────────────────────────┘
             ↓                    ↓
           output    +    skip connection
                          ↓
                        result
    
    Structure:
    - conv1: 7×7, 64, stride 2 + MaxPool
    - conv2_x: 3 bottleneck blocks, 256 channels
    - conv3_x: 4 bottleneck blocks, 512 channels
    - conv4_x: 6 bottleneck blocks, 1024 channels
    - conv5_x: 3 bottleneck blocks, 2048 channels
    - Average pool + 1000-way FC
    
    Total parameters: ~25.6 million (much less than VGG16!)
    
    WHY RESNET IS POWERFUL:
    ----------------------
    1. Can train MUCH deeper networks (100, 1000+ layers)
    2. Better accuracy with no extra computation at inference
    3. Skip connections improve gradient flow
    4. Ensemble interpretation: ResNet is like ensemble of shallower networks
    
    Parameters:
    -----------
    num_classes : int
        Number of output classes.
    input_shape : Tuple[int, int, int]
        Input image dimensions.
    freeze_base : bool
        Whether to freeze pre-trained layers.
    dense_units : int
        Neurons in dense layer.
    dropout_rate : float
        Dropout rate.
        
    Returns:
    --------
    Model
        ResNet50-based model.
        
    Reference:
    ----------
    He et al. (2016): "Deep Residual Learning for Image Recognition"
    https://arxiv.org/abs/1512.03385
    """
    logger.info(f"Building ResNet50 with {num_classes} classes, freeze_base={freeze_base}")
    
    # Load pre-trained ResNet50
    base_model = ResNet50(
        weights='imagenet',
        include_top=False,
        input_shape=input_shape
    )
    
    # Freeze base model
    base_model.trainable = not freeze_base
    
    if freeze_base:
        logger.info(f"Frozen {len(base_model.layers)} base layers")
    
    # Build classification head
    x = base_model.output
    x = GlobalAveragePooling2D(name='global_avg_pool')(x)
    x = Dense(dense_units, activation='relu', name='fc1')(x)
    x = Dropout(rate=dropout_rate, name='dropout')(x)
    output = Dense(num_classes, activation='softmax', name='predictions')(x)
    
    model = Model(inputs=base_model.input, outputs=output, name='ResNet50_transfer')
    
    trainable = sum([tf.keras.backend.count_params(w) for w in model.trainable_weights])
    non_trainable = sum([tf.keras.backend.count_params(w) for w in model.non_trainable_weights])
    logger.info(f"ResNet50 built: {trainable:,} trainable, {non_trainable:,} non-trainable params")
    
    return model


# ==============================================================================
# EFFICIENTNET ARCHITECTURE (TRANSFER LEARNING)
# ==============================================================================

def build_efficientnet(
    num_classes: int,
    input_shape: Tuple[int, int, int] = (224, 224, 3),
    freeze_base: bool = True,
    dense_units: int = 1024,
    dropout_rate: float = 0.5
) -> Model:
    """
    Build EfficientNetB0 model with transfer learning.
    
    EFFICIENTNET EXPLAINED:
    =======================
    EfficientNet (Tan & Le, 2019) achieves state-of-the-art accuracy
    with fewer parameters through COMPOUND SCALING.
    
    THE SCALING PROBLEM:
    -------------------
    How do you make a network better? Traditional approaches:
    1. Make it DEEPER (more layers) - ResNet
    2. Make it WIDER (more channels) - Wide ResNet
    3. Increase RESOLUTION (larger images) - works but expensive
    
    Each dimension helps, but with diminishing returns.
    Scaling one dimension too much wastes resources.
    
    COMPOUND SCALING:
    -----------------
    Key insight: Scale all dimensions together, proportionally!
    
    depth = α^φ
    width = β^φ
    resolution = γ^φ
    
    Where:
    - φ: Compound coefficient (how much to scale)
    - α, β, γ: Constants found by grid search
    - Constraint: α × β² × γ² ≈ 2 (double FLOPS when φ increases by 1)
    
    For EfficientNet: α=1.2, β=1.1, γ=1.15
    
    EFFICIENTNET FAMILY:
    -------------------
    Model           Resolution   Params    Top-1 Acc
    -----------------------------------------------
    EfficientNet-B0   224        5.3M      77.1%
    EfficientNet-B1   240        7.8M      79.1%
    EfficientNet-B2   260        9.2M      80.1%
    EfficientNet-B3   300        12M       81.6%
    EfficientNet-B4   380        19M       82.9%
    EfficientNet-B5   456        30M       83.6%
    EfficientNet-B6   528        43M       84.0%
    EfficientNet-B7   600        66M       84.3%
    
    Compare: VGG16 has 138M params with 71.3% accuracy!
    
    BUILDING BLOCKS:
    ---------------
    EfficientNet uses Mobile Inverted Bottleneck (MBConv) blocks:
    
    1. Expansion: 1×1 conv expands channels (×6)
    2. Depthwise: 3×3 or 5×5 depthwise conv
    3. Squeeze-Excitation: Channel attention
    4. Projection: 1×1 conv reduces channels
    5. Skip connection (if input/output shapes match)
    
    SQUEEZE-AND-EXCITATION:
    ----------------------
    Channel attention mechanism:
    1. Squeeze: Global average pooling → (1, 1, C)
    2. Excitation: FC → ReLU → FC → Sigmoid → (1, 1, C)
    3. Scale: Multiply original features by attention weights
    
    This lets the network learn which channels are important.
    
    Parameters:
    -----------
    num_classes : int
        Number of output classes.
    input_shape : Tuple[int, int, int]
        Input image dimensions.
    freeze_base : bool
        Whether to freeze pre-trained layers.
    dense_units : int
        Neurons in dense layer.
    dropout_rate : float
        Dropout rate.
        
    Returns:
    --------
    Model
        EfficientNetB0-based model.
        
    Reference:
    ----------
    Tan & Le (2019): "EfficientNet: Rethinking Model Scaling for CNNs"
    https://arxiv.org/abs/1905.11946
    """
    logger.info(f"Building EfficientNetB0 with {num_classes} classes, freeze_base={freeze_base}")
    
    # Load pre-trained EfficientNetB0
    base_model = EfficientNetB0(
        weights='imagenet',
        include_top=False,
        input_shape=input_shape
    )
    
    base_model.trainable = not freeze_base
    
    if freeze_base:
        logger.info(f"Frozen {len(base_model.layers)} base layers")
    
    # Build classification head
    x = base_model.output
    x = GlobalAveragePooling2D(name='global_avg_pool')(x)
    x = Dense(dense_units, activation='relu', name='fc1')(x)
    x = Dropout(rate=dropout_rate, name='dropout')(x)
    output = Dense(num_classes, activation='softmax', name='predictions')(x)
    
    model = Model(inputs=base_model.input, outputs=output, name='EfficientNetB0_transfer')
    
    trainable = sum([tf.keras.backend.count_params(w) for w in model.trainable_weights])
    non_trainable = sum([tf.keras.backend.count_params(w) for w in model.non_trainable_weights])
    logger.info(f"EfficientNetB0 built: {trainable:,} trainable, {non_trainable:,} non-trainable params")
    
    return model


# ==============================================================================
# MOBILENETV2 ARCHITECTURE (TRANSFER LEARNING)
# ==============================================================================

def build_mobilenet(
    num_classes: int,
    input_shape: Tuple[int, int, int] = (224, 224, 3),
    freeze_base: bool = True,
    dense_units: int = 1024,
    dropout_rate: float = 0.5
) -> Model:
    """
    Build MobileNetV2 model with transfer learning.
    
    MOBILENET EXPLAINED:
    ====================
    MobileNet is designed for mobile and edge devices where:
    - Computational resources are limited
    - Low latency is crucial
    - Model size must be small (storage/download)
    
    KEY INNOVATION: DEPTHWISE SEPARABLE CONVOLUTIONS
    ------------------------------------------------
    Standard convolution:
    - Input: (H, W, C_in)
    - Kernel: (k, k, C_in, C_out)
    - Output: (H, W, C_out)
    - Computation: H × W × k² × C_in × C_out
    
    Depthwise Separable:
    
    1. Depthwise: One filter per channel
       - Kernel: (k, k, 1, C_in) 
       - Computation: H × W × k² × C_in
       
    2. Pointwise: 1×1 conv to combine channels
       - Kernel: (1, 1, C_in, C_out)
       - Computation: H × W × C_in × C_out
    
    Total: H × W × (k² + C_out) × C_in
    
    Reduction ratio: (k² + C_out) / (k² × C_out)
    For k=3, C_out=256: 8-9x fewer computations!
    
    MOBILENETV2 INNOVATIONS:
    -----------------------
    
    1. INVERTED RESIDUALS
    
       Standard Residual (ResNet):
       [wide] → [narrow] → [wide]
       
       Inverted Residual:
       [narrow] → [wide] → [narrow]
       
       Expand channels, apply depthwise conv, project back.
       Skip connection between narrow ends.
    
    2. LINEAR BOTTLENECKS
    
       ReLU destroys information in low-dimensional spaces:
       - If you have few channels, ReLU zeros can't be recovered
       - Solution: Use linear activation in the narrow bottleneck
       
       Block structure:
       narrow → expand (ReLU6) → depthwise (ReLU6) → project (linear) + skip
    
    3. ReLU6 ACTIVATION
    
       ReLU6(x) = min(max(0, x), 6)
       
       Clips values at 6 to improve quantization and numerical stability.
    
    ARCHITECTURE COMPARISON:
    -----------------------
    Model         Params    Mult-Adds    Top-1 Acc
    -----------------------------------------------
    VGG16         138M      15.5B        71.5%
    ResNet50      25.6M     4.1B         75.9%
    MobileNetV1   4.2M      575M         70.6%
    MobileNetV2   3.4M      300M         72.0%
    
    MobileNetV2: 40x fewer params than VGG16, similar accuracy!
    
    Parameters:
    -----------
    num_classes : int
        Number of output classes.
    input_shape : Tuple[int, int, int]
        Input image dimensions.
    freeze_base : bool
        Whether to freeze pre-trained layers.
    dense_units : int
        Neurons in dense layer.
    dropout_rate : float
        Dropout rate.
        
    Returns:
    --------
    Model
        MobileNetV2-based model.
        
    Reference:
    ----------
    Sandler et al. (2018): "MobileNetV2: Inverted Residuals and Linear Bottlenecks"
    https://arxiv.org/abs/1801.04381
    """
    logger.info(f"Building MobileNetV2 with {num_classes} classes, freeze_base={freeze_base}")
    
    # Load pre-trained MobileNetV2
    base_model = MobileNetV2(
        weights='imagenet',
        include_top=False,
        input_shape=input_shape
    )
    
    base_model.trainable = not freeze_base
    
    if freeze_base:
        logger.info(f"Frozen {len(base_model.layers)} base layers")
    
    # Build classification head
    x = base_model.output
    x = GlobalAveragePooling2D(name='global_avg_pool')(x)
    x = Dense(dense_units, activation='relu', name='fc1')(x)
    x = Dropout(rate=dropout_rate, name='dropout')(x)
    output = Dense(num_classes, activation='softmax', name='predictions')(x)
    
    model = Model(inputs=base_model.input, outputs=output, name='MobileNetV2_transfer')
    
    trainable = sum([tf.keras.backend.count_params(w) for w in model.trainable_weights])
    non_trainable = sum([tf.keras.backend.count_params(w) for w in model.non_trainable_weights])
    logger.info(f"MobileNetV2 built: {trainable:,} trainable, {non_trainable:,} non-trainable params")
    
    return model


# ==============================================================================
# MODEL FACTORY FUNCTION
# ==============================================================================

def build_model(config: Config) -> Model:
    """
    Factory function to build the appropriate model based on configuration.
    
    This function reads the model configuration and dispatches to the
    appropriate builder function. It provides a unified interface for
    all architectures.
    
    Parameters:
    -----------
    config : Config
        Configuration object with model settings.
        
    Returns:
    --------
    Model
        Built (but not compiled) Keras model.
        
    Example Usage:
    --------------
    >>> config = load_config('config/config.yaml')
    >>> model = build_model(config)
    >>> model.summary()
    
    Supported Architectures:
    ------------------------
    - "CustomCNN": Simple custom architecture
    - "VGG16": VGG16 with transfer learning
    - "ResNet50": ResNet50 with transfer learning
    - "EfficientNetB0": EfficientNetB0 with transfer learning
    - "MobileNetV2": MobileNetV2 with transfer learning
    """
    model_cfg = config.model
    data_cfg = config.data
    
    # Determine number of classes
    if model_cfg.num_classes is not None:
        num_classes = model_cfg.num_classes
    else:
        # Auto-detect from class names file
        from src.data.data_loader import load_class_names
        class_names = load_class_names(data_cfg.class_names_file)
        num_classes = len(class_names)
        logger.info(f"Auto-detected {num_classes} classes from {data_cfg.class_names_file}")
    
    input_shape = (data_cfg.img_height, data_cfg.img_width, data_cfg.channels)
    
    # Select and build model
    model_name = model_cfg.name.upper()
    
    if model_name == "CUSTOMCNN" or model_name == "CUSTOM":
        model = build_custom_cnn(
            num_classes=num_classes,
            input_shape=input_shape,
            dropout_rate=model_cfg.dropout_rate
        )
    elif model_name == "VGG16":
        model = build_vgg16(
            num_classes=num_classes,
            input_shape=input_shape,
            freeze_base=model_cfg.freeze_base,
            dense_units=model_cfg.dense_units,
            dropout_rate=model_cfg.dropout_rate
        )
    elif model_name == "RESNET50" or model_name == "RESNET":
        model = build_resnet50(
            num_classes=num_classes,
            input_shape=input_shape,
            freeze_base=model_cfg.freeze_base,
            dense_units=model_cfg.dense_units,
            dropout_rate=model_cfg.dropout_rate
        )
    elif model_name == "EFFICIENTNETB0" or model_name == "EFFICIENTNET":
        model = build_efficientnet(
            num_classes=num_classes,
            input_shape=input_shape,
            freeze_base=model_cfg.freeze_base,
            dense_units=model_cfg.dense_units,
            dropout_rate=model_cfg.dropout_rate
        )
    elif model_name == "MOBILENETV2" or model_name == "MOBILENET":
        model = build_mobilenet(
            num_classes=num_classes,
            input_shape=input_shape,
            freeze_base=model_cfg.freeze_base,
            dense_units=model_cfg.dense_units,
            dropout_rate=model_cfg.dropout_rate
        )
    else:
        raise ValueError(
            f"Unknown model architecture: {model_cfg.name}. "
            f"Supported: CustomCNN, VGG16, ResNet50, EfficientNetB0, MobileNetV2"
        )
    
    return model


# ==============================================================================
# FINE-TUNING UTILITIES
# ==============================================================================

def unfreeze_layers(model: Model, num_layers: int) -> None:
    """
    Unfreeze the top N layers of a model for fine-tuning.
    
    FINE-TUNING STRATEGY:
    --------------------
    After initial training with frozen base:
    1. Unfreeze some top layers of the base model
    2. Re-compile with a VERY LOW learning rate (1e-5)
    3. Continue training (fine-tuning)
    
    Why unfreeze from the top?
    - Top layers contain task-specific features
    - Bottom layers contain generic features (keep frozen)
    - Unfreezing bottom layers risks destroying good features
    
    Parameters:
    -----------
    model : Model
        The model to modify.
    num_layers : int
        Number of layers to unfreeze from the top.
    """
    # First, make model trainable
    model.trainable = True
    
    # Freeze all layers except the last num_layers
    layers_to_freeze = len(model.layers) - num_layers
    
    for layer in model.layers[:layers_to_freeze]:
        layer.trainable = False
    
    for layer in model.layers[layers_to_freeze:]:
        layer.trainable = True
    
    # Count trainable parameters
    trainable = sum([tf.keras.backend.count_params(w) for w in model.trainable_weights])
    
    logger.info(f"Unfroze top {num_layers} layers. Trainable params: {trainable:,}")


def get_model_summary(model: Model) -> str:
    """
    Get a string summary of the model architecture.
    
    Useful for logging and documentation.
    """
    string_list = []
    model.summary(print_fn=lambda x: string_list.append(x))
    return '\n'.join(string_list)
