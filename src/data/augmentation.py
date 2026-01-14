"""
==============================================================================
DATA AUGMENTATION MODULE FOR IMAGE CLASSIFICATION
==============================================================================

This module provides comprehensive data augmentation utilities with
scientific explanations of each technique.

WHAT IS DATA AUGMENTATION?
--------------------------
Data augmentation artificially increases the diversity of training data
by applying random transformations to original images. This helps:

1. PREVENT OVERFITTING: More diverse data = better generalization
2. IMPROVE ROBUSTNESS: Model learns to handle variations
3. REDUCE DATA REQUIREMENTS: Get more from limited data

MATHEMATICAL PERSPECTIVE:
-------------------------
Each augmentation is a transformation T that maps input image I to a
modified image I' = T(I). The key insight is that T should preserve
the class label - a rotated apple is still an apple.

Formally, if f(I) = y (model maps image to label), then after augmentation
we want f(T(I)) = y as well. Augmentation trains the model to be
INVARIANT to transformation T.

CHOOSING AUGMENTATIONS:
-----------------------
Not all augmentations are appropriate for all tasks:

✓ GOOD: Transformations the model might see in production
  - Camera angle variations → rotation, perspective
  - Lighting conditions → brightness, contrast
  - Object position → translation
  
✗ BAD: Transformations that change the meaning
  - Vertical flip for faces (upside-down faces are unnatural)
  - Heavy rotation for text (rotated text is unreadable)
  - Aggressive color changes for color-specific classes

AUGMENTATION PIPELINE ORDER:
----------------------------
Order matters! Recommended order:
1. Geometric (rotate, translate, scale, flip)
2. Color (brightness, contrast, saturation)
3. Noise/blur (if used)
4. Normalize (always last, after all transformations)

References:
-----------
- Shorten & Khoshgoftaar (2019): A survey on Image Data Augmentation
- AutoAugment: Cubuk et al. (2019) - Learning augmentation policies
- RandAugment: Cubuk et al. (2020) - Simple practical augmentation
==============================================================================
"""

import numpy as np
from typing import Tuple, List, Optional, Dict, Any, Callable
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt

from src.utils.logger import setup_logger

# Initialize logger for this module
logger = setup_logger(__name__)


# ==============================================================================
# AUGMENTATION CONFIGURATION
# ==============================================================================

class AugmentationPolicy:
    """
    A collection of augmentation settings that can be applied to data.
    
    This class allows defining and reusing augmentation configurations,
    and provides methods to visualize the effects of augmentations.
    
    AUGMENTATION STRENGTH:
    ----------------------
    Different training scenarios call for different augmentation intensities:
    
    - LIGHT: Small dataset, risk of making data unrealistic
      * Ideal for: Fine-tuning pre-trained models
      * Parameters: Small rotations (10°), minimal shifts
      
    - MEDIUM: Standard augmentation (default)
      * Ideal for: Most image classification tasks
      * Parameters: Moderate rotations (30°), typical shifts (0.2)
      
    - STRONG: Large dataset, need maximum regularization
      * Ideal for: Training from scratch, large datasets
      * Parameters: Large rotations (45°), aggressive transforms
    
    Example Usage:
    --------------
    >>> policy = AugmentationPolicy.medium()
    >>> datagen = policy.create_generator()
    >>> policy.visualize_augmentations(sample_image, num_samples=9)
    """
    
    def __init__(
        self,
        rotation_range: float = 0,
        width_shift_range: float = 0,
        height_shift_range: float = 0,
        shear_range: float = 0,
        zoom_range: float = 0,
        horizontal_flip: bool = False,
        vertical_flip: bool = False,
        brightness_range: Optional[Tuple[float, float]] = None,
        fill_mode: str = 'nearest',
        name: str = 'custom'
    ):
        """
        Initialize an augmentation policy.
        
        Parameters:
        -----------
        rotation_range : float
            Degree range for random rotations.
            
        width_shift_range : float
            Fraction of total width for random horizontal shifts.
            
        height_shift_range : float
            Fraction of total height for random vertical shifts.
            
        shear_range : float
            Shear intensity (shear angle in counter-clockwise direction in degrees).
            
        zoom_range : float
            Range for random zoom. If scalar, [1-zoom_range, 1+zoom_range].
            
        horizontal_flip : bool
            Whether to randomly flip inputs horizontally.
            
        vertical_flip : bool
            Whether to randomly flip inputs vertically.
            
        brightness_range : Tuple[float, float], optional
            Range for random brightness adjustment. E.g., (0.8, 1.2).
            
        fill_mode : str
            How to fill points outside the input boundaries.
            
        name : str
            Name of this policy for logging purposes.
        """
        self.rotation_range = rotation_range
        self.width_shift_range = width_shift_range
        self.height_shift_range = height_shift_range
        self.shear_range = shear_range
        self.zoom_range = zoom_range
        self.horizontal_flip = horizontal_flip
        self.vertical_flip = vertical_flip
        self.brightness_range = brightness_range
        self.fill_mode = fill_mode
        self.name = name
        
        logger.info(f"Created augmentation policy: {name}")
    
    @classmethod
    def none(cls) -> 'AugmentationPolicy':
        """
        No augmentation - only rescaling.
        
        Use for:
        - Validation and test data
        - When you want to evaluate without augmentation
        """
        return cls(name='none')
    
    @classmethod
    def light(cls) -> 'AugmentationPolicy':
        """
        Light augmentation policy.
        
        Suitable for:
        - Fine-tuning pre-trained models
        - Datasets where heavy augmentation is unrealistic
        - Early experiments
        
        Scientific Rationale:
        --------------------
        Pre-trained models have already learned rich features from
        ImageNet. Heavy augmentation might distort images beyond
        what the pre-trained features can recognize, hurting performance.
        
        Light augmentation provides regularization while staying close
        to the original image distribution.
        """
        return cls(
            rotation_range=10,
            width_shift_range=0.1,
            height_shift_range=0.1,
            shear_range=0.1,
            zoom_range=0.1,
            horizontal_flip=True,
            vertical_flip=False,
            brightness_range=(0.9, 1.1),
            fill_mode='nearest',
            name='light'
        )
    
    @classmethod
    def medium(cls) -> 'AugmentationPolicy':
        """
        Medium augmentation policy (default, recommended).
        
        Suitable for:
        - Standard image classification tasks
        - Most datasets
        
        This is the "safe" default that works well in most scenarios.
        """
        return cls(
            rotation_range=30,
            width_shift_range=0.2,
            height_shift_range=0.2,
            shear_range=0.2,
            zoom_range=0.2,
            horizontal_flip=True,
            vertical_flip=False,
            brightness_range=(0.8, 1.2),
            fill_mode='nearest',
            name='medium'
        )
    
    @classmethod
    def strong(cls) -> 'AugmentationPolicy':
        """
        Strong augmentation policy.
        
        Suitable for:
        - Training from scratch (no pre-training)
        - Large datasets where you want maximum regularization
        - When overfitting is a significant problem
        
        Warning:
        --------
        Strong augmentation can hurt performance if:
        - Dataset is small (augmented images become unrealistic)
        - Pre-training on ImageNet (features may not match warped images)
        """
        return cls(
            rotation_range=45,
            width_shift_range=0.3,
            height_shift_range=0.3,
            shear_range=0.3,
            zoom_range=0.3,
            horizontal_flip=True,
            vertical_flip=False,  # Still avoid for natural images
            brightness_range=(0.6, 1.4),
            fill_mode='nearest',
            name='strong'
        )
    
    @classmethod
    def fruit_optimized(cls) -> 'AugmentationPolicy':
        """
        Augmentation policy optimized for fruit classification.
        
        Domain-Specific Considerations:
        -------------------------------
        1. ROTATION: Fruits can appear at any angle
           - Use full 360° rotation range
           
        2. FLIPS: Fruits are symmetric, both flips are valid
           - Enable horizontal flip
           - Vertical flip: optional (some fruits have "top")
           
        3. ZOOM: Fruits can be at various distances
           - Moderate zoom range
           
        4. BRIGHTNESS: Lighting varies significantly
           - Moderate brightness range
           
        5. COLOR: Consider adding color augmentation
           - Hue/saturation shifts (not in basic Keras, need albumentations)
        """
        return cls(
            rotation_range=360,  # Fruits can be at any angle
            width_shift_range=0.2,
            height_shift_range=0.2,
            shear_range=0.1,  # Less shear - unnatural for round objects
            zoom_range=0.3,
            horizontal_flip=True,
            vertical_flip=True,  # Fruits look similar upside-down
            brightness_range=(0.7, 1.3),
            fill_mode='nearest',
            name='fruit_optimized'
        )
    
    def create_generator(self, rescale: float = 1./255) -> ImageDataGenerator:
        """
        Create a Keras ImageDataGenerator with this policy's settings.
        
        Parameters:
        -----------
        rescale : float
            Rescaling factor applied to pixel values.
            Default 1/255 normalizes [0, 255] to [0, 1].
            
        Returns:
        --------
        ImageDataGenerator
            Configured generator ready for training.
        """
        return ImageDataGenerator(
            rescale=rescale,
            rotation_range=self.rotation_range,
            width_shift_range=self.width_shift_range,
            height_shift_range=self.height_shift_range,
            shear_range=self.shear_range,
            zoom_range=self.zoom_range,
            horizontal_flip=self.horizontal_flip,
            vertical_flip=self.vertical_flip,
            brightness_range=self.brightness_range,
            fill_mode=self.fill_mode
        )
    
    def visualize_augmentations(
        self,
        image: np.ndarray,
        num_samples: int = 9,
        save_path: Optional[str] = None
    ) -> None:
        """
        Visualize the effects of this augmentation policy on a sample image.
        
        Creates a grid of augmented versions of the input image,
        useful for:
        - Verifying augmentation settings are reasonable
        - Checking for unrealistic transformations
        - Debugging data pipeline issues
        
        Parameters:
        -----------
        image : np.ndarray
            Original image to augment. Shape: (H, W, C) or (H, W).
            Values should be in [0, 255] range.
            
        num_samples : int
            Number of augmented versions to generate.
            Will be arranged in a square grid (e.g., 9 = 3x3).
            
        save_path : str, optional
            If provided, save the figure to this path.
        """
        from tensorflow.keras.preprocessing.image import img_to_array, array_to_img
        
        # Create generator WITHOUT rescaling for visualization
        datagen = ImageDataGenerator(
            rotation_range=self.rotation_range,
            width_shift_range=self.width_shift_range,
            height_shift_range=self.height_shift_range,
            shear_range=self.shear_range,
            zoom_range=self.zoom_range,
            horizontal_flip=self.horizontal_flip,
            vertical_flip=self.vertical_flip,
            brightness_range=self.brightness_range,
            fill_mode=self.fill_mode
        )
        
        # Ensure image is 4D (batch_size, height, width, channels)
        if len(image.shape) == 3:
            image = np.expand_dims(image, axis=0)
        
        # Calculate grid dimensions
        grid_size = int(np.ceil(np.sqrt(num_samples)))
        
        # Create figure
        fig, axes = plt.subplots(grid_size, grid_size, figsize=(12, 12))
        fig.suptitle(f'Augmentation Policy: {self.name}', fontsize=16)
        
        # Generate augmented images
        aug_iter = datagen.flow(image, batch_size=1)
        
        for i, ax in enumerate(axes.flat):
            if i < num_samples:
                # Get augmented image
                aug_image = next(aug_iter)[0].astype('uint8')
                ax.imshow(aug_image)
                ax.set_title(f'Sample {i+1}')
            ax.axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            logger.info(f"Saved augmentation visualization to: {save_path}")
        
        plt.show()
    
    def to_dict(self) -> Dict[str, Any]:
        """
        Convert policy to dictionary for serialization.
        
        Useful for:
        - Saving experiment configurations
        - Logging augmentation settings
        """
        return {
            'name': self.name,
            'rotation_range': self.rotation_range,
            'width_shift_range': self.width_shift_range,
            'height_shift_range': self.height_shift_range,
            'shear_range': self.shear_range,
            'zoom_range': self.zoom_range,
            'horizontal_flip': self.horizontal_flip,
            'vertical_flip': self.vertical_flip,
            'brightness_range': self.brightness_range,
            'fill_mode': self.fill_mode
        }
    
    def __repr__(self) -> str:
        return f"AugmentationPolicy(name='{self.name}')"


# ==============================================================================
# ADVANCED AUGMENTATION TECHNIQUES
# ==============================================================================

class MixupAugmentation:
    """
    Mixup data augmentation technique.
    
    WHAT IS MIXUP?
    --------------
    Mixup creates new training samples by linearly interpolating
    between pairs of existing samples and their labels.
    
    Mathematical Definition:
    -----------------------
    Given two samples (x_i, y_i) and (x_j, y_j):
    
        x_mix = λ * x_i + (1 - λ) * x_j
        y_mix = λ * y_i + (1 - λ) * y_j
    
    Where λ ~ Beta(α, α) with α as a hyperparameter.
    
    When α = 0: Returns original samples (no mixup)
    When α = 1: Uniform interpolation
    When α > 1: Prefer mixing with similar weights
    When 0 < α < 1: Prefer extreme interpolations
    
    WHY DOES MIXUP WORK?
    -------------------
    1. REGULARIZATION: Forces model to behave linearly between samples
    2. LESS CONFIDENT: Soft labels prevent overconfidence
    3. SMOOTHER DECISION BOUNDARIES: Reduces oscillations
    
    Empirical Results:
    ------------------
    - Improves generalization on CIFAR-10, ImageNet
    - Reduces calibration error (confidence = accuracy)
    - More robust to adversarial examples
    
    Reference:
    ----------
    Zhang et al. (2018): "mixup: Beyond Empirical Risk Minimization"
    https://arxiv.org/abs/1710.09412
    
    Example Usage:
    --------------
    >>> mixup = MixupAugmentation(alpha=0.2)
    >>> x_mix, y_mix = mixup.mix(x_batch, y_batch)
    """
    
    def __init__(self, alpha: float = 0.2):
        """
        Initialize Mixup augmentation.
        
        Parameters:
        -----------
        alpha : float
            Beta distribution parameter. Controls interpolation strength.
            - alpha = 0.2: Recommended for image classification
            - alpha = 0.4: Stronger mixing
        """
        self.alpha = alpha
        logger.info(f"Initialized Mixup augmentation with alpha={alpha}")
    
    def mix(
        self,
        x: np.ndarray,
        y: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Apply mixup to a batch of samples.
        
        Parameters:
        -----------
        x : np.ndarray
            Batch of images. Shape: (batch_size, height, width, channels)
        y : np.ndarray
            One-hot encoded labels. Shape: (batch_size, num_classes)
            
        Returns:
        --------
        Tuple of (x_mix, y_mix)
            Mixed images and labels with same shapes as inputs.
        """
        batch_size = x.shape[0]
        
        # Sample mixing coefficient from Beta distribution
        if self.alpha > 0:
            lam = np.random.beta(self.alpha, self.alpha)
        else:
            lam = 1.0
        
        # Create shuffled indices for mixing pairs
        indices = np.random.permutation(batch_size)
        
        # Mix images: weighted sum
        x_mix = lam * x + (1 - lam) * x[indices]
        
        # Mix labels: same weighted sum
        y_mix = lam * y + (1 - lam) * y[indices]
        
        return x_mix, y_mix


class CutoutAugmentation:
    """
    Cutout (Random Erasing) data augmentation.
    
    WHAT IS CUTOUT?
    ---------------
    Cutout randomly masks out square regions of the input image during training.
    This forces the model to recognize objects based on multiple features,
    not just one distinctive part.
    
    Mathematical Definition:
    -----------------------
    Given an image I and a mask M (rectangular region set to 0):
    
        I_cutout = I * (1 - M)
    
    The mask position is random, but the size is fixed.
    
    WHY DOES CUTOUT WORK?
    --------------------
    1. PREVENTS RELIANCE ON SPECIFIC FEATURES
       Model can't memorize that "apple = red color in center"
       
    2. SIMULATES OCCLUSION
       Real-world objects are often partially occluded
       
    3. REGULARIZATION
       Reduces overfitting by making task harder
    
    Comparison with Dropout:
    -----------------------
    - Dropout: Random neurons masked in hidden layers
    - Cutout: Random patches masked in input image
    
    Both force redundancy in learned representations.
    
    Reference:
    ----------
    DeVries & Taylor (2017): "Improved Regularization of CNNs with Cutout"
    https://arxiv.org/abs/1708.04552
    """
    
    def __init__(self, n_holes: int = 1, length: int = 32, fill_value: float = 0.0):
        """
        Initialize Cutout augmentation.
        
        Parameters:
        -----------
        n_holes : int
            Number of patches to cut out per image.
            
        length : int
            Side length of the square patches (in pixels).
            
        fill_value : float
            Value to fill the cut-out regions.
            0.0 = black, 0.5 = gray (if normalized to [0, 1])
        """
        self.n_holes = n_holes
        self.length = length
        self.fill_value = fill_value
        logger.info(f"Initialized Cutout: {n_holes} holes, {length}px square")
    
    def apply(self, image: np.ndarray) -> np.ndarray:
        """
        Apply cutout to a single image.
        
        Parameters:
        -----------
        image : np.ndarray
            Input image. Shape: (height, width, channels)
            
        Returns:
        --------
        np.ndarray
            Image with random patches masked.
        """
        h, w = image.shape[:2]
        mask = np.ones_like(image)
        
        for _ in range(self.n_holes):
            # Random center position
            y = np.random.randint(h)
            x = np.random.randint(w)
            
            # Calculate patch boundaries (clip to image bounds)
            y1 = np.clip(y - self.length // 2, 0, h)
            y2 = np.clip(y + self.length // 2, 0, h)
            x1 = np.clip(x - self.length // 2, 0, w)
            x2 = np.clip(x + self.length // 2, 0, w)
            
            # Create hole in mask
            mask[y1:y2, x1:x2] = self.fill_value
        
        return image * mask


# ==============================================================================
# AUGMENTATION VISUALIZATION UTILITIES
# ==============================================================================

def compare_augmentation_policies(
    image: np.ndarray,
    policies: List[AugmentationPolicy],
    samples_per_policy: int = 4,
    save_path: Optional[str] = None
) -> None:
    """
    Compare multiple augmentation policies side by side.
    
    Useful for:
    - Choosing the right augmentation strength
    - Presenting augmentation effects to stakeholders
    - Documentation and papers
    
    Parameters:
    -----------
    image : np.ndarray
        Original image to augment.
    policies : List[AugmentationPolicy]
        List of policies to compare.
    samples_per_policy : int
        Number of augmented samples per policy.
    save_path : str, optional
        Path to save the comparison figure.
    """
    n_policies = len(policies)
    
    fig, axes = plt.subplots(
        nrows=n_policies, 
        ncols=samples_per_policy + 1,  # +1 for original
        figsize=(3 * (samples_per_policy + 1), 3 * n_policies)
    )
    
    for row, policy in enumerate(policies):
        # Show original in first column
        axes[row, 0].imshow(image)
        axes[row, 0].set_title('Original' if row == 0 else '')
        axes[row, 0].set_ylabel(policy.name)
        axes[row, 0].axis('off')
        
        # Show augmented samples
        datagen = ImageDataGenerator(
            rotation_range=policy.rotation_range,
            width_shift_range=policy.width_shift_range,
            height_shift_range=policy.height_shift_range,
            shear_range=policy.shear_range,
            zoom_range=policy.zoom_range,
            horizontal_flip=policy.horizontal_flip,
            vertical_flip=policy.vertical_flip,
            fill_mode=policy.fill_mode
        )
        
        img_batch = np.expand_dims(image, axis=0)
        aug_iter = datagen.flow(img_batch, batch_size=1)
        
        for col in range(1, samples_per_policy + 1):
            aug_img = next(aug_iter)[0].astype('uint8')
            axes[row, col].imshow(aug_img)
            axes[row, col].axis('off')
    
    plt.suptitle('Augmentation Policy Comparison', fontsize=16)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"Saved comparison to: {save_path}")
    
    plt.show()
