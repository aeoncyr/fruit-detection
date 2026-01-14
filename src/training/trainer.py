"""
==============================================================================
TRAINING PIPELINE FOR DEEP LEARNING MODELS
==============================================================================

This module provides a comprehensive training pipeline for image classification
models, including compilation, training, fine-tuning, and experiment tracking.

TRAINING A NEURAL NETWORK - OVERVIEW:
=====================================

Training minimizes a LOSS FUNCTION by adjusting model WEIGHTS using
gradient-based optimization. The process:

1. FORWARD PASS: Compute predictions
   y_pred = model(x)

2. COMPUTE LOSS: Measure prediction error
   L = loss_function(y_true, y_pred)

3. BACKWARD PASS: Compute gradients via backpropagation
   ∂L/∂w for each weight w

4. UPDATE WEIGHTS: Apply optimizer update rule
   w_new = w - η * ∂L/∂w  (simplified)

5. REPEAT: Process all batches (one epoch), then repeat epochs

KEY CONCEPTS:
-------------

LOSS FUNCTIONS:
- Measure how wrong predictions are
- Should be differentiable (for gradient computation)
- Classification: Cross-entropy, Focal Loss
- Regression: MSE, MAE, Huber

OPTIMIZERS:
- Determine how weights are updated given gradients
- SGD: Classic, requires careful LR tuning
- Adam: Adaptive learning rates, good default
- AdamW: Adam with proper weight decay

LEARNING RATE:
- Most important hyperparameter!
- Controls step size during optimization
- Too high: Training diverges
- Too low: Training is slow, stuck in local minima

BATCH SIZE:
- Number of samples per gradient update
- Larger: More stable gradients, more memory
- Smaller: More noise, can help generalization

References:
-----------
- Goodfellow et al. (2016): Deep Learning - Chapter 8: Optimization
- Smith (2018): A Disciplined Approach to Neural Network Hyper-Parameters
==============================================================================
"""

import os
from typing import Optional, Tuple, Dict, Any, List
import numpy as np
from datetime import datetime

import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam, SGD, RMSprop, Optimizer
from tensorflow.keras.callbacks import Callback, History

from src.utils.config_loader import Config, TrainingConfig
from src.utils.logger import setup_logger
from src.models.architectures import build_model, unfreeze_layers
from src.models.callbacks import create_callbacks
from src.data.data_loader import (
    create_data_generators, 
    create_data_flows,
    load_class_names
)

# Initialize logger
logger = setup_logger(__name__)


# ==============================================================================
# OPTIMIZER CREATION
# ==============================================================================

def create_optimizer(config: Config) -> Optimizer:
    """
    Create an optimizer based on configuration.
    
    OPTIMIZER DEEP DIVE:
    ====================
    
    1. STOCHASTIC GRADIENT DESCENT (SGD)
    ------------------------------------
    The simplest optimizer, but often achieves best final accuracy.
    
    Update rule:
        v_t = μ * v_{t-1} + η * ∇L     (momentum)
        w_t = w_{t-1} - v_t
    
    Where:
        μ = momentum (typically 0.9)
        η = learning rate
        ∇L = gradient
    
    Pros: Simple, well-understood, often best generalization
    Cons: Requires careful LR tuning, slow convergence
    
    2. ADAM (Adaptive Moment Estimation)
    ------------------------------------
    Combines momentum with adaptive per-parameter learning rates.
    
    Update rules:
        m_t = β₁ * m_{t-1} + (1-β₁) * ∇L           (first moment estimate)
        v_t = β₂ * v_{t-1} + (1-β₂) * (∇L)²        (second moment estimate)
        m̂_t = m_t / (1 - β₁^t)                     (bias correction)
        v̂_t = v_t / (1 - β₂^t)                     (bias correction)
        w_t = w_{t-1} - η * m̂_t / (√v̂_t + ε)
    
    Default parameters: β₁=0.9, β₂=0.999, ε=1e-7
    
    Pros: Works well out-of-box, less sensitive to LR
    Cons: May generalize worse than SGD
    
    3. ADAMW (Adam with Weight Decay)
    ---------------------------------
    Fixes L2 regularization in Adam.
    
    Standard Adam with L2: Includes weight decay in gradient
    AdamW: Applies weight decay separately (decoupled)
    
    Mathematically:
        Standard: ∇L_reg = ∇L + λw  (regularization in gradient)
        AdamW: w_t = w_{t-1} - η * update - η * λ * w  (separate decay)
    
    This is the correct way to do L2 regularization with Adam!
    
    4. RMSPROP
    ----------
    Predecessor to Adam, uses only second moment.
    
        v_t = ρ * v_{t-1} + (1-ρ) * (∇L)²
        w_t = w_{t-1} - η * ∇L / (√v_t + ε)
    
    Good for RNNs where Adam can be unstable.
    
    Parameters:
    -----------
    config : Config
        Configuration with optimizer settings.
        
    Returns:
    --------
    Optimizer
        Configured Keras optimizer.
    """
    train_cfg = config.training
    opt_name = train_cfg.optimizer.lower()
    lr = train_cfg.learning_rate
    
    logger.info(f"Creating optimizer: {opt_name} with lr={lr}")
    
    if opt_name == 'adam':
        # Adam: Good default choice
        optimizer = Adam(
            learning_rate=lr,
            beta_1=0.9,    # Exponential decay rate for first moment
            beta_2=0.999,  # Exponential decay rate for second moment
            epsilon=1e-7   # Small constant for numerical stability
        )
    elif opt_name == 'adamw':
        # AdamW: Adam with proper weight decay
        from tensorflow.keras.optimizers import AdamW
        optimizer = AdamW(
            learning_rate=lr,
            weight_decay=train_cfg.weight_decay,
            beta_1=0.9,
            beta_2=0.999
        )
    elif opt_name == 'sgd':
        # SGD: Classic optimizer, often best final accuracy
        optimizer = SGD(
            learning_rate=lr,
            momentum=train_cfg.momentum,  # Typically 0.9
            nesterov=True  # Nesterov momentum (look-ahead gradient)
        )
    elif opt_name == 'rmsprop':
        # RMSprop: Good for RNNs
        optimizer = RMSprop(
            learning_rate=lr,
            rho=0.9  # Decay rate for running average
        )
    else:
        raise ValueError(f"Unknown optimizer: {opt_name}")
    
    return optimizer


# ==============================================================================
# MODEL COMPILATION
# ==============================================================================

def compile_model(model: Model, config: Config) -> None:
    """
    Compile a model with optimizer, loss, and metrics.
    
    COMPILATION EXPLAINED:
    ======================
    Compilation configures the model for training by specifying:
    
    1. OPTIMIZER: How to update weights
    2. LOSS FUNCTION: What to minimize
    3. METRICS: What to track (doesn't affect training)
    
    LOSS FUNCTIONS FOR CLASSIFICATION:
    ----------------------------------
    
    CATEGORICAL CROSS-ENTROPY:
    For multi-class classification with one-hot labels.
    
    L = -Σᵢ yᵢ * log(ŷᵢ)
    
    Where:
        yᵢ = true probability of class i (0 or 1 for one-hot)
        ŷᵢ = predicted probability of class i
    
    Only the true class contributes to loss (other terms are 0).
    
    Intuition:
    - If y=1 and ŷ≈1: -log(1) ≈ 0 (low loss, correct)
    - If y=1 and ŷ≈0: -log(0.01) ≈ 4.6 (high loss, wrong)
    
    SOFTMAX + CROSS-ENTROPY:
    -----------------------
    Using from_logits=True combines softmax and cross-entropy:
    
        L = -log(softmax(logits)_true_class)
    
    This is numerically more stable than separate softmax + CE.
    
    Parameters:
    -----------
    model : Model
        Keras model to compile.
    config : Config
        Configuration with training settings.
    """
    train_cfg = config.training
    
    # Create optimizer
    optimizer = create_optimizer(config)
    
    # Define loss function
    # Using label_smoothing=0 by default
    # Label smoothing: Instead of [0, 1, 0], use [0.05, 0.9, 0.05]
    # This prevents overconfidence and improves calibration
    loss = train_cfg.loss
    
    # Define metrics
    # Accuracy is most intuitive but can be misleading for imbalanced data
    metrics = [
        'accuracy',
        tf.keras.metrics.TopKCategoricalAccuracy(k=5, name='top_5_accuracy')
    ]
    
    # Compile the model
    model.compile(
        optimizer=optimizer,
        loss=loss,
        metrics=metrics
    )
    
    logger.info(f"Model compiled with {train_cfg.optimizer} optimizer and {loss} loss")
    logger.info(f"Metrics: {[m if isinstance(m, str) else m.name for m in metrics]}")


# ==============================================================================
# TRAINING FUNCTION
# ==============================================================================

def train_model(
    model: Model,
    train_data,
    val_data,
    config: Config,
    callbacks: Optional[List[Callback]] = None
) -> History:
    """
    Train a model with the given data and configuration.
    
    TRAINING PROCESS:
    =================
    
    FOR EACH EPOCH:
        1. Shuffle training data (already done by generator)
        2. FOR EACH BATCH:
            a. Forward pass: Compute predictions
            b. Compute loss
            c. Backward pass: Compute gradients
            d. Update weights using optimizer
        3. Evaluate on validation data (no gradient updates)
        4. Execute callbacks (logging, checkpointing, etc.)
        5. Possibly early stop if validation stagnates
    
    STEPS PER EPOCH:
    ----------------
    steps_per_epoch = num_train_samples // batch_size
    
    This determines how many gradient updates per epoch.
    
    VALIDATION FREQUENCY:
    --------------------
    By default, validation runs after every epoch.
    For large datasets, you might validate every N epochs.
    
    Parameters:
    -----------
    model : Model
        Compiled Keras model.
    train_data : DirectoryIterator
        Training data generator.
    val_data : DirectoryIterator
        Validation data generator.
    config : Config
        Training configuration.
    callbacks : List[Callback], optional
        List of callbacks. If None, created from config.
        
    Returns:
    --------
    History
        Training history with metrics for each epoch.
    """
    train_cfg = config.training
    
    # Create callbacks if not provided
    if callbacks is None:
        callbacks = create_callbacks(config)
    
    # Calculate steps
    steps_per_epoch = train_data.samples // config.data.batch_size
    validation_steps = val_data.samples // config.data.batch_size
    
    logger.info("=" * 60)
    logger.info("STARTING TRAINING")
    logger.info("=" * 60)
    logger.info(f"Training samples: {train_data.samples}")
    logger.info(f"Validation samples: {val_data.samples}")
    logger.info(f"Batch size: {config.data.batch_size}")
    logger.info(f"Steps per epoch: {steps_per_epoch}")
    logger.info(f"Epochs: {train_cfg.epochs}")
    
    # Train the model
    history = model.fit(
        train_data,
        epochs=train_cfg.epochs,
        validation_data=val_data,
        steps_per_epoch=steps_per_epoch,
        validation_steps=validation_steps,
        callbacks=callbacks,
        verbose=1  # Progress bar
    )
    
    return history


# ==============================================================================
# FINE-TUNING
# ==============================================================================

def fine_tune_model(
    model: Model,
    train_data,
    val_data,
    config: Config,
    num_layers_to_unfreeze: Optional[int] = None
) -> History:
    """
    Fine-tune a pre-trained model by unfreezing top layers.
    
    FINE-TUNING EXPLAINED:
    ======================
    
    After initial training with frozen base:
    1. Unfreeze some top layers of the base model
    2. Re-compile with VERY LOW learning rate
    3. Continue training (fine-tuning)
    
    WHY FINE-TUNE?
    --------------
    Pre-trained features are good, but may not be optimal for your task.
    Fine-tuning allows gentle adaptation:
    
    - Keep lower layers (generic features) mostly frozen
    - Allow top layers (task-specific features) to adapt
    - Use low LR to avoid destroying pre-trained features
    
    FINE-TUNING STRATEGY:
    --------------------
    
    1. NUMBER OF LAYERS TO UNFREEZE
       - More layers: More adaptation, higher risk of overfitting
       - Fewer layers: Less adaptation, safer
       - Start with ~20% of top layers
    
    2. LEARNING RATE
       - Should be 10-100x lower than initial training
       - Typical: 1e-5 to 1e-6
       - Too high: Destroys pre-trained features
    
    3. EPOCHS
       - Usually fewer than initial training
       - Watch for overfitting closely
    
    LAYER FREEZING IN KERAS:
    -----------------------
    layer.trainable = False prevents weight updates for that layer.
    
    Important: Must re-compile model after changing trainable status!
    
    Parameters:
    -----------
    model : Model
        Model that has already been trained with frozen base.
    train_data : DirectoryIterator
        Training data.
    val_data : DirectoryIterator
        Validation data.
    config : Config
        Configuration (uses fine_tune settings).
    num_layers_to_unfreeze : int, optional
        Override for number of layers to unfreeze.
        
    Returns:
    --------
    History
        Fine-tuning history.
    """
    model_cfg = config.model
    train_cfg = config.training
    
    # Determine number of layers to unfreeze
    if num_layers_to_unfreeze is None:
        num_layers_to_unfreeze = model_cfg.fine_tune_layers
    
    logger.info("=" * 60)
    logger.info("STARTING FINE-TUNING")
    logger.info("=" * 60)
    
    # Unfreeze top layers
    unfreeze_layers(model, num_layers_to_unfreeze)
    
    # Re-compile with low learning rate
    # This is crucial - using original LR will destroy features!
    fine_tune_lr = model_cfg.fine_tune_lr
    
    logger.info(f"Fine-tuning with learning rate: {fine_tune_lr}")
    
    model.compile(
        optimizer=Adam(learning_rate=fine_tune_lr),
        loss=train_cfg.loss,
        metrics=['accuracy', tf.keras.metrics.TopKCategoricalAccuracy(k=5)]
    )
    
    # Create callbacks for fine-tuning
    callbacks = create_callbacks(config)
    
    # Update checkpoint path to avoid overwriting
    for callback in callbacks:
        if hasattr(callback, 'filepath') and 'best_model' in str(callback.filepath):
            callback.filepath = callback.filepath.replace('best_model', 'fine_tuned_model')
    
    # Calculate steps
    steps_per_epoch = train_data.samples // config.data.batch_size
    validation_steps = val_data.samples // config.data.batch_size
    
    # Fine-tune
    history = model.fit(
        train_data,
        epochs=model_cfg.fine_tune_epochs,
        validation_data=val_data,
        steps_per_epoch=steps_per_epoch,
        validation_steps=validation_steps,
        callbacks=callbacks,
        verbose=1
    )
    
    return history


# ==============================================================================
# FULL TRAINING PIPELINE
# ==============================================================================

class Trainer:
    """
    Complete training pipeline that handles the entire training workflow.
    
    This class encapsulates:
    - Model building
    - Data loading
    - Training
    - Optional fine-tuning
    - Model saving
    
    Example Usage:
    --------------
    >>> config = load_config('config/config.yaml')
    >>> trainer = Trainer(config)
    >>> trainer.setup()
    >>> history = trainer.train()
    >>> trainer.save_model('my_model.h5')
    """
    
    def __init__(self, config: Config):
        """
        Initialize the trainer.
        
        Parameters:
        -----------
        config : Config
            Complete configuration object.
        """
        self.config = config
        self.model = None
        self.train_data = None
        self.val_data = None
        self.test_data = None
        self.class_names = None
        self.history = None
        self.fine_tune_history = None
        
    def setup(self) -> None:
        """
        Set up the training environment: data, model, directories.
        """
        logger.info("Setting up training environment...")
        
        # Create output directories
        os.makedirs(self.config.training.checkpoint_dir, exist_ok=True)
        os.makedirs(self.config.training.tensorboard_dir, exist_ok=True)
        
        # Load class names
        self.class_names = load_class_names(self.config.data.class_names_file)
        logger.info(f"Loaded {len(self.class_names)} classes")
        
        # Update num_classes in config
        self.config.model.num_classes = len(self.class_names)
        
        # Create data generators
        train_gen, val_gen, test_gen = create_data_generators(self.config)
        
        # Create data flows
        self.train_data, self.val_data, self.test_data = create_data_flows(
            train_gen, val_gen, test_gen, self.config
        )
        
        # Build model
        self.model = build_model(self.config)
        
        # Compile model
        compile_model(self.model, self.config)
        
        logger.info("Setup complete!")
        
    def train(self) -> History:
        """
        Run the training loop.
        
        Returns:
        --------
        History
            Training history.
        """
        if self.model is None or self.train_data is None:
            raise RuntimeError("Must call setup() before train()")
        
        # Train the model
        self.history = train_model(
            self.model,
            self.train_data,
            self.val_data,
            self.config
        )
        
        # Fine-tune if configured
        if self.config.model.fine_tune:
            logger.info("Starting fine-tuning phase...")
            self.fine_tune_history = fine_tune_model(
                self.model,
                self.train_data,
                self.val_data,
                self.config
            )
        
        return self.history
        
    def save_model(self, filepath: Optional[str] = None) -> str:
        """
        Save the trained model.
        
        Parameters:
        -----------
        filepath : str, optional
            Path to save the model. If None, uses default path.
            
        Returns:
        --------
        str
            Path where model was saved.
        """
        if filepath is None:
            filepath = os.path.join(
                self.config.training.checkpoint_dir,
                'final_model.h5'
            )
        
        self.model.save(filepath)
        logger.info(f"Model saved to: {filepath}")
        
        return filepath
    
    def get_training_summary(self) -> Dict[str, Any]:
        """
        Get a summary of the training results.
        
        Returns:
        --------
        Dict[str, Any]
            Dictionary with training statistics.
        """
        if self.history is None:
            raise RuntimeError("No training history available. Train first!")
        
        history = self.history.history
        
        # Find best epoch
        val_loss = history['val_loss']
        best_epoch = np.argmin(val_loss) + 1
        best_val_loss = val_loss[best_epoch - 1]
        best_val_acc = history['val_accuracy'][best_epoch - 1]
        
        summary = {
            'model': self.config.model.name,
            'total_epochs': len(val_loss),
            'best_epoch': best_epoch,
            'best_val_loss': best_val_loss,
            'best_val_acc': best_val_acc,
            'final_train_loss': history['loss'][-1],
            'final_train_acc': history['accuracy'][-1],
            'final_val_loss': val_loss[-1],
            'final_val_acc': history['val_accuracy'][-1]
        }
        
        if self.fine_tune_history is not None:
            ft_history = self.fine_tune_history.history
            summary['fine_tune_epochs'] = len(ft_history['val_loss'])
            summary['fine_tune_best_val_loss'] = min(ft_history['val_loss'])
            summary['fine_tune_best_val_acc'] = max(ft_history['val_accuracy'])
        
        return summary
