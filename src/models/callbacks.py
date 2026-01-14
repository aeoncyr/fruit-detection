"""
==============================================================================
TRAINING CALLBACKS FOR DEEP LEARNING
==============================================================================

Callbacks are functions that are called at specific points during training.
They enable:
- Monitoring training progress
- Saving checkpoints
- Adjusting hyperparameters dynamically
- Early termination to prevent overfitting

CALLBACK EXECUTION ORDER:
-------------------------
Keras calls callbacks in this order:

TRAINING START:
    on_train_begin()

FOR EACH EPOCH:
    on_epoch_begin()
    
    FOR EACH BATCH:
        on_train_batch_begin()
        # Training step
        on_train_batch_end()
    
    on_epoch_end()  # <-- Most callbacks act here

TRAINING END:
    on_train_end()

CALLBACKS IN THIS MODULE:
-------------------------
1. EarlyStopping - Stop when validation stops improving
2. ModelCheckpoint - Save best model during training
3. LearningRateScheduler - Adjust learning rate dynamically
4. TensorBoard - Visualization logging
5. ReduceLROnPlateau - Reduce LR when stuck
6. CustomProgressCallback - Enhanced progress reporting

References:
-----------
- Keras Callbacks: https://keras.io/api/callbacks/
- Early Stopping: Prechelt (1998) - "Early Stopping - But When?"
==============================================================================
"""

import os
from typing import List, Optional, Callable, Dict, Any
import numpy as np
import math

from tensorflow.keras.callbacks import (
    Callback, EarlyStopping, ModelCheckpoint, 
    LearningRateScheduler, TensorBoard, ReduceLROnPlateau
)

from src.utils.config_loader import Config, TrainingConfig
from src.utils.logger import setup_logger

# Initialize logger
logger = setup_logger(__name__)


# ==============================================================================
# EARLY STOPPING
# ==============================================================================

def get_early_stopping(
    monitor: str = 'val_loss',
    patience: int = 5,
    min_delta: float = 0.001,
    restore_best_weights: bool = True,
    mode: str = 'auto'
) -> EarlyStopping:
    """
    Create an EarlyStopping callback.
    
    WHAT IS EARLY STOPPING?
    -----------------------
    Early stopping terminates training when performance on a held-out
    validation set stops improving. This is a form of regularization
    that prevents overfitting.
    
    WHY EARLY STOPPING?
    -------------------
    During training, we typically observe:
    
    1. Initially: Both train and val loss decrease (learning)
    2. Optimal point: Val loss starts to plateau
    3. Overfitting: Train loss continues to decrease, val loss INCREASES
    
    Early stopping finds the optimal point automatically!
    
    HOW IT WORKS:
    -------------
    - Track a monitored metric (usually val_loss)
    - If no improvement for 'patience' epochs, stop training
    - 'improvement' means change > min_delta
    - Optionally restore weights from best epoch
    
    MATHEMATICAL INTUITION:
    ----------------------
    We're estimating the point where:
    
        E_train ≈ E_val     (good generalization)
    
    Before this:  E_train > E_val (underfitting, need more training)
    After this:   E_train < E_val (overfitting, memorizing training data)
    
    Early stopping implicitly controls model complexity by limiting
    the number of gradient updates.
    
    Parameters:
    -----------
    monitor : str
        Metric to monitor. Usually 'val_loss' or 'val_accuracy'.
        
    patience : int
        Number of epochs with no improvement before stopping.
        - Too low: May stop during temporary plateau
        - Too high: Wastes time, may overfit
        - Typical: 5-10 for most problems
        
    min_delta : float
        Minimum change to qualify as an improvement.
        - 0: Any improvement counts
        - 0.001: Must improve by at least 0.1%
        
    restore_best_weights : bool
        If True, restore model to weights from best epoch.
        ESSENTIAL - otherwise you keep potentially overfitted weights!
        
    mode : str
        'min': Stop when metric stops decreasing (for loss)
        'max': Stop when metric stops increasing (for accuracy)
        'auto': Infer from metric name
        
    Returns:
    --------
    EarlyStopping
        Configured callback.
        
    Example:
    --------
    >>> early_stop = get_early_stopping(patience=5)
    >>> model.fit(x, y, callbacks=[early_stop])
    
    Reference:
    ----------
    Prechelt (1998): "Early Stopping - But When?"
    https://link.springer.com/chapter/10.1007/3-540-49430-8_3
    """
    logger.info(f"Creating EarlyStopping: monitor={monitor}, patience={patience}")
    
    callback = EarlyStopping(
        monitor=monitor,
        patience=patience,
        min_delta=min_delta,
        restore_best_weights=restore_best_weights,
        mode=mode,
        verbose=1  # Print when stopping
    )
    
    return callback


# ==============================================================================
# MODEL CHECKPOINT
# ==============================================================================

def get_model_checkpoint(
    filepath: str = 'checkpoints/best_model.h5',
    monitor: str = 'val_loss',
    save_best_only: bool = True,
    save_weights_only: bool = False,
    mode: str = 'auto'
) -> ModelCheckpoint:
    """
    Create a ModelCheckpoint callback.
    
    WHAT IS MODEL CHECKPOINT?
    -------------------------
    ModelCheckpoint saves the model (or just weights) during training.
    This is essential for:
    
    1. Recovering from crashes or interruptions
    2. Using the best model, not just the last one
    3. Creating model snapshots for ensemble methods
    
    SAVING STRATEGIES:
    ------------------
    
    1. Save every epoch:
       save_best_only=False
       Useful for: Analysis of training dynamics, ensembles
       
    2. Save best only:
       save_best_only=True
       Useful for: Production, limited disk space
       
    3. Save with epoch number:
       filepath='model_{epoch:02d}_{val_loss:.2f}.h5'
       Useful for: Comparing different training stages
    
    MODEL VS WEIGHTS:
    -----------------
    save_weights_only=False: Save complete model
        - Architecture + Weights + Optimizer state
        - Larger file size
        - Can resume training or use directly
        
    save_weights_only=True: Save only weights
        - Smaller file size
        - Need to rebuild model before loading
        - Useful when model architecture is in code
    
    Parameters:
    -----------
    filepath : str
        Path to save the model. Can include formatting:
        - {epoch}: Current epoch number
        - {val_loss:.2f}: Validation loss with 2 decimals
        
    monitor : str
        Metric to monitor for saving best model.
        
    save_best_only : bool
        If True, only save when monitored metric improves.
        
    save_weights_only : bool
        If True, only save model weights (not full model).
        
    mode : str
        'min': Save when metric decreases
        'max': Save when metric increases
        'auto': Infer from metric name
        
    Returns:
    --------
    ModelCheckpoint
        Configured callback.
    """
    # Ensure directory exists
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    logger.info(f"Creating ModelCheckpoint: {filepath}, save_best_only={save_best_only}")
    
    callback = ModelCheckpoint(
        filepath=filepath,
        monitor=monitor,
        save_best_only=save_best_only,
        save_weights_only=save_weights_only,
        mode=mode,
        verbose=1
    )
    
    return callback


# ==============================================================================
# LEARNING RATE SCHEDULING
# ==============================================================================

def get_reduce_lr_on_plateau(
    monitor: str = 'val_loss',
    factor: float = 0.5,
    patience: int = 3,
    min_lr: float = 1e-7,
    mode: str = 'auto'
) -> ReduceLROnPlateau:
    """
    Create a ReduceLROnPlateau callback.
    
    WHAT IS REDUCE LR ON PLATEAU?
    -----------------------------
    This callback reduces the learning rate when a metric has stopped
    improving. This is based on the observation that:
    
    - Initial training: High LR for fast progress
    - When stuck: Lower LR for finer adjustments
    
    It's like using large strides to approach a destination, then
    smaller steps as you get closer.
    
    WHY REDUCE LEARNING RATE?
    -------------------------
    The learning rate controls step size in gradient descent:
    
        θ_new = θ_old - η * ∇L
    
    If η is too large when near the optimum, you'll oscillate around
    it without converging. Reducing η allows finer adjustments.
    
    ReduceLROnPlateau VS Fixed Schedule:
    ------------------------------------
    Fixed schedule (LearningRateScheduler):
        - Reduces LR at predetermined epochs
        - Requires prior knowledge of training dynamics
        
    ReduceLROnPlateau:
        - Reduces LR based on actual training progress
        - Adaptive to the specific dataset/model
        - More robust
    
    Parameters:
    -----------
    monitor : str
        Metric to monitor.
        
    factor : float
        Factor by which to reduce LR. new_lr = old_lr * factor
        - 0.1: Aggressive reduction (10x smaller)
        - 0.5: Moderate reduction (2x smaller)
        
    patience : int
        Epochs with no improvement before reducing LR.
        Should be less than early_stopping patience!
        
    min_lr : float
        Minimum learning rate (won't reduce below this).
        
    mode : str
        'min', 'max', or 'auto'.
        
    Returns:
    --------
    ReduceLROnPlateau
        Configured callback.
    """
    logger.info(f"Creating ReduceLROnPlateau: factor={factor}, patience={patience}")
    
    callback = ReduceLROnPlateau(
        monitor=monitor,
        factor=factor,
        patience=patience,
        min_lr=min_lr,
        mode=mode,
        verbose=1
    )
    
    return callback


def create_lr_scheduler(
    schedule_type: str = 'step',
    initial_lr: float = 0.001,
    decay_factor: float = 0.1,
    decay_epochs: int = 10,
    warmup_epochs: int = 0,
    min_lr: float = 1e-7,
    total_epochs: int = 100
) -> LearningRateScheduler:
    """
    Create a LearningRateScheduler with various schedule types.
    
    LEARNING RATE SCHEDULES:
    ========================
    
    1. STEP DECAY:
       LR drops by factor every N epochs
       
       lr(epoch) = initial_lr * (decay_factor ^ floor(epoch / decay_epochs))
       
       Example: initial_lr=0.1, factor=0.1, every 30 epochs
       Epoch 1-30:  lr = 0.1
       Epoch 31-60: lr = 0.01
       Epoch 61-90: lr = 0.001
    
    2. EXPONENTIAL DECAY:
       LR decays continuously
       
       lr(epoch) = initial_lr * exp(-decay_rate * epoch)
       
       Smoother than step decay, but can decay too fast.
    
    3. COSINE ANNEALING:
       LR follows cosine curve
       
       lr(epoch) = min_lr + (initial_lr - min_lr) * (1 + cos(π * epoch / T)) / 2
       
       Benefits:
       - Smooth decay
       - Natural warm restart points
       - Works well with SGDR (Stochastic Gradient Descent with Restarts)
    
    4. WARMUP + DECAY:
       Start with low LR, increase to peak, then decay
       
       Warmup phase: lr = initial_lr * (epoch / warmup_epochs)
       Decay phase: Apply chosen decay schedule
       
       Why warmup?
       - Large batches need smaller initial LR to stabilize
       - Gives batch normalization statistics time to stabilize
    
    Parameters:
    -----------
    schedule_type : str
        Type of schedule: 'step', 'exponential', 'cosine'
        
    initial_lr : float
        Initial (or peak) learning rate.
        
    decay_factor : float
        For step/exp: Factor to multiply LR by.
        
    decay_epochs : int
        For step: Epochs between LR reductions.
        
    warmup_epochs : int
        Number of epochs for warmup (0 to disable).
        
    min_lr : float
        Minimum learning rate.
        
    total_epochs : int
        Total training epochs (for cosine schedule).
        
    Returns:
    --------
    LearningRateScheduler
        Configured callback.
    """
    
    def step_schedule(epoch, lr):
        """Step decay schedule."""
        drop = decay_factor ** (epoch // decay_epochs)
        new_lr = initial_lr * drop
        return max(new_lr, min_lr)
    
    def exponential_schedule(epoch, lr):
        """Exponential decay schedule."""
        decay_rate = -np.log(decay_factor) / decay_epochs
        new_lr = initial_lr * np.exp(-decay_rate * epoch)
        return max(new_lr, min_lr)
    
    def cosine_schedule(epoch, lr):
        """Cosine annealing schedule."""
        progress = epoch / total_epochs
        new_lr = min_lr + 0.5 * (initial_lr - min_lr) * (1 + np.cos(np.pi * progress))
        return new_lr
    
    def warmup_wrapper(schedule_fn):
        """Wrap a schedule with warmup."""
        def wrapped(epoch, lr):
            if epoch < warmup_epochs:
                # Linear warmup
                return initial_lr * (epoch + 1) / warmup_epochs
            else:
                return schedule_fn(epoch - warmup_epochs, lr)
        return wrapped
    
    # Select schedule function
    schedules = {
        'step': step_schedule,
        'exponential': exponential_schedule,
        'cosine': cosine_schedule
    }
    
    if schedule_type not in schedules:
        raise ValueError(f"Unknown schedule type: {schedule_type}")
    
    schedule_fn = schedules[schedule_type]
    
    # Apply warmup if specified
    if warmup_epochs > 0:
        schedule_fn = warmup_wrapper(schedule_fn)
        logger.info(f"Using {warmup_epochs} epochs of LR warmup")
    
    logger.info(f"Creating LearningRateScheduler: {schedule_type}, initial_lr={initial_lr}")
    
    return LearningRateScheduler(schedule_fn, verbose=1)


# ==============================================================================
# TENSORBOARD LOGGING
# ==============================================================================

def get_tensorboard_callback(
    log_dir: str = 'logs/tensorboard',
    histogram_freq: int = 1,
    write_graph: bool = True,
    write_images: bool = False,
    update_freq: str = 'epoch',
    profile_batch: int = 0
) -> TensorBoard:
    """
    Create a TensorBoard callback for visualization.
    
    WHAT IS TENSORBOARD?
    --------------------
    TensorBoard is a visualization toolkit that helps you understand,
    debug, and optimize your training.
    
    Features:
    - Real-time metric curves (loss, accuracy)
    - Model graph visualization
    - Weight histograms (distribution of weights over time)
    - Embedding projector (visualize high-dim data)
    - Profiler (identify performance bottlenecks)
    
    LAUNCHING TENSORBOARD:
    ----------------------
    In terminal:
        tensorboard --logdir logs/tensorboard
    
    Then open http://localhost:6006 in your browser.
    
    INTERPRETING TENSORBOARD:
    -------------------------
    
    1. LOSS CURVES
       - Training loss should decrease
       - Validation loss should also decrease
       - Gap between them indicates overfitting
       
    2. SMOOTHING
       - Use the smoothing slider to see trends
       - High smoothing: Easier to see trends
       - Low smoothing: See actual fluctuations
       
    3. WEIGHT HISTOGRAMS
       - Healthy: Distributions stay centered, not too wide
       - Dead neurons: Weights concentrated at 0
       - Exploding: Distributions expanding over time
    
    Parameters:
    -----------
    log_dir : str
        Directory for TensorBoard logs.
        
    histogram_freq : int
        Frequency (in epochs) to compute weight histograms.
        0 to disable (saves computation).
        
    write_graph : bool
        Whether to write the model graph.
        
    write_images : bool
        Whether to write model weights as images.
        
    update_freq : str
        'batch' or 'epoch' - when to write metrics.
        
    profile_batch : int
        Batch to profile (0 to disable).
        
    Returns:
    --------
    TensorBoard
        Configured callback.
    """
    # Create unique log directory with timestamp
    from datetime import datetime
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(log_dir, timestamp)
    
    os.makedirs(log_path, exist_ok=True)
    
    logger.info(f"Creating TensorBoard callback: {log_path}")
    
    callback = TensorBoard(
        log_dir=log_path,
        histogram_freq=histogram_freq,
        write_graph=write_graph,
        write_images=write_images,
        update_freq=update_freq,
        profile_batch=profile_batch
    )
    
    return callback


# ==============================================================================
# CUSTOM CALLBACKS
# ==============================================================================

class TrainingProgressCallback(Callback):
    """
    Custom callback for enhanced training progress reporting.
    
    Features beyond default Keras output:
    - Estimated time remaining
    - Peak performance tracking
    - Learning rate logging
    - Generalization gap monitoring
    
    GENERALIZATION GAP:
    ------------------
    The gap between training and validation performance:
    
        gap = val_loss - train_loss  (for loss metrics)
        gap = train_acc - val_acc    (for accuracy metrics)
    
    Interpretation:
    - Small gap: Good generalization
    - Growing gap: Overfitting
    - Negative gap: Unusual, possible data issues
    """
    
    def __init__(self, log_every_n_batches: int = 50):
        """
        Initialize the callback.
        
        Parameters:
        -----------
        log_every_n_batches : int
            Log batch-level info every N batches.
        """
        super().__init__()
        self.log_every_n_batches = log_every_n_batches
        
        # Tracking variables
        self.epoch_times = []
        self.best_val_loss = float('inf')
        self.best_val_acc = 0.0
        self.best_epoch = 0
        self.start_time = None
        self.epoch_start = None
        
    def on_train_begin(self, logs=None):
        """Called at the beginning of training."""
        import time
        self.start_time = time.time()
        logger.info("=" * 60)
        logger.info("TRAINING STARTED")
        logger.info("=" * 60)
        
    def on_epoch_begin(self, epoch, logs=None):
        """Called at the start of each epoch."""
        import time
        self.epoch_start = time.time()
        
    def on_train_batch_end(self, batch, logs=None):
        """Called at the end of each training batch."""
        if batch > 0 and batch % self.log_every_n_batches == 0:
            loss = logs.get('loss', 0)
            acc = logs.get('accuracy', 0)
            logger.debug(f"Batch {batch} - Loss: {loss:.4f}, Acc: {acc:.4f}")
    
    def on_epoch_end(self, epoch, logs=None):
        """Called at the end of each epoch."""
        import time
        
        # Calculate epoch duration
        epoch_duration = time.time() - self.epoch_start
        self.epoch_times.append(epoch_duration)
        
        # Extract metrics
        train_loss = logs.get('loss', 0)
        val_loss = logs.get('val_loss', 0)
        train_acc = logs.get('accuracy', 0)
        val_acc = logs.get('val_accuracy', 0)
        lr = logs.get('lr', self.model.optimizer.learning_rate.numpy())
        
        # Track best performance
        is_best = False
        if val_loss < self.best_val_loss:
            self.best_val_loss = val_loss
            self.best_val_acc = val_acc
            self.best_epoch = epoch + 1
            is_best = True
        
        # Calculate generalization gap
        loss_gap = val_loss - train_loss
        acc_gap = train_acc - val_acc
        
        # Estimate remaining time
        avg_epoch_time = np.mean(self.epoch_times)
        total_epochs = self.params.get('epochs', 100)
        remaining_epochs = total_epochs - (epoch + 1)
        eta = avg_epoch_time * remaining_epochs
        eta_str = f"{int(eta // 60)}m {int(eta % 60)}s"
        
        # Log epoch summary
        logger.info("-" * 60)
        logger.info(f"Epoch {epoch + 1}/{total_epochs} | Duration: {epoch_duration:.1f}s | ETA: {eta_str}")
        logger.info(f"  Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
        logger.info(f"  Train Acc:  {train_acc:.4f} | Val Acc:  {val_acc:.4f}")
        logger.info(f"  LR: {lr:.2e} | Gap (loss): {loss_gap:+.4f}")
        
        if is_best:
            logger.info(f"  ★ New best model! Val Loss: {val_loss:.4f}")
        
        # Warn about overfitting
        if loss_gap > 0.1:
            logger.warning(f"  ⚠️ Large generalization gap detected - possible overfitting")
    
    def on_train_end(self, logs=None):
        """Called at the end of training."""
        import time
        total_time = time.time() - self.start_time
        
        logger.info("=" * 60)
        logger.info("TRAINING COMPLETED")
        logger.info("=" * 60)
        logger.info(f"  Total Time: {int(total_time // 60)}m {int(total_time % 60)}s")
        logger.info(f"  Best Epoch: {self.best_epoch}")
        logger.info(f"  Best Val Loss: {self.best_val_loss:.4f}")
        logger.info(f"  Best Val Acc: {self.best_val_acc:.4f}")
        logger.info("=" * 60)


class MemoryMonitorCallback(Callback):
    """
    Monitor GPU memory usage during training.
    
    Useful for:
    - Optimizing batch size
    - Debugging OOM errors
    - Profiling memory efficiency
    """
    
    def __init__(self, log_every_n_epochs: int = 1):
        """
        Initialize the callback.
        
        Parameters:
        -----------
        log_every_n_epochs : int
            Log memory info every N epochs.
        """
        super().__init__()
        self.log_every_n_epochs = log_every_n_epochs
    
    def on_epoch_end(self, epoch, logs=None):
        """Log memory usage at end of epoch."""
        if (epoch + 1) % self.log_every_n_epochs != 0:
            return
            
        try:
            import tensorflow as tf
            
            # Get GPU memory info
            gpus = tf.config.list_physical_devices('GPU')
            if gpus:
                memory_info = tf.config.experimental.get_memory_info('GPU:0')
                current_mb = memory_info['current'] / (1024 ** 2)
                peak_mb = memory_info['peak'] / (1024 ** 2)
                logger.info(f"  GPU Memory: {current_mb:.0f}MB current, {peak_mb:.0f}MB peak")
        except Exception as e:
            logger.debug(f"Could not get memory info: {e}")


# ==============================================================================
# CALLBACK FACTORY
# ==============================================================================

def create_callbacks(config: Config) -> List[Callback]:
    """
    Create all callbacks based on configuration.
    
    This factory function reads the training configuration and creates
    the appropriate callbacks.
    
    Parameters:
    -----------
    config : Config
        Configuration object with training settings.
        
    Returns:
    --------
    List[Callback]
        List of configured callbacks ready for training.
        
    Example Usage:
    --------------
    >>> config = load_config('config/config.yaml')
    >>> callbacks = create_callbacks(config)
    >>> model.fit(x, y, callbacks=callbacks)
    """
    train_cfg = config.training
    callbacks = []
    
    logger.info("Creating training callbacks...")
    
    # Early Stopping
    if train_cfg.early_stopping:
        callbacks.append(get_early_stopping(
            patience=train_cfg.early_stopping_patience,
            min_delta=train_cfg.early_stopping_min_delta,
            restore_best_weights=train_cfg.early_stopping_restore_best
        ))
    
    # Model Checkpoint
    if train_cfg.checkpoint:
        checkpoint_path = os.path.join(train_cfg.checkpoint_dir, 'best_model.h5')
        callbacks.append(get_model_checkpoint(
            filepath=checkpoint_path,
            monitor=train_cfg.checkpoint_monitor,
            save_best_only=train_cfg.checkpoint_save_best_only
        ))
    
    # Learning Rate Scheduling
    if train_cfg.lr_scheduler == 'reduce_on_plateau':
        callbacks.append(get_reduce_lr_on_plateau(
            factor=train_cfg.lr_reduce_factor,
            patience=train_cfg.lr_reduce_patience,
            min_lr=train_cfg.lr_min
        ))
    elif train_cfg.lr_scheduler in ['step', 'cosine', 'exponential']:
        callbacks.append(create_lr_scheduler(
            schedule_type=train_cfg.lr_scheduler,
            initial_lr=train_cfg.learning_rate,
            total_epochs=train_cfg.epochs,
            min_lr=train_cfg.lr_min
        ))
    
    # TensorBoard
    if train_cfg.tensorboard:
        callbacks.append(get_tensorboard_callback(
            log_dir=train_cfg.tensorboard_dir
        ))
    
    # Custom Progress Callback
    callbacks.append(TrainingProgressCallback())
    
    # Memory Monitor (optional, useful for debugging)
    callbacks.append(MemoryMonitorCallback())
    
    logger.info(f"Created {len(callbacks)} callbacks")
    
    return callbacks
