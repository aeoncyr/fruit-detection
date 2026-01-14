"""
==============================================================================
PROFESSIONAL LOGGING SYSTEM FOR DEEP LEARNING PROJECTS
==============================================================================

This module implements a comprehensive logging system designed specifically
for machine learning experiments. Proper logging is essential for:

1. REPRODUCIBILITY: Track all parameters and decisions made during training
2. DEBUGGING: Identify issues in data processing or model training
3. MONITORING: Track training progress in real-time
4. DOCUMENTATION: Create a permanent record of experiment outcomes

LOGGING LEVELS EXPLAINED:
-------------------------
Python's logging module defines several severity levels:

    DEBUG (10)    : Detailed diagnostic information for debugging
                    Example: "Loading image batch 42, shape: (32, 224, 224, 3)"
    
    INFO (20)     : Confirmation that things are working as expected
                    Example: "Model compiled successfully with Adam optimizer"
    
    WARNING (30)  : Something unexpected happened, but the program continues
                    Example: "GPU memory running low, reducing batch size"
    
    ERROR (40)    : A more serious problem, some functionality failed
                    Example: "Failed to load checkpoint from path X"
    
    CRITICAL (50) : A very serious error, the program may not continue
                    Example: "Out of memory error - training aborted"

WHY BOTH FILE AND CONSOLE LOGGING?
----------------------------------
- Console logging: Immediate feedback during development
- File logging: Permanent record for later analysis, debugging, and auditing

LOG ROTATION:
-------------
Log files can grow very large during training. We use RotatingFileHandler to:
- Automatically create new log files when the current one exceeds a size limit
- Keep a limited number of backup files to prevent disk space issues
- Maintain chronological order for easy debugging

References:
-----------
- Python Logging Documentation: https://docs.python.org/3/library/logging.html
- Logging Best Practices: https://docs.python.org/3/howto/logging.html
==============================================================================
"""

import os
import sys
import logging
from logging.handlers import RotatingFileHandler
from datetime import datetime
from typing import Optional


def setup_logger(
    name: str = "fruit_detection",
    log_dir: str = "logs",
    console_level: int = logging.INFO,
    file_level: int = logging.DEBUG,
    max_bytes: int = 10 * 1024 * 1024,  # 10 MB
    backup_count: int = 5
) -> logging.Logger:
    """
    Set up a professional logging system with both console and file handlers.
    
    Parameters:
    -----------
    name : str
        Name of the logger. Using __name__ in modules creates a hierarchy.
        Example: "fruit_detection.training" is a child of "fruit_detection"
        
    log_dir : str
        Directory where log files will be stored.
        Created automatically if it doesn't exist.
        
    console_level : int
        Minimum severity level for console output.
        Default: INFO (shows INFO, WARNING, ERROR, CRITICAL)
        
    file_level : int
        Minimum severity level for file output.
        Default: DEBUG (shows everything, useful for debugging)
        
    max_bytes : int
        Maximum size of a single log file before rotation.
        Default: 10 MB (10 * 1024 * 1024 bytes)
        
    backup_count : int
        Number of backup log files to keep.
        Default: 5 (keeps the 5 most recent log files)
        
    Returns:
    --------
    logging.Logger
        Configured logger instance ready for use.
        
    Example Usage:
    --------------
    >>> logger = setup_logger("my_experiment")
    >>> logger.info("Starting training with learning rate: 0.001")
    >>> logger.debug("Batch 1 loss: 0.456")  # Only appears in file
    >>> logger.warning("GPU memory at 90%")
    >>> logger.error("Failed to save checkpoint")
    
    Scientific Note:
    ----------------
    In machine learning research, comprehensive logging enables:
    1. Experiment tracking without external tools
    2. Post-hoc analysis of training dynamics
    3. Identification of training instabilities
    4. Documentation for paper reproducibility
    """
    
    # ==========================================================================
    # STEP 1: Create the logger instance
    # ==========================================================================
    # getLogger() returns the same logger if called with the same name,
    # ensuring consistency across modules. This is the SINGLETON PATTERN.
    logger = logging.getLogger(name)
    
    # Set the minimum level for the logger itself
    # Handlers can have their own levels, but won't show anything below this
    logger.setLevel(logging.DEBUG)
    
    # Prevent adding duplicate handlers if setup_logger is called multiple times
    if logger.handlers:
        return logger
    
    # ==========================================================================
    # STEP 2: Create log directory
    # ==========================================================================
    # os.makedirs with exist_ok=True is idempotent - safe to call multiple times
    os.makedirs(log_dir, exist_ok=True)
    
    # Create a unique log filename with timestamp
    # Format: fruit_detection_20240114_123456.log
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f"{name}_{timestamp}.log")
    
    # ==========================================================================
    # STEP 3: Define log message format
    # ==========================================================================
    # The format string uses %-style formatting with special names:
    #   %(asctime)s     - Human-readable timestamp
    #   %(name)s        - Logger name (useful for hierarchical loggers)
    #   %(levelname)s   - Severity level (DEBUG, INFO, etc.)
    #   %(filename)s    - Source file name
    #   %(lineno)d      - Line number in source file
    #   %(funcName)s    - Function name where log was called
    #   %(message)s     - The actual log message
    
    # Detailed format for file logs (includes all debugging information)
    file_format = logging.Formatter(
        fmt='%(asctime)s | %(levelname)-8s | %(name)s | %(filename)s:%(lineno)d | %(funcName)s | %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # Cleaner format for console (easier to read during development)
    console_format = logging.Formatter(
        fmt='%(asctime)s | %(levelname)-8s | %(message)s',
        datefmt='%H:%M:%S'
    )
    
    # ==========================================================================
    # STEP 4: Create and configure file handler with rotation
    # ==========================================================================
    # RotatingFileHandler automatically manages log file size and rotation
    # 
    # How rotation works:
    # 1. Logs are written to: experiment.log
    # 2. When size exceeds max_bytes, file is renamed to: experiment.log.1
    # 3. A new experiment.log is created
    # 4. This continues up to backup_count files
    # 5. Oldest files are automatically deleted
    
    file_handler = RotatingFileHandler(
        filename=log_file,
        maxBytes=max_bytes,
        backupCount=backup_count,
        encoding='utf-8'  # Ensure proper handling of special characters
    )
    file_handler.setLevel(file_level)
    file_handler.setFormatter(file_format)
    
    # ==========================================================================
    # STEP 5: Create and configure console handler
    # ==========================================================================
    # StreamHandler writes to sys.stderr by default (standard for logs)
    # Using stderr keeps logs separate from program output (stdout)
    
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(console_level)
    console_handler.setFormatter(console_format)
    
    # ==========================================================================
    # STEP 6: Add handlers to logger
    # ==========================================================================
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    # Log the logger setup itself (meta-logging!)
    logger.info(f"Logger initialized. Log file: {log_file}")
    
    return logger


class TrainingProgressLogger:
    """
    Specialized logger for tracking training progress with metrics.
    
    This class provides a structured way to log training metrics that is:
    1. Easy to parse programmatically
    2. Human-readable in the console
    3. Suitable for creating training curves from logs
    
    Scientific Context:
    -------------------
    During neural network training, we track several key metrics:
    
    - LOSS: A measure of how wrong the model's predictions are
      Lower is better. Mathematically: L = -Σ y_true * log(y_pred)
      
    - ACCURACY: Proportion of correct predictions
      acc = (TP + TN) / (TP + TN + FP + FN)
      
    - LEARNING RATE: Step size for gradient descent
      May change during training (learning rate scheduling)
    
    Example Usage:
    --------------
    >>> progress_logger = TrainingProgressLogger(logger)
    >>> progress_logger.log_epoch_start(epoch=1, total_epochs=100)
    >>> progress_logger.log_batch(batch=10, total_batches=100, loss=0.5)
    >>> progress_logger.log_epoch_end(epoch=1, train_loss=0.3, val_loss=0.4)
    """
    
    def __init__(self, logger: logging.Logger):
        """
        Initialize the training progress logger.
        
        Parameters:
        -----------
        logger : logging.Logger
            The base logger instance to use for output.
        """
        self.logger = logger
        self.epoch_start_time = None
        
    def log_epoch_start(self, epoch: int, total_epochs: int) -> None:
        """
        Log the start of a training epoch.
        
        Parameters:
        -----------
        epoch : int
            Current epoch number (1-indexed for human readability)
        total_epochs : int
            Total number of epochs in training
        """
        self.epoch_start_time = datetime.now()
        self.logger.info("=" * 60)
        self.logger.info(f"EPOCH {epoch}/{total_epochs} STARTED")
        self.logger.info("=" * 60)
        
    def log_batch(
        self,
        batch: int,
        total_batches: int,
        loss: float,
        accuracy: Optional[float] = None,
        learning_rate: Optional[float] = None
    ) -> None:
        """
        Log progress within an epoch (batch-level logging).
        
        Note: This uses DEBUG level to avoid flooding the console.
        Batch-level information is still recorded in the log file.
        
        Parameters:
        -----------
        batch : int
            Current batch number
        total_batches : int
            Total batches in the epoch
        loss : float
            Loss value for this batch
        accuracy : float, optional
            Accuracy for this batch (if computed)
        learning_rate : float, optional
            Current learning rate
        """
        # Build the log message with available metrics
        msg = f"Batch {batch:4d}/{total_batches} | Loss: {loss:.6f}"
        
        if accuracy is not None:
            msg += f" | Acc: {accuracy:.4f}"
            
        if learning_rate is not None:
            msg += f" | LR: {learning_rate:.2e}"
            
        self.logger.debug(msg)
        
    def log_epoch_end(
        self,
        epoch: int,
        train_loss: float,
        val_loss: float,
        train_acc: Optional[float] = None,
        val_acc: Optional[float] = None,
        additional_metrics: Optional[dict] = None
    ) -> None:
        """
        Log a summary at the end of an epoch.
        
        This is the most important logging call during training as it
        records the metrics used to evaluate model progress.
        
        Parameters:
        -----------
        epoch : int
            Completed epoch number
        train_loss : float
            Average training loss over the epoch
        val_loss : float
            Validation loss (crucial for detecting overfitting)
        train_acc : float, optional
            Training accuracy
        val_acc : float, optional
            Validation accuracy (primary success metric)
        additional_metrics : dict, optional
            Any additional metrics to log (e.g., F1 score)
            
        Scientific Note:
        ----------------
        Comparing train_loss and val_loss reveals important training dynamics:
        
        - train_loss >> val_loss: Unusual, possible data issues
        - train_loss ≈ val_loss: Good generalization
        - train_loss << val_loss: OVERFITTING - model memorizing training data
        
        The gap between training and validation metrics is called the
        "generalization gap" and is a key indicator of model health.
        """
        # Calculate epoch duration
        if self.epoch_start_time:
            duration = datetime.now() - self.epoch_start_time
            duration_str = str(duration).split('.')[0]  # Remove microseconds
        else:
            duration_str = "N/A"
            
        self.logger.info("-" * 60)
        self.logger.info(f"EPOCH {epoch} COMPLETED | Duration: {duration_str}")
        self.logger.info("-" * 60)
        
        # Log loss values
        self.logger.info(f"  Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}")
        
        # Log accuracy if available
        if train_acc is not None and val_acc is not None:
            self.logger.info(f"  Train Acc:  {train_acc:.4f}    | Val Acc:  {val_acc:.4f}")
            
        # Calculate and log generalization gap
        loss_gap = val_loss - train_loss
        if loss_gap > 0.1:
            self.logger.warning(f"  ⚠️ Generalization gap: {loss_gap:.4f} - Possible overfitting!")
        elif loss_gap > 0.05:
            self.logger.info(f"  Generalization gap: {loss_gap:.4f} - Monitor for overfitting")
        else:
            self.logger.info(f"  Generalization gap: {loss_gap:.4f} - Good generalization")
            
        # Log additional metrics
        if additional_metrics:
            self.logger.info("  Additional Metrics:")
            for metric_name, value in additional_metrics.items():
                self.logger.info(f"    {metric_name}: {value:.4f}")
                
    def log_training_complete(
        self,
        best_epoch: int,
        best_val_loss: float,
        best_val_acc: Optional[float] = None,
        total_time: Optional[str] = None
    ) -> None:
        """
        Log a summary when training is complete.
        
        Parameters:
        -----------
        best_epoch : int
            Epoch number with the best validation performance
        best_val_loss : float
            Best validation loss achieved
        best_val_acc : float, optional
            Best validation accuracy achieved
        total_time : str, optional
            Total training duration
        """
        self.logger.info("=" * 60)
        self.logger.info("TRAINING COMPLETE")
        self.logger.info("=" * 60)
        self.logger.info(f"  Best Epoch: {best_epoch}")
        self.logger.info(f"  Best Validation Loss: {best_val_loss:.6f}")
        
        if best_val_acc is not None:
            self.logger.info(f"  Best Validation Accuracy: {best_val_acc:.4f}")
            
        if total_time:
            self.logger.info(f"  Total Training Time: {total_time}")
        self.logger.info("=" * 60)


# ==============================================================================
# MODULE-LEVEL LOGGER INSTANCE
# ==============================================================================
# This provides a default logger that can be imported directly:
#   from src.utils.logger import logger
#   logger.info("My message")

logger = setup_logger()
