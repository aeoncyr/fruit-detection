"""
==============================================================================
VISUALIZATION UTILITIES FOR DEEP LEARNING
==============================================================================

This module provides publication-quality visualizations for training analysis,
model evaluation, and result presentation.

VISUALIZATION GUIDELINES:
=========================

1. CLARITY: Visualizations should be immediately understandable
2. ACCURACY: Scales, labels, and legends must be correct
3. AESTHETICS: Use consistent colors, fonts, and styles
4. ACCESSIBILITY: Consider colorblind-friendly palettes

MATPLOTLIB BEST PRACTICES:
--------------------------
- Use figure and axes explicitly (OOP interface)
- Set appropriate figure size for context
- Add descriptive titles and axis labels
- Include legends when multiple series
- Save in high DPI for publications (300+)

References:
-----------
- Rougier et al. (2014): Ten Simple Rules for Better Figures
- Matplotlib Documentation: https://matplotlib.org/
==============================================================================
"""

import os
import numpy as np
from typing import List, Optional, Dict, Any, Tuple
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns
from tensorflow.keras.callbacks import History

from src.utils.logger import setup_logger

# Initialize logger
logger = setup_logger(__name__)

# Set style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")


# ==============================================================================
# COLOR SCHEMES
# ==============================================================================

class ColorScheme:
    """
    Consistent color schemes for visualizations.
    
    Using consistent colors helps with:
    - Branding and recognition
    - Colorblind accessibility
    - Professional appearance
    """
    # Primary colors
    PRIMARY = '#2E86AB'     # Blue
    SECONDARY = '#A23B72'   # Magenta
    ACCENT = '#F18F01'      # Orange
    
    # Training colors
    TRAIN = '#2E86AB'       # Blue for training
    VAL = '#E94F37'         # Red for validation
    TEST = '#44AF69'        # Green for test
    
    # Status colors
    SUCCESS = '#44AF69'     # Green
    WARNING = '#F18F01'     # Orange
    ERROR = '#E94F37'       # Red
    
    # Colorblind-friendly palette
    COLORBLIND_SAFE = [
        '#0077BB',  # Blue
        '#CC3311',  # Red
        '#009988',  # Teal
        '#EE7733',  # Orange
        '#33BBEE',  # Cyan
        '#EE3377',  # Magenta
        '#BBBBBB',  # Grey
    ]


# ==============================================================================
# TRAINING HISTORY PLOTS
# ==============================================================================

def plot_training_history(
    history: History,
    metrics: List[str] = ['loss', 'accuracy'],
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (14, 5)
) -> plt.Figure:
    """
    Plot training and validation metrics over epochs.
    
    TRAINING CURVES INTERPRETATION:
    ===============================
    
    IDEAL BEHAVIOR:
    - Both train and val curves decrease/increase together
    - Curves level off near the end (convergence)
    - Small gap between train and val (good generalization)
    
    OVERFITTING INDICATORS:
    - Train loss continues to decrease
    - Val loss starts increasing (divergence)
    - Growing gap between curves
    
    UNDERFITTING INDICATORS:
    - Both curves plateau at high loss
    - Neither curve improves much
    - Consider: larger model, more epochs, different LR
    
    LEARNING RATE ISSUES:
    - Very noisy curves: LR too high
    - Extremely slow progress: LR too low
    - Loss explodes: LR way too high
    
    Parameters:
    -----------
    history : History
        Keras training history object.
    metrics : List[str]
        Metrics to plot (e.g., ['loss', 'accuracy']).
    save_path : str, optional
        Path to save the figure.
    figsize : Tuple[int, int]
        Figure size in inches.
        
    Returns:
    --------
    plt.Figure
        The matplotlib figure object.
    """
    history_dict = history.history if hasattr(history, 'history') else history
    epochs = range(1, len(history_dict['loss']) + 1)
    
    num_metrics = len(metrics)
    fig, axes = plt.subplots(1, num_metrics, figsize=figsize)
    
    if num_metrics == 1:
        axes = [axes]
    
    for ax, metric in zip(axes, metrics):
        # Training metric
        train_key = metric
        train_values = history_dict.get(train_key, [])
        
        # Validation metric
        val_key = f'val_{metric}'
        val_values = history_dict.get(val_key, [])
        
        # Plot curves
        if train_values:
            ax.plot(epochs, train_values, 
                   color=ColorScheme.TRAIN, 
                   linewidth=2,
                   label=f'Training {metric.title()}',
                   marker='o', markersize=4)
        
        if val_values:
            ax.plot(epochs, val_values, 
                   color=ColorScheme.VAL, 
                   linewidth=2,
                   label=f'Validation {metric.title()}',
                   marker='s', markersize=4)
            
            # Mark best epoch
            if 'loss' in metric.lower():
                best_epoch = np.argmin(val_values) + 1
                best_val = min(val_values)
            else:
                best_epoch = np.argmax(val_values) + 1
                best_val = max(val_values)
            
            ax.axvline(x=best_epoch, color=ColorScheme.SUCCESS, 
                      linestyle='--', alpha=0.7, label=f'Best: Epoch {best_epoch}')
            ax.scatter([best_epoch], [best_val], 
                      color=ColorScheme.SUCCESS, s=100, zorder=5, marker='*')
        
        # Formatting
        ax.set_xlabel('Epoch', fontsize=12)
        ax.set_ylabel(metric.title(), fontsize=12)
        ax.set_title(f'Training & Validation {metric.title()}', fontsize=14, fontweight='bold')
        ax.legend(loc='best', fontsize=10)
        ax.grid(True, alpha=0.3)
        
        # Integer x-axis
        ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Training history plot saved to: {save_path}")
    
    return fig


def plot_learning_rate_history(
    history: History,
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (10, 5)
) -> plt.Figure:
    """
    Plot learning rate changes over training.
    
    Useful for:
    - Verifying LR scheduling is working
    - Understanding when LR reductions occurred
    - Correlating LR changes with loss changes
    
    Parameters:
    -----------
    history : History
        Training history (must include 'lr' key).
    save_path : str, optional
        Path to save the figure.
    figsize : Tuple[int, int]
        Figure size.
        
    Returns:
    --------
    plt.Figure
        The figure object.
    """
    history_dict = history.history if hasattr(history, 'history') else history
    
    if 'lr' not in history_dict:
        logger.warning("No learning rate history found")
        return None
    
    lr_values = history_dict['lr']
    epochs = range(1, len(lr_values) + 1)
    
    fig, ax = plt.subplots(figsize=figsize)
    
    ax.plot(epochs, lr_values, 
           color=ColorScheme.ACCENT, 
           linewidth=2, 
           marker='o', markersize=5)
    
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Learning Rate', fontsize=12)
    ax.set_title('Learning Rate Schedule', fontsize=14, fontweight='bold')
    ax.set_yscale('log')  # Log scale for LR
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Learning rate plot saved to: {save_path}")
    
    return fig


# ==============================================================================
# CONFUSION MATRIX VISUALIZATION
# ==============================================================================

def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: Optional[List[str]] = None,
    normalize: bool = True,
    title: str = 'Confusion Matrix',
    save_path: Optional[str] = None,
    figsize: Optional[Tuple[int, int]] = None,
    cmap: str = 'Blues'
) -> plt.Figure:
    """
    Create an annotated heatmap of the confusion matrix.
    
    CONFUSION MATRIX VISUALIZATION:
    ===============================
    
    Color intensity shows frequency:
    - Dark diagonal = correct predictions (good!)
    - Dark off-diagonal = frequent confusions (investigate!)
    
    Reading the matrix:
    - Each row is an actual class
    - Each column is a predicted class
    - Cell (i,j) = samples of class i predicted as class j
    
    NORMALIZATION:
    - True: Show proportions (0-1 scale)
    - False: Show raw counts
    
    For large confusion matrices (many classes):
    - Consider showing only top confusions
    - Use interactive visualization
    - Focus on problematic class pairs
    
    Parameters:
    -----------
    cm : np.ndarray
        Confusion matrix (N x N array).
    class_names : List[str], optional
        Names for each class.
    normalize : bool
        Whether to normalize by row (actual class).
    title : str
        Plot title.
    save_path : str, optional
        Path to save figure.
    figsize : Tuple[int, int], optional
        Figure size. Auto-calculated if None.
    cmap : str
        Colormap name.
        
    Returns:
    --------
    plt.Figure
        The figure object.
    """
    # Normalize if requested
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1, keepdims=True)
        cm = np.nan_to_num(cm)  # Handle division by zero
        fmt = '.2f'
        vmax = 1.0
    else:
        fmt = 'd'
        vmax = None
    
    # Auto figure size based on number of classes
    n_classes = len(cm)
    if figsize is None:
        size = max(8, min(20, n_classes * 0.5))
        figsize = (size, size)
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # Create heatmap
    im = ax.imshow(cm, interpolation='nearest', cmap=cmap, vmax=vmax)
    
    # Add colorbar
    cbar = ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.set_ylabel('Proportion' if normalize else 'Count', rotation=-90, va='bottom')
    
    # Set ticks and labels
    if class_names is not None:
        tick_marks = np.arange(n_classes)
        ax.set_xticks(tick_marks)
        ax.set_yticks(tick_marks)
        
        # Rotate and truncate long labels
        if n_classes > 20:
            class_labels = [name[:8] + '...' if len(name) > 10 else name for name in class_names]
            fontsize = 6
        elif n_classes > 10:
            class_labels = class_names
            fontsize = 8
        else:
            class_labels = class_names
            fontsize = 10
        
        ax.set_xticklabels(class_labels, rotation=45, ha='right', fontsize=fontsize)
        ax.set_yticklabels(class_labels, fontsize=fontsize)
    
    # Add annotations (only for smaller matrices)
    if n_classes <= 20:
        thresh = cm.max() / 2.
        for i in range(n_classes):
            for j in range(n_classes):
                color = 'white' if cm[i, j] > thresh else 'black'
                text = format(cm[i, j], fmt)
                ax.text(j, i, text, ha='center', va='center', color=color, fontsize=8)
    
    ax.set_xlabel('Predicted Label', fontsize=12)
    ax.set_ylabel('True Label', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Confusion matrix plot saved to: {save_path}")
    
    return fig


def plot_top_confusions(
    confusion_analysis: Dict[str, Any],
    top_n: int = 10,
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (12, 6)
) -> plt.Figure:
    """
    Plot the most common class confusions as a bar chart.
    
    This is useful for large confusion matrices where the full
    matrix visualization is hard to read.
    
    Parameters:
    -----------
    confusion_analysis : Dict
        Analysis dict from compute_confusion_matrix.
    top_n : int
        Number of top confusions to show.
    save_path : str, optional
        Path to save figure.
    figsize : Tuple[int, int]
        Figure size.
        
    Returns:
    --------
    plt.Figure
        The figure object.
    """
    confusions = confusion_analysis.get('top_confusions', [])
    
    if not confusions:
        logger.warning("No confusion data available")
        return None
    
    confusions = confusions[:top_n]
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # Create labels and values
    labels = [f"{c['actual']} → {c['predicted']}" for c in confusions]
    values = [c['confusion_rate'] * 100 for c in confusions]  # Convert to percentage
    
    # Create horizontal bar chart
    y_pos = np.arange(len(labels))
    bars = ax.barh(y_pos, values, color=ColorScheme.SECONDARY, alpha=0.8)
    
    # Add value labels
    for bar, val in zip(bars, values):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
                f'{val:.1f}%', va='center', fontsize=10)
    
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()  # Top confusion at top
    ax.set_xlabel('Confusion Rate (%)', fontsize=12)
    ax.set_title('Top Class Confusions', fontsize=14, fontweight='bold')
    ax.grid(True, axis='x', alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Top confusions plot saved to: {save_path}")
    
    return fig


# ==============================================================================
# ROC CURVE VISUALIZATION
# ==============================================================================

def plot_roc_curves(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    class_names: Optional[List[str]] = None,
    num_classes_to_show: int = 10,
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (10, 8)
) -> plt.Figure:
    """
    Plot ROC curves for multi-class classification.
    
    ROC CURVE INTERPRETATION:
    =========================
    
    - X-axis: False Positive Rate (FPR)
    - Y-axis: True Positive Rate (TPR)
    - Diagonal line: Random classifier
    - Curves above diagonal: Better than random
    - Area under curve (AUC): Overall performance measure
    
    For multi-class:
    - Each class gets its own curve (one-vs-rest)
    - Can also show macro-average and weighted-average
    
    Parameters:
    -----------
    y_true : np.ndarray
        True labels.
    y_pred_proba : np.ndarray
        Predicted probabilities.
    class_names : List[str], optional
        Names for classes.
    num_classes_to_show : int
        Maximum number of classes to plot (for clarity).
    save_path : str, optional
        Path to save figure.
    figsize : Tuple[int, int]
        Figure size.
        
    Returns:
    --------
    plt.Figure
        The figure object.
    """
    from sklearn.metrics import roc_curve, auc
    from sklearn.preprocessing import label_binarize
    
    # Convert labels if needed
    if len(y_true.shape) > 1:
        y_true = np.argmax(y_true, axis=1)
    
    # Binarize for one-vs-rest
    n_classes = y_pred_proba.shape[1]
    y_true_bin = label_binarize(y_true, classes=range(n_classes))
    
    # If binary, expand dimensions
    if y_true_bin.shape[1] == 1:
        y_true_bin = np.hstack([1 - y_true_bin, y_true_bin])
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # Plot diagonal
    ax.plot([0, 1], [0, 1], 'k--', alpha=0.5, label='Random (AUC = 0.5)')
    
    # Get colors
    colors = plt.cm.get_cmap('tab10')(np.linspace(0, 1, min(n_classes, num_classes_to_show)))
    
    # Calculate AUCs and sort by performance
    class_aucs = []
    for i in range(n_classes):
        if len(np.unique(y_true_bin[:, i])) > 1:
            fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_pred_proba[:, i])
            roc_auc = auc(fpr, tpr)
            class_aucs.append((i, roc_auc, fpr, tpr))
    
    # Sort by AUC (descending)
    class_aucs.sort(key=lambda x: x[1], reverse=True)
    
    # Plot top classes
    for idx, (class_idx, roc_auc, fpr, tpr) in enumerate(class_aucs[:num_classes_to_show]):
        if class_names:
            label = f'{class_names[class_idx]} (AUC = {roc_auc:.2f})'
        else:
            label = f'Class {class_idx} (AUC = {roc_auc:.2f})'
        
        ax.plot(fpr, tpr, color=colors[idx], linewidth=2, label=label)
    
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title('ROC Curves (One-vs-Rest)', fontsize=14, fontweight='bold')
    
    # Position legend outside if many classes
    if num_classes_to_show > 5:
        ax.legend(loc='center left', bbox_to_anchor=(1, 0.5), fontsize=9)
    else:
        ax.legend(loc='lower right', fontsize=10)
    
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"ROC curves plot saved to: {save_path}")
    
    return fig


# ==============================================================================
# SAMPLE PREDICTIONS VISUALIZATION
# ==============================================================================

def plot_sample_predictions(
    images: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_pred_proba: np.ndarray,
    class_names: List[str],
    num_samples: int = 16,
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (15, 15)
) -> plt.Figure:
    """
    Visualize sample predictions with images.
    
    Shows:
    - The input image
    - True label (green title if correct, red if wrong)
    - Predicted label and confidence
    
    Useful for:
    - Qualitative assessment of model performance
    - Identifying types of errors
    - Spotting data quality issues
    
    Parameters:
    -----------
    images : np.ndarray
        Input images (already preprocessed).
    y_true : np.ndarray
        True labels.
    y_pred : np.ndarray
        Predicted labels.
    y_pred_proba : np.ndarray
        Prediction probabilities.
    class_names : List[str]
        Class names.
    num_samples : int
        Number of samples to show.
    save_path : str, optional
        Path to save figure.
    figsize : Tuple[int, int]
        Figure size.
        
    Returns:
    --------
    plt.Figure
        The figure object.
    """
    # Determine grid size
    grid_size = int(np.ceil(np.sqrt(num_samples)))
    
    fig, axes = plt.subplots(grid_size, grid_size, figsize=figsize)
    axes = axes.flatten()
    
    for i in range(num_samples):
        if i >= len(images):
            axes[i].axis('off')
            continue
        
        ax = axes[i]
        
        # Get image (handle normalization)
        img = images[i]
        if img.max() <= 1:
            img = (img * 255).astype(np.uint8)
        
        ax.imshow(img)
        
        # Get labels
        true_label = class_names[y_true[i]] if y_true[i] < len(class_names) else str(y_true[i])
        pred_label = class_names[y_pred[i]] if y_pred[i] < len(class_names) else str(y_pred[i])
        confidence = y_pred_proba[i].max() * 100
        
        # Set title color based on correctness
        is_correct = y_true[i] == y_pred[i]
        color = ColorScheme.SUCCESS if is_correct else ColorScheme.ERROR
        
        ax.set_title(f'True: {true_label}\nPred: {pred_label} ({confidence:.1f}%)',
                    fontsize=9, color=color)
        ax.axis('off')
    
    # Hide unused axes
    for i in range(num_samples, len(axes)):
        axes[i].axis('off')
    
    plt.suptitle('Sample Predictions', fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Sample predictions plot saved to: {save_path}")
    
    return fig


# ==============================================================================
# METRICS COMPARISON
# ==============================================================================

def plot_metrics_comparison(
    metrics_dict: Dict[str, Dict[str, float]],
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (12, 6)
) -> plt.Figure:
    """
    Compare metrics across different models or experiments.
    
    Parameters:
    -----------
    metrics_dict : Dict[str, Dict[str, float]]
        Dictionary mapping model name to metrics dict.
        Example: {'VGG16': {'accuracy': 0.9, 'f1': 0.88}, ...}
    save_path : str, optional
        Path to save figure.
    figsize : Tuple[int, int]
        Figure size.
        
    Returns:
    --------
    plt.Figure
        The figure object.
    """
    model_names = list(metrics_dict.keys())
    metric_names = list(metrics_dict[model_names[0]].keys())
    
    x = np.arange(len(metric_names))
    width = 0.8 / len(model_names)
    
    fig, ax = plt.subplots(figsize=figsize)
    
    colors = ColorScheme.COLORBLIND_SAFE
    
    for i, model in enumerate(model_names):
        values = [metrics_dict[model].get(m, 0) for m in metric_names]
        offset = (i - len(model_names)/2 + 0.5) * width
        bars = ax.bar(x + offset, values, width, label=model, 
                     color=colors[i % len(colors)], alpha=0.8)
        
        # Add value labels on bars
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                   f'{val:.2f}', ha='center', va='bottom', fontsize=8)
    
    ax.set_xticks(x)
    ax.set_xticklabels(metric_names, fontsize=11)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Model Comparison', fontsize=14, fontweight='bold')
    ax.legend(loc='best')
    ax.set_ylim(0, 1.1)
    ax.grid(True, axis='y', alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Metrics comparison plot saved to: {save_path}")
    
    return fig


# ==============================================================================
# VISUALIZATION PIPELINE
# ==============================================================================

def create_evaluation_report(
    history: History,
    evaluation_results: Dict[str, Any],
    class_names: List[str],
    output_dir: str = 'results/plots'
) -> None:
    """
    Generate all evaluation visualizations and save to files.
    
    This function creates a comprehensive set of plots:
    1. Training history (loss and accuracy)
    2. Confusion matrix
    3. Top confusions
    4. ROC curves (if available)
    
    Parameters:
    -----------
    history : History
        Training history.
    evaluation_results : Dict
        Results from evaluate_model().
    class_names : List[str]
        Class names.
    output_dir : str
        Directory to save plots.
    """
    os.makedirs(output_dir, exist_ok=True)
    logger.info(f"Generating evaluation report in: {output_dir}")
    
    # 1. Training history
    plot_training_history(
        history,
        save_path=os.path.join(output_dir, 'training_history.png')
    )
    
    # 2. Confusion matrix
    cm = evaluation_results.get('confusion_matrix')
    if cm is not None:
        plot_confusion_matrix(
            cm,
            class_names=class_names,
            save_path=os.path.join(output_dir, 'confusion_matrix.png')
        )
    
    # 3. Top confusions
    cm_analysis = evaluation_results.get('confusion_analysis')
    if cm_analysis:
        plot_top_confusions(
            cm_analysis,
            save_path=os.path.join(output_dir, 'top_confusions.png')
        )
    
    logger.info("Evaluation report generation complete!")
    plt.close('all')  # Clean up memory
