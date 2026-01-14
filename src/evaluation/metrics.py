"""
==============================================================================
EVALUATION METRICS FOR IMAGE CLASSIFICATION
==============================================================================

This module provides comprehensive metrics for evaluating classification models,
with mathematical definitions and interpretations.

METRICS OVERVIEW:
=================

1. BASIC METRICS
   - Accuracy, Precision, Recall, F1 Score

2. CONFUSION MATRIX ANALYSIS
   - Per-class performance
   - Common confusion patterns

3. ADVANCED METRICS
   - Top-K Accuracy
   - ROC-AUC (multi-class)
   - Cohen's Kappa
   - Matthews Correlation Coefficient

CONFUSION MATRIX TERMINOLOGY:
=============================
For each class, we can classify predictions as:

                    Predicted
                    Pos     Neg
        Actual Pos  TP      FN
               Neg  FP      TN

TRUE POSITIVE (TP):  Correctly predicted positive
TRUE NEGATIVE (TN):  Correctly predicted negative
FALSE POSITIVE (FP): Incorrectly predicted positive (Type I error)
FALSE NEGATIVE (FN): Incorrectly predicted negative (Type II error)

METRIC TRADE-OFFS:
==================
Most metrics involve trade-offs:

- Precision vs Recall: Increasing one typically decreases the other
- Sensitivity vs Specificity: Same trade-off
- False Positive Rate vs False Negative Rate

The right balance depends on the application:
- Medical diagnosis: High recall (don't miss sick patients)
- Spam detection: High precision (don't lose important emails)

References:
-----------
- Manning et al. (2008): Introduction to Information Retrieval - Ch. 8
- Sokolova & Lapalme (2009): A systematic analysis of performance measures
==============================================================================
"""

import numpy as np
from typing import Tuple, List, Dict, Any, Optional
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    top_k_accuracy_score,
    roc_auc_score,
    roc_curve,
    cohen_kappa_score,
    matthews_corrcoef,
    balanced_accuracy_score
)

from src.utils.logger import setup_logger

# Initialize logger
logger = setup_logger(__name__)


# ==============================================================================
# BASIC METRICS
# ==============================================================================

def compute_basic_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    average: str = 'weighted'
) -> Dict[str, float]:
    """
    Compute basic classification metrics.
    
    METRICS EXPLAINED:
    ==================
    
    1. ACCURACY
    -----------
    The simplest metric: proportion of correct predictions.
    
        Accuracy = (TP + TN) / (TP + TN + FP + FN)
                 = correct / total
    
    Pros: Intuitive, easy to understand
    Cons: Misleading with imbalanced classes
    
    Example: 99% accuracy on 99% majority class is useless!
    
    2. PRECISION (Positive Predictive Value)
    ----------------------------------------
    Of all positive predictions, how many are correct?
    
        Precision = TP / (TP + FP)
    
    Use when: False positives are costly
    Example: Email spam detection (don't want to lose real emails)
    
    3. RECALL (Sensitivity, True Positive Rate)
    -------------------------------------------
    Of all actual positives, how many did we find?
    
        Recall = TP / (TP + FN)
    
    Use when: False negatives are costly
    Example: Cancer screening (don't want to miss cancer patients)
    
    4. F1 SCORE
    -----------
    Harmonic mean of precision and recall.
    
        F1 = 2 × (Precision × Recall) / (Precision + Recall)
    
    Why harmonic mean? It punishes extreme values.
    - If Precision=1.0, Recall=0.01: F1 ≈ 0.02
    - Arithmetic mean would give 0.505 (misleading!)
    
    MULTI-CLASS AVERAGING:
    ----------------------
    
    'macro': Compute metric for each class, then average equally.
             Treats all classes as equally important.
             
    'weighted': Weight by class frequency (support).
                Accounts for class imbalance.
                
    'micro': Aggregate TP, FP, FN across classes, then compute.
             For balanced datasets, equals accuracy.
    
    Parameters:
    -----------
    y_true : np.ndarray
        True class labels (integers or one-hot).
    y_pred : np.ndarray
        Predicted class labels or probabilities.
    average : str
        Averaging method: 'macro', 'weighted', or 'micro'.
        
    Returns:
    --------
    Dict[str, float]
        Dictionary with accuracy, precision, recall, f1 scores.
    """
    # Convert one-hot to class indices if needed
    if len(y_true.shape) > 1 and y_true.shape[1] > 1:
        y_true = np.argmax(y_true, axis=1)
    if len(y_pred.shape) > 1 and y_pred.shape[1] > 1:
        y_pred_classes = np.argmax(y_pred, axis=1)
    else:
        y_pred_classes = y_pred
    
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred_classes),
        'balanced_accuracy': balanced_accuracy_score(y_true, y_pred_classes),
        'precision': precision_score(y_true, y_pred_classes, average=average, zero_division=0),
        'recall': recall_score(y_true, y_pred_classes, average=average, zero_division=0),
        'f1': f1_score(y_true, y_pred_classes, average=average, zero_division=0)
    }
    
    logger.info("Basic Metrics Computed:")
    for metric, value in metrics.items():
        logger.info(f"  {metric}: {value:.4f}")
    
    return metrics


# ==============================================================================
# TOP-K ACCURACY
# ==============================================================================

def compute_top_k_accuracy(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    k_values: List[int] = [3, 5]
) -> Dict[str, float]:
    """
    Compute Top-K accuracy for various K values.
    
    TOP-K ACCURACY EXPLAINED:
    =========================
    
    A prediction is correct if the true class is among the top K predictions.
    
    Why use Top-K?
    - When classes are similar (e.g., different apple varieties)
    - When top prediction is wrong but model was "close"
    - Standard ImageNet evaluation uses Top-5
    
    Example:
    --------
    True class: 'Fuji Apple' (index 5)
    Top 5 predictions: [3: Gala, 5: Fuji, 2: Honeycrisp, 7: Granny, 1: Red]
    
    Top-1: Wrong (Gala ≠ Fuji)
    Top-3: Correct (Fuji is in top 3)
    Top-5: Correct (Fuji is in top 5)
    
    Mathematical Definition:
    -----------------------
    Top-K Accuracy = (1/N) × Σᵢ 1[y_true_i ∈ TopK(ŷᵢ)]
    
    Where 1[condition] is 1 if condition is true, 0 otherwise.
    
    Parameters:
    -----------
    y_true : np.ndarray
        True class labels (integers).
    y_pred_proba : np.ndarray
        Predicted probabilities for each class.
    k_values : List[int]
        List of K values to compute.
        
    Returns:
    --------
    Dict[str, float]
        Dictionary mapping k to top-k accuracy.
    """
    # Convert one-hot to indices if needed
    if len(y_true.shape) > 1:
        y_true = np.argmax(y_true, axis=1)
    
    results = {}
    
    for k in k_values:
        # Ensure k doesn't exceed number of classes
        k = min(k, y_pred_proba.shape[1])
        
        acc = top_k_accuracy_score(y_true, y_pred_proba, k=k)
        results[f'top_{k}_accuracy'] = acc
        
        logger.info(f"Top-{k} Accuracy: {acc:.4f}")
    
    return results


# ==============================================================================
# CONFUSION MATRIX ANALYSIS
# ==============================================================================

def compute_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Optional[List[str]] = None,
    normalize: str = None
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Compute and analyze confusion matrix.
    
    CONFUSION MATRIX EXPLAINED:
    ===========================
    
    An NxN matrix where:
    - Rows represent actual classes
    - Columns represent predicted classes
    - Cell (i, j) = number of class i samples predicted as class j
    
    Reading the matrix:
    - Diagonal: Correct predictions
    - Off-diagonal: Errors
    - Row i: How samples of class i were predicted
    - Column j: What was predicted as class j
    
    NORMALIZATION OPTIONS:
    ----------------------
    
    None: Raw counts
        - Useful for seeing absolute numbers
        
    'true': Divide by row sums (actual class totals)
        - Shows: Of class X samples, what fraction went where?
        - Useful for: Seeing per-class accuracy
        
    'pred': Divide by column sums (predicted class totals)
        - Shows: Of predictions for X, what fraction were correct?
        - Useful for: Seeing precision per class
        
    'all': Divide by total samples
        - Shows: What fraction of all data falls in each cell?
        - Useful for: Overall distribution view
    
    DERIVED INSIGHTS:
    -----------------
    From the confusion matrix, we can identify:
    
    1. MOST CONFUSED PAIRS
       Large off-diagonal values indicate class pairs that are often confused.
       
    2. SYSTEMATIC BIASES
       If one class often appears in predictions (column sum is high),
       the model may be biased toward that class.
       
    3. HARDEST CLASSES
       Low diagonal values indicate classes that are hard to classify.
    
    Parameters:
    -----------
    y_true : np.ndarray
        True class labels.
    y_pred : np.ndarray
        Predicted class labels.
    class_names : List[str], optional
        Names for each class.
    normalize : str, optional
        Normalization mode: 'true', 'pred', 'all', or None.
        
    Returns:
    --------
    Tuple[np.ndarray, Dict[str, Any]]
        Confusion matrix and analysis dictionary.
    """
    # Convert if needed
    if len(y_true.shape) > 1:
        y_true = np.argmax(y_true, axis=1)
    if len(y_pred.shape) > 1:
        y_pred = np.argmax(y_pred, axis=1)
    
    # Compute confusion matrix
    cm = confusion_matrix(y_true, y_pred, normalize=normalize)
    
    # Analyze the confusion matrix
    analysis = {}
    
    # Per-class accuracy (diagonal values when normalized by 'true')
    cm_normalized = confusion_matrix(y_true, y_pred, normalize='true')
    per_class_accuracy = np.diag(cm_normalized)
    
    analysis['per_class_accuracy'] = per_class_accuracy
    analysis['mean_per_class_accuracy'] = np.mean(per_class_accuracy)
    analysis['std_per_class_accuracy'] = np.std(per_class_accuracy)
    
    # Find most confused pairs
    cm_no_diag = cm_normalized.copy()
    np.fill_diagonal(cm_no_diag, 0)  # Ignore diagonal
    
    # Get indices of max off-diagonal values
    top_confusions = []
    for _ in range(min(5, len(cm_no_diag)**2)):
        if cm_no_diag.max() == 0:
            break
        idx = np.unravel_index(cm_no_diag.argmax(), cm_no_diag.shape)
        confusion_rate = cm_no_diag[idx]
        
        actual_class = idx[0]
        predicted_class = idx[1]
        
        if class_names:
            actual = class_names[actual_class]
            predicted = class_names[predicted_class]
        else:
            actual = str(actual_class)
            predicted = str(predicted_class)
        
        top_confusions.append({
            'actual': actual,
            'predicted': predicted,
            'confusion_rate': confusion_rate
        })
        
        cm_no_diag[idx] = 0  # Zero out to find next
    
    analysis['top_confusions'] = top_confusions
    
    # Find hardest and easiest classes
    if class_names:
        sorted_by_acc = np.argsort(per_class_accuracy)
        analysis['hardest_classes'] = [class_names[i] for i in sorted_by_acc[:5]]
        analysis['easiest_classes'] = [class_names[i] for i in sorted_by_acc[-5:][::-1]]
    
    # Log key insights
    logger.info("Confusion Matrix Analysis:")
    logger.info(f"  Mean per-class accuracy: {analysis['mean_per_class_accuracy']:.4f}")
    logger.info(f"  Std per-class accuracy: {analysis['std_per_class_accuracy']:.4f}")
    
    if top_confusions:
        logger.info("  Top confusions:")
        for conf in top_confusions[:3]:
            logger.info(f"    {conf['actual']} → {conf['predicted']}: {conf['confusion_rate']:.2%}")
    
    return cm, analysis


# ==============================================================================
# ROC-AUC ANALYSIS
# ==============================================================================

def compute_roc_auc(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    multi_class: str = 'ovr'
) -> Dict[str, Any]:
    """
    Compute ROC-AUC score and curves.
    
    ROC-AUC EXPLAINED:
    ==================
    
    ROC = Receiver Operating Characteristic
    AUC = Area Under the Curve
    
    ROC CURVE:
    ----------
    Plots True Positive Rate (TPR) vs False Positive Rate (FPR)
    at various classification thresholds.
    
        TPR (Sensitivity) = TP / (TP + FN) = "How many positives we catch"
        FPR = FP / (FP + TN) = "How many negatives we misclassify"
    
    As we lower the decision threshold:
    - TPR increases (we catch more positives)
    - FPR also increases (we also catch more negatives)
    
    The curve shows this trade-off.
    
    AUC INTERPRETATION:
    -------------------
    AUC = Probability that a randomly chosen positive sample
          is ranked higher than a randomly chosen negative sample.
    
    Values:
    - 1.0: Perfect classifier
    - 0.5: Random guessing (diagonal line)
    - < 0.5: Worse than random (invert predictions!)
    
    Typical ranges:
    - 0.9-1.0: Excellent
    - 0.8-0.9: Good
    - 0.7-0.8: Fair
    - 0.6-0.7: Poor
    - 0.5-0.6: Fail
    
    MULTI-CLASS EXTENSION:
    ----------------------
    
    'ovr' (One-vs-Rest):
        - Compute ROC for each class vs all others
        - Average the AUCs
        
    'ovo' (One-vs-One):
        - Compute ROC for each pair of classes
        - Average the AUCs
    
    Parameters:
    -----------
    y_true : np.ndarray
        True class labels (integers or one-hot).
    y_pred_proba : np.ndarray
        Predicted probabilities for each class.
    multi_class : str
        Multi-class strategy: 'ovr' or 'ovo'.
        
    Returns:
    --------
    Dict[str, Any]
        Dictionary with AUC scores and per-class data.
    """
    # Convert one-hot to indices if needed
    if len(y_true.shape) > 1:
        y_true_indices = np.argmax(y_true, axis=1)
    else:
        y_true_indices = y_true
    
    result = {}
    
    try:
        # Overall multi-class AUC
        auc_score = roc_auc_score(
            y_true_indices, 
            y_pred_proba, 
            multi_class=multi_class,
            average='weighted'
        )
        result['weighted_auc'] = auc_score
        
        # Macro average
        macro_auc = roc_auc_score(
            y_true_indices,
            y_pred_proba,
            multi_class=multi_class,
            average='macro'
        )
        result['macro_auc'] = macro_auc
        
        logger.info(f"ROC-AUC (weighted): {auc_score:.4f}")
        logger.info(f"ROC-AUC (macro): {macro_auc:.4f}")
        
        # Per-class AUC (one-vs-rest)
        num_classes = y_pred_proba.shape[1]
        per_class_auc = []
        
        for i in range(num_classes):
            # Binary labels: 1 if class i, 0 otherwise
            y_binary = (y_true_indices == i).astype(int)
            
            if len(np.unique(y_binary)) > 1:  # Need both classes
                try:
                    class_auc = roc_auc_score(y_binary, y_pred_proba[:, i])
                    per_class_auc.append(class_auc)
                except:
                    per_class_auc.append(np.nan)
            else:
                per_class_auc.append(np.nan)
        
        result['per_class_auc'] = per_class_auc
        
    except Exception as e:
        logger.warning(f"Could not compute ROC-AUC: {e}")
        result['error'] = str(e)
    
    return result


# ==============================================================================
# ADVANCED METRICS
# ==============================================================================

def compute_advanced_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray
) -> Dict[str, float]:
    """
    Compute advanced classification metrics.
    
    ADVANCED METRICS EXPLAINED:
    ===========================
    
    1. COHEN'S KAPPA
    ----------------
    Measures agreement between predictions and truth, accounting for chance.
    
        κ = (p_o - p_e) / (1 - p_e)
    
    Where:
        p_o = Observed agreement (accuracy)
        p_e = Expected agreement by chance
    
    Interpretation:
    - κ < 0: Less than chance agreement (very bad)
    - κ = 0: Chance level agreement
    - 0 < κ < 0.2: Slight agreement
    - 0.2 < κ < 0.4: Fair agreement
    - 0.4 < κ < 0.6: Moderate agreement
    - 0.6 < κ < 0.8: Substantial agreement
    - 0.8 < κ ≤ 1: Almost perfect agreement
    
    Why use Kappa?
    - Accuracy can be high just from class imbalance
    - Kappa adjusts for this by comparing to chance
    
    2. MATTHEWS CORRELATION COEFFICIENT (MCC)
    -----------------------------------------
    Correlation coefficient between observed and predicted.
    
    For binary classification:
        MCC = (TP×TN - FP×FN) / √((TP+FP)(TP+FN)(TN+FP)(TN+FN))
    
    Properties:
    - Range: [-1, 1]
    - +1: Perfect prediction
    - 0: Random prediction
    - -1: Total disagreement
    
    Why use MCC?
    - Balanced measure even with imbalanced data
    - Uses all four values in confusion matrix
    - Only gives high score when all four are good
    
    3. BALANCED ACCURACY
    --------------------
    Average of recall for each class.
    
        Balanced Accuracy = (1/C) × Σᵢ Recall_i
    
    Equal to accuracy when classes are balanced.
    More sensible for imbalanced datasets.
    
    Parameters:
    -----------
    y_true : np.ndarray
        True class labels.
    y_pred : np.ndarray
        Predicted class labels.
        
    Returns:
    --------
    Dict[str, float]
        Dictionary with advanced metrics.
    """
    # Convert if needed
    if len(y_true.shape) > 1:
        y_true = np.argmax(y_true, axis=1)
    if len(y_pred.shape) > 1:
        y_pred = np.argmax(y_pred, axis=1)
    
    metrics = {}
    
    # Cohen's Kappa
    kappa = cohen_kappa_score(y_true, y_pred)
    metrics['cohens_kappa'] = kappa
    
    # Matthews Correlation Coefficient
    # Note: sklearn's implementation works for multi-class
    mcc = matthews_corrcoef(y_true, y_pred)
    metrics['mcc'] = mcc
    
    # Balanced Accuracy
    balanced_acc = balanced_accuracy_score(y_true, y_pred)
    metrics['balanced_accuracy'] = balanced_acc
    
    logger.info("Advanced Metrics:")
    logger.info(f"  Cohen's Kappa: {kappa:.4f}")
    logger.info(f"  Matthews Correlation Coefficient: {mcc:.4f}")
    logger.info(f"  Balanced Accuracy: {balanced_acc:.4f}")
    
    return metrics


# ==============================================================================
# COMPLETE EVALUATION
# ==============================================================================

def evaluate_model(
    model,
    test_data,
    class_names: Optional[List[str]] = None,
    top_k_values: List[int] = [3, 5]
) -> Dict[str, Any]:
    """
    Perform complete model evaluation.
    
    This function runs all evaluation metrics and compiles a comprehensive
    report of model performance.
    
    Parameters:
    -----------
    model : Model
        Trained Keras model.
    test_data : DirectoryIterator or similar
        Test data generator.
    class_names : List[str], optional
        Names of classes.
    top_k_values : List[int]
        K values for top-K accuracy.
        
    Returns:
    --------
    Dict[str, Any]
        Comprehensive evaluation results.
    """
    logger.info("=" * 60)
    logger.info("MODEL EVALUATION")
    logger.info("=" * 60)
    
    # Get predictions
    logger.info("Generating predictions...")
    
    test_data.reset()  # Ensure we start from beginning
    y_pred_proba = model.predict(test_data, verbose=1)
    y_pred = np.argmax(y_pred_proba, axis=1)
    
    # Get true labels
    y_true = test_data.classes
    y_true = y_true[:len(y_pred)]  # Match lengths
    
    # Compile all metrics
    results = {}
    
    # Basic metrics
    results['basic'] = compute_basic_metrics(y_true, y_pred)
    
    # Top-K accuracy
    results['top_k'] = compute_top_k_accuracy(y_true, y_pred_proba, top_k_values)
    
    # Confusion matrix
    cm, cm_analysis = compute_confusion_matrix(y_true, y_pred, class_names)
    results['confusion_matrix'] = cm
    results['confusion_analysis'] = cm_analysis
    
    # ROC-AUC
    results['roc_auc'] = compute_roc_auc(y_true, y_pred_proba)
    
    # Advanced metrics
    results['advanced'] = compute_advanced_metrics(y_true, y_pred)
    
    # Classification report (as string for display)
    report = classification_report(
        y_true, y_pred, 
        target_names=class_names if class_names else None,
        zero_division=0
    )
    results['classification_report'] = report
    
    logger.info("\nClassification Report:")
    logger.info(report)
    
    return results
