"""
==============================================================================
EVALUATION REPORT GENERATOR
==============================================================================

This module generates comprehensive evaluation reports in various formats.
Reports include all metrics, visualizations, and analysis.

REPORT CONTENTS:
================
1. Model Summary
2. Training Summary
3. Evaluation Metrics
4. Confusion Matrix Analysis
5. Top Confusions
6. Recommendations

References:
-----------
- Markdown Spec: https://daringfireball.net/projects/markdown/
==============================================================================
"""

import os
from datetime import datetime
from typing import Dict, Any, List, Optional

from src.utils.logger import setup_logger

# Initialize logger
logger = setup_logger(__name__)


def generate_markdown_report(
    training_summary: Dict[str, Any],
    evaluation_results: Dict[str, Any],
    class_names: List[str],
    output_path: str,
    model_name: str = 'Unknown',
    include_plots: bool = True,
    plot_dir: str = 'plots'
) -> str:
    """
    Generate a comprehensive Markdown evaluation report.
    
    The report is designed to be:
    - Self-contained and readable
    - Suitable for documentation
    - Convertible to HTML/PDF
    
    Parameters:
    -----------
    training_summary : Dict
        Summary from Trainer.get_training_summary().
    evaluation_results : Dict
        Results from evaluate_model().
    class_names : List[str]
        Class names.
    output_path : str
        Path to save the report.
    model_name : str
        Name of the model.
    include_plots : bool
        Whether to include plot references.
    plot_dir : str
        Directory containing plots (relative to report).
        
    Returns:
    --------
    str
        The generated report content.
    """
    logger.info(f"Generating Markdown report: {output_path}")
    
    # Build report content
    lines = []
    
    # Header
    lines.append(f"# Evaluation Report: {model_name}")
    lines.append(f"\n*Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*\n")
    
    # Table of Contents
    lines.append("## Table of Contents\n")
    lines.append("1. [Model Summary](#model-summary)")
    lines.append("2. [Training Summary](#training-summary)")
    lines.append("3. [Evaluation Metrics](#evaluation-metrics)")
    lines.append("4. [Confusion Matrix Analysis](#confusion-matrix-analysis)")
    lines.append("5. [Recommendations](#recommendations)\n")
    
    # ========================================================================
    # Model Summary
    # ========================================================================
    lines.append("## Model Summary\n")
    lines.append(f"- **Architecture**: {training_summary.get('model', model_name)}")
    lines.append(f"- **Number of Classes**: {len(class_names)}")
    lines.append(f"- **Training Epochs**: {training_summary.get('total_epochs', 'N/A')}")
    lines.append("")
    
    # ========================================================================
    # Training Summary
    # ========================================================================
    lines.append("## Training Summary\n")
    
    lines.append("### Performance Over Training\n")
    
    best_epoch = training_summary.get('best_epoch', 'N/A')
    best_val_loss = training_summary.get('best_val_loss', 0)
    best_val_acc = training_summary.get('best_val_acc', 0)
    
    lines.append(f"- **Best Epoch**: {best_epoch}")
    lines.append(f"- **Best Validation Loss**: {best_val_loss:.4f}")
    lines.append(f"- **Best Validation Accuracy**: {best_val_acc:.4f} ({best_val_acc*100:.2f}%)")
    lines.append("")
    
    lines.append("### Final Metrics\n")
    lines.append("| Metric | Training | Validation |")
    lines.append("|--------|----------|------------|")
    
    final_train_loss = training_summary.get('final_train_loss', 0)
    final_val_loss = training_summary.get('final_val_loss', 0)
    final_train_acc = training_summary.get('final_train_acc', 0)
    final_val_acc = training_summary.get('final_val_acc', 0)
    
    lines.append(f"| Loss | {final_train_loss:.4f} | {final_val_loss:.4f} |")
    lines.append(f"| Accuracy | {final_train_acc:.4f} | {final_val_acc:.4f} |")
    lines.append("")
    
    # Generalization gap analysis
    gap = final_val_loss - final_train_loss
    lines.append("### Generalization Analysis\n")
    lines.append(f"- **Generalization Gap (Loss)**: {gap:+.4f}")
    
    if gap > 0.1:
        lines.append("- ⚠️ **Warning**: Large gap indicates potential overfitting")
    elif gap < 0:
        lines.append("- ✓ Model generalizes well (validation loss ≤ training loss)")
    else:
        lines.append("- ✓ Good generalization (small gap)")
    lines.append("")
    
    if include_plots:
        lines.append("### Training Curves\n")
        lines.append(f"![Training History]({plot_dir}/training_history.png)\n")
    
    # ========================================================================
    # Evaluation Metrics
    # ========================================================================
    lines.append("## Evaluation Metrics\n")
    
    # Basic metrics
    basic = evaluation_results.get('basic', {})
    lines.append("### Basic Metrics\n")
    lines.append("| Metric | Value |")
    lines.append("|--------|-------|")
    
    for metric, value in basic.items():
        lines.append(f"| {metric.replace('_', ' ').title()} | {value:.4f} |")
    lines.append("")
    
    # Top-K accuracy
    top_k = evaluation_results.get('top_k', {})
    if top_k:
        lines.append("### Top-K Accuracy\n")
        lines.append("| K | Accuracy |")
        lines.append("|---|----------|")
        for k, acc in top_k.items():
            k_val = k.split('_')[1]
            lines.append(f"| {k_val} | {acc:.4f} ({acc*100:.2f}%) |")
        lines.append("")
    
    # Advanced metrics
    advanced = evaluation_results.get('advanced', {})
    if advanced:
        lines.append("### Advanced Metrics\n")
        lines.append("| Metric | Value | Interpretation |")
        lines.append("|--------|-------|----------------|")
        
        for metric, value in advanced.items():
            interp = _interpret_metric(metric, value)
            lines.append(f"| {metric.replace('_', ' ').title()} | {value:.4f} | {interp} |")
        lines.append("")
    
    # ROC-AUC
    roc_auc = evaluation_results.get('roc_auc', {})
    if roc_auc and 'weighted_auc' in roc_auc:
        lines.append("### ROC-AUC\n")
        lines.append(f"- **Weighted AUC**: {roc_auc['weighted_auc']:.4f}")
        lines.append(f"- **Macro AUC**: {roc_auc.get('macro_auc', 'N/A'):.4f}")
        lines.append("")
    
    # ========================================================================
    # Confusion Matrix Analysis
    # ========================================================================
    lines.append("## Confusion Matrix Analysis\n")
    
    cm_analysis = evaluation_results.get('confusion_analysis', {})
    
    if cm_analysis:
        mean_acc = cm_analysis.get('mean_per_class_accuracy', 0)
        std_acc = cm_analysis.get('std_per_class_accuracy', 0)
        
        lines.append(f"- **Mean Per-Class Accuracy**: {mean_acc:.4f} ± {std_acc:.4f}")
        lines.append("")
        
        # Top confusions
        top_conf = cm_analysis.get('top_confusions', [])
        if top_conf:
            lines.append("### Most Common Confusions\n")
            lines.append("| True Class | Predicted As | Confusion Rate |")
            lines.append("|------------|--------------|----------------|")
            
            for conf in top_conf[:10]:
                rate = conf['confusion_rate'] * 100
                lines.append(f"| {conf['actual']} | {conf['predicted']} | {rate:.2f}% |")
            lines.append("")
        
        # Hardest/easiest classes
        if 'hardest_classes' in cm_analysis:
            lines.append("### Class Difficulty\n")
            lines.append(f"**Hardest classes**: {', '.join(cm_analysis['hardest_classes'][:5])}\n")
            lines.append(f"**Easiest classes**: {', '.join(cm_analysis['easiest_classes'][:5])}\n")
    
    if include_plots:
        lines.append("### Confusion Matrix\n")
        lines.append(f"![Confusion Matrix]({plot_dir}/confusion_matrix.png)\n")
        lines.append("### Top Confusions\n")
        lines.append(f"![Top Confusions]({plot_dir}/top_confusions.png)\n")
    
    # ========================================================================
    # Classification Report
    # ========================================================================
    report = evaluation_results.get('classification_report', '')
    if report:
        lines.append("## Detailed Classification Report\n")
        lines.append("```")
        lines.append(report)
        lines.append("```\n")
    
    # ========================================================================
    # Recommendations
    # ========================================================================
    lines.append("## Recommendations\n")
    
    recommendations = _generate_recommendations(training_summary, evaluation_results)
    for i, rec in enumerate(recommendations, 1):
        lines.append(f"{i}. {rec}")
    lines.append("")
    
    # Footer
    lines.append("---")
    lines.append("*Report generated automatically by Fruit Classification System*")
    
    # Join and write
    content = '\n'.join(lines)
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(content)
    
    logger.info(f"Report saved to: {output_path}")
    
    return content


def _interpret_metric(metric: str, value: float) -> str:
    """
    Provide interpretation for advanced metrics.
    """
    if metric == 'cohens_kappa':
        if value < 0:
            return "Poor (worse than chance)"
        elif value < 0.2:
            return "Slight agreement"
        elif value < 0.4:
            return "Fair agreement"
        elif value < 0.6:
            return "Moderate agreement"
        elif value < 0.8:
            return "Substantial agreement"
        else:
            return "Almost perfect agreement"
    
    elif metric == 'mcc':
        if value < 0:
            return "Poor (worse than random)"
        elif value < 0.3:
            return "Weak"
        elif value < 0.7:
            return "Moderate"
        else:
            return "Strong"
    
    elif metric == 'balanced_accuracy':
        if value < 0.5:
            return "Poor"
        elif value < 0.7:
            return "Fair"
        elif value < 0.9:
            return "Good"
        else:
            return "Excellent"
    
    return ""


def _generate_recommendations(
    training_summary: Dict[str, Any],
    evaluation_results: Dict[str, Any]
) -> List[str]:
    """
    Generate actionable recommendations based on results.
    """
    recommendations = []
    
    # Check for overfitting
    train_loss = training_summary.get('final_train_loss', 0)
    val_loss = training_summary.get('final_val_loss', 0)
    gap = val_loss - train_loss
    
    if gap > 0.1:
        recommendations.append(
            "**Address overfitting**: Consider increasing dropout, adding regularization, "
            "using more data augmentation, or early stopping with more patience."
        )
    
    # Check accuracy
    val_acc = training_summary.get('best_val_acc', 0)
    
    if val_acc < 0.7:
        recommendations.append(
            "**Improve accuracy**: Consider using a more powerful architecture (ResNet50, EfficientNet), "
            "training for more epochs, or collecting more training data."
        )
    
    # Check confusion analysis
    cm_analysis = evaluation_results.get('confusion_analysis', {})
    std_acc = cm_analysis.get('std_per_class_accuracy', 0)
    
    if std_acc > 0.2:
        recommendations.append(
            "**Address class imbalance**: High variance in per-class accuracy suggests class imbalance. "
            "Consider using class weights, oversampling, or focal loss."
        )
    
    # Check top confusions
    top_conf = cm_analysis.get('top_confusions', [])
    if top_conf and top_conf[0]['confusion_rate'] > 0.2:
        conf = top_conf[0]
        recommendations.append(
            f"**Investigate class confusion**: {conf['actual']} is often confused with {conf['predicted']} "
            f"({conf['confusion_rate']*100:.1f}%). Consider combining classes or collecting more distinctive samples."
        )
    
    # Fine-tuning recommendation
    if 'fine_tune_best_val_acc' not in training_summary:
        recommendations.append(
            "**Consider fine-tuning**: If using transfer learning with frozen base, "
            "try unfreezing top layers and training with a low learning rate (1e-5)."
        )
    
    if not recommendations:
        recommendations.append(
            "**Good job!** The model appears to be performing well. "
            "Consider ensemble methods or test-time augmentation for further improvement."
        )
    
    return recommendations
