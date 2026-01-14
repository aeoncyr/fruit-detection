#!/usr/bin/env python3
"""
==============================================================================
FRUIT CLASSIFICATION - EVALUATION SCRIPT
==============================================================================

This script provides a command-line interface for evaluating trained models
on test/validation datasets.

USAGE EXAMPLES:
===============

Basic evaluation:
    python evaluate.py --model checkpoints/best_model.h5

Evaluate on specific dataset:
    python evaluate.py --model model.h5 --data dataset/test1

Generate comprehensive report:
    python evaluate.py --model model.h5 --report

Save plots only:
    python evaluate.py --model model.h5 --save-plots

COMMAND LINE ARGUMENTS:
=======================
See --help for full list of arguments.
==============================================================================
"""

import argparse
import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from src.utils.config_loader import load_config
from src.utils.logger import setup_logger
from src.data.data_loader import load_class_names
from src.evaluation.metrics import evaluate_model
from src.evaluation.reporter import generate_markdown_report
from src.visualization.plots import (
    plot_confusion_matrix,
    plot_top_confusions,
    plot_roc_curves
)


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description='Evaluate a trained fruit classification model',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    # Model and data
    parser.add_argument(
        '--model', '-m',
        type=str,
        required=True,
        help='Path to trained model file (.h5)'
    )
    parser.add_argument(
        '--data', '-d',
        type=str,
        help='Path to evaluation dataset directory (default: from config)'
    )
    parser.add_argument(
        '--classes',
        type=str,
        help='Path to class names file (default: from config)'
    )
    parser.add_argument(
        '--config', '-c',
        type=str,
        default='config/config.yaml',
        help='Path to configuration file'
    )
    
    # Output
    parser.add_argument(
        '--output-dir', '-o',
        type=str,
        default='results/evaluation',
        help='Directory for output files'
    )
    parser.add_argument(
        '--report',
        action='store_true',
        help='Generate comprehensive Markdown report'
    )
    parser.add_argument(
        '--save-plots',
        action='store_true',
        help='Save evaluation plots'
    )
    
    # Evaluation options
    parser.add_argument(
        '--batch-size',
        type=int,
        default=32,
        help='Batch size for evaluation'
    )
    parser.add_argument(
        '--top-k',
        type=int,
        nargs='+',
        default=[3, 5],
        help='K values for top-K accuracy (default: 3 5)'
    )
    
    return parser.parse_args()


def main():
    """Main evaluation entry point."""
    args = parse_args()
    logger = setup_logger('evaluate')
    
    logger.info("=" * 60)
    logger.info("FRUIT CLASSIFICATION - EVALUATION")
    logger.info("=" * 60)
    
    # Load configuration
    config = load_config(args.config)
    
    # Check model exists
    if not os.path.exists(args.model):
        logger.error(f"Model not found: {args.model}")
        return 1
    
    # Setup paths
    data_dir = args.data if args.data else config.data.val_dir
    classes_file = args.classes if args.classes else config.data.class_names_file
    
    logger.info(f"Model: {args.model}")
    logger.info(f"Data: {data_dir}")
    logger.info(f"Classes: {classes_file}")
    
    # Load model
    logger.info("Loading model...")
    model = tf.keras.models.load_model(args.model)
    
    # Load class names
    class_names = load_class_names(classes_file)
    logger.info(f"Loaded {len(class_names)} classes")
    
    # Create data generator
    datagen = ImageDataGenerator(rescale=1./255)
    
    data_flow = datagen.flow_from_directory(
        data_dir,
        target_size=(config.data.img_height, config.data.img_width),
        batch_size=args.batch_size,
        class_mode='categorical',
        shuffle=False
    )
    
    logger.info(f"Loaded {data_flow.samples} samples")
    
    # Run evaluation
    logger.info("\nRunning evaluation...")
    results = evaluate_model(
        model,
        data_flow,
        class_names,
        top_k_values=args.top_k
    )
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Save plots
    if args.save_plots:
        plots_dir = os.path.join(args.output_dir, 'plots')
        os.makedirs(plots_dir, exist_ok=True)
        
        logger.info("\nSaving plots...")
        
        # Confusion matrix
        cm = results.get('confusion_matrix')
        if cm is not None:
            plot_confusion_matrix(
                cm,
                class_names=class_names,
                save_path=os.path.join(plots_dir, 'confusion_matrix.png')
            )
        
        # Top confusions
        cm_analysis = results.get('confusion_analysis')
        if cm_analysis:
            plot_top_confusions(
                cm_analysis,
                save_path=os.path.join(plots_dir, 'top_confusions.png')
            )
    
    # Generate report
    if args.report:
        logger.info("\nGenerating report...")
        
        # Create dummy training summary for report
        basic = results.get('basic', {})
        training_summary = {
            'model': os.path.basename(args.model),
            'total_epochs': 'N/A',
            'best_epoch': 'N/A',
            'best_val_loss': 'N/A',
            'best_val_acc': basic.get('accuracy', 0),
            'final_train_loss': 'N/A',
            'final_train_acc': 'N/A',
            'final_val_loss': 'N/A',
            'final_val_acc': basic.get('accuracy', 0)
        }
        
        report_path = os.path.join(args.output_dir, 'evaluation_report.md')
        generate_markdown_report(
            training_summary=training_summary,
            evaluation_results=results,
            class_names=class_names,
            output_path=report_path,
            model_name=os.path.basename(args.model),
            include_plots=args.save_plots,
            plot_dir='plots'
        )
    
    # Print summary
    logger.info("\n" + "=" * 60)
    logger.info("EVALUATION SUMMARY")
    logger.info("=" * 60)
    
    basic = results.get('basic', {})
    for metric, value in basic.items():
        logger.info(f"{metric}: {value:.4f}")
    
    top_k = results.get('top_k', {})
    for k, acc in top_k.items():
        logger.info(f"{k}: {acc:.4f}")
    
    logger.info(f"\nResults saved to: {args.output_dir}")
    
    return 0


if __name__ == '__main__':
    sys.exit(main())
