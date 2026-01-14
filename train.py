#!/usr/bin/env python3
"""
==============================================================================
FRUIT CLASSIFICATION - TRAINING SCRIPT
==============================================================================

This script provides a command-line interface for training fruit classification
models with comprehensive options for configuration and experimentation.

USAGE EXAMPLES:
===============

Basic training with defaults:
    python train.py

Use specific model:
    python train.py --model ResNet50

Override training parameters:
    python train.py --model EfficientNetB0 --epochs 50 --lr 0.0001

Use custom config file:
    python train.py --config config/my_config.yaml

Dry run (build model only, no training):
    python train.py --dry-run

Enable fine-tuning:
    python train.py --model VGG16 --fine-tune

COMMAND LINE ARGUMENTS:
=======================
See --help for full list of arguments.

SCIENTIFIC NOTES:
=================
- Use --seed for reproducibility across experiments
- Use --dry-run to verify configuration before long training
- Learning rate is the most important hyperparameter to tune
- Start with frozen base (default), then try fine-tuning
==============================================================================
"""

import argparse
import os
import sys
from datetime import datetime

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.utils.config_loader import load_config, merge_config_with_args, save_config
from src.utils.logger import setup_logger
from src.training.trainer import Trainer
from src.visualization.plots import plot_training_history, create_evaluation_report
from src.evaluation.metrics import evaluate_model
from src.evaluation.reporter import generate_markdown_report


def parse_args():
    """
    Parse command-line arguments.
    
    Argument Structure:
    -------------------
    Arguments are organized into groups:
    1. Configuration: Config file path
    2. Model: Architecture selection
    3. Training: Hyperparameters
    4. Data: Data-related options
    5. Output: Where to save results
    """
    parser = argparse.ArgumentParser(
        description='Train a fruit classification model',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --model VGG16 --epochs 20
  %(prog)s --config config/config.yaml --model ResNet50
  %(prog)s --model EfficientNetB0 --fine-tune --lr 0.00001
        """
    )
    
    # Configuration
    parser.add_argument(
        '--config', '-c',
        type=str,
        default='config/config.yaml',
        help='Path to configuration YAML file (default: config/config.yaml)'
    )
    
    # Model arguments
    model_group = parser.add_argument_group('Model Options')
    model_group.add_argument(
        '--model', '-m',
        type=str,
        choices=['CustomCNN', 'VGG16', 'ResNet50', 'EfficientNetB0', 'MobileNetV2'],
        help='Model architecture to use (overrides config)'
    )
    model_group.add_argument(
        '--pretrained',
        action='store_true',
        default=None,
        help='Use pretrained weights (default: from config)'
    )
    model_group.add_argument(
        '--no-freeze',
        action='store_true',
        help='Do not freeze base model layers'
    )
    model_group.add_argument(
        '--fine-tune',
        action='store_true',
        help='Enable fine-tuning after initial training'
    )
    model_group.add_argument(
        '--fine-tune-layers',
        type=int,
        help='Number of layers to unfreeze for fine-tuning'
    )
    
    # Training arguments
    train_group = parser.add_argument_group('Training Options')
    train_group.add_argument(
        '--epochs', '-e',
        type=int,
        help='Number of training epochs (overrides config)'
    )
    train_group.add_argument(
        '--lr', '--learning-rate',
        type=float,
        dest='learning_rate',
        help='Learning rate (overrides config)'
    )
    train_group.add_argument(
        '--batch-size', '-b',
        type=int,
        help='Batch size (overrides config)'
    )
    train_group.add_argument(
        '--optimizer',
        type=str,
        choices=['adam', 'adamw', 'sgd', 'rmsprop'],
        help='Optimizer to use'
    )
    train_group.add_argument(
        '--no-early-stopping',
        action='store_true',
        help='Disable early stopping'
    )
    
    # Data arguments
    data_group = parser.add_argument_group('Data Options')
    data_group.add_argument(
        '--data-dir',
        type=str,
        help='Base directory for dataset'
    )
    data_group.add_argument(
        '--no-augmentation',
        action='store_true',
        help='Disable data augmentation'
    )
    data_group.add_argument(
        '--seed',
        type=int,
        help='Random seed for reproducibility'
    )
    
    # Output arguments
    output_group = parser.add_argument_group('Output Options')
    output_group.add_argument(
        '--output-dir', '-o',
        type=str,
        default='results',
        help='Directory for output files (default: results)'
    )
    output_group.add_argument(
        '--name',
        type=str,
        help='Experiment name (for organizing outputs)'
    )
    output_group.add_argument(
        '--save-config',
        action='store_true',
        help='Save final configuration to output directory'
    )
    
    # Utility arguments
    util_group = parser.add_argument_group('Utility Options')
    util_group.add_argument(
        '--dry-run',
        action='store_true',
        help='Build model and show summary without training'
    )
    util_group.add_argument(
        '--verbose', '-v',
        action='count',
        default=0,
        help='Increase verbosity (use -vv for debug)'
    )
    util_group.add_argument(
        '--no-tensorboard',
        action='store_true',
        help='Disable TensorBoard logging'
    )
    
    return parser.parse_args()


def apply_cli_overrides(config, args):
    """
    Apply command-line argument overrides to configuration.
    """
    # Model overrides
    if args.model:
        config.model.name = args.model
    if args.pretrained is not None:
        config.model.pretrained = args.pretrained
    if args.no_freeze:
        config.model.freeze_base = False
    if args.fine_tune:
        config.model.fine_tune = True
    if args.fine_tune_layers:
        config.model.fine_tune_layers = args.fine_tune_layers
    
    # Training overrides
    if args.epochs:
        config.training.epochs = args.epochs
    if args.learning_rate:
        config.training.learning_rate = args.learning_rate
    if args.batch_size:
        config.data.batch_size = args.batch_size
    if args.optimizer:
        config.training.optimizer = args.optimizer
    if args.no_early_stopping:
        config.training.early_stopping = False
    
    # Data overrides
    if args.data_dir:
        config.data.base_dir = args.data_dir
        config.data.train_dir = os.path.join(args.data_dir, 'train1')
        config.data.val_dir = os.path.join(args.data_dir, 'val1')
        config.data.test_dir = os.path.join(args.data_dir, 'test1')
    if args.no_augmentation:
        config.augmentation.enabled = False
    if args.seed:
        config.data.seed = args.seed
    
    # Output overrides
    if args.no_tensorboard:
        config.training.tensorboard = False
    
    return config


def main():
    """Main training entry point."""
    args = parse_args()
    
    # Setup logger
    log_level = 'DEBUG' if args.verbose >= 2 else 'INFO' if args.verbose >= 1 else 'INFO'
    logger = setup_logger('train', console_level=log_level)
    
    # Print banner
    logger.info("=" * 60)
    logger.info("FRUIT CLASSIFICATION - TRAINING")
    logger.info("=" * 60)
    logger.info(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Load configuration
    logger.info(f"Loading configuration from: {args.config}")
    config = load_config(args.config)
    
    # Apply CLI overrides
    config = apply_cli_overrides(config, args)
    
    # Create experiment directory
    if args.name:
        exp_name = args.name
    else:
        exp_name = f"{config.model.name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    
    output_dir = os.path.join(args.output_dir, exp_name)
    os.makedirs(output_dir, exist_ok=True)
    
    # Update config paths
    config.training.checkpoint_dir = os.path.join(output_dir, 'checkpoints')
    config.training.tensorboard_dir = os.path.join(output_dir, 'tensorboard')
    config.evaluation.plot_dir = os.path.join(output_dir, 'plots')
    config.evaluation.report_dir = os.path.join(output_dir, 'reports')
    
    logger.info(f"Output directory: {output_dir}")
    
    # Save configuration if requested
    if args.save_config:
        config_save_path = os.path.join(output_dir, 'config.yaml')
        save_config(config, config_save_path)
    
    # Create trainer
    trainer = Trainer(config)
    
    # Setup (load data, build model)
    logger.info("Setting up training environment...")
    trainer.setup()
    
    # Show model summary
    logger.info("\nModel Summary:")
    trainer.model.summary()
    
    # Dry run - just show model info
    if args.dry_run:
        logger.info("\n[DRY RUN] Exiting without training")
        return
    
    # Train
    logger.info("\nStarting training...")
    history = trainer.train()
    
    # Save final model
    model_path = trainer.save_model()
    
    # Evaluate
    logger.info("\nEvaluating model...")
    evaluation_results = evaluate_model(
        trainer.model,
        trainer.val_data,
        trainer.class_names,
        top_k_values=config.evaluation.top_k_values
    )
    
    # Generate visualizations
    if config.evaluation.save_plots:
        logger.info("\nGenerating visualizations...")
        create_evaluation_report(
            history,
            evaluation_results,
            trainer.class_names,
            output_dir=config.evaluation.plot_dir
        )
    
    # Generate report
    if config.evaluation.generate_report:
        logger.info("\nGenerating evaluation report...")
        report_path = os.path.join(config.evaluation.report_dir, 'evaluation_report.md')
        os.makedirs(config.evaluation.report_dir, exist_ok=True)
        
        generate_markdown_report(
            training_summary=trainer.get_training_summary(),
            evaluation_results=evaluation_results,
            class_names=trainer.class_names,
            output_path=report_path,
            model_name=config.model.name,
            plot_dir='../plots'  # Relative path from report to plots
        )
    
    # Print final summary
    logger.info("\n" + "=" * 60)
    logger.info("TRAINING COMPLETE")
    logger.info("=" * 60)
    
    summary = trainer.get_training_summary()
    logger.info(f"Model: {summary['model']}")
    logger.info(f"Best Epoch: {summary['best_epoch']}")
    logger.info(f"Best Validation Accuracy: {summary['best_val_acc']:.4f}")
    logger.info(f"Best Validation Loss: {summary['best_val_loss']:.4f}")
    logger.info(f"\nModel saved to: {model_path}")
    logger.info(f"Results saved to: {output_dir}")
    
    return 0


if __name__ == '__main__':
    sys.exit(main())
