# ==============================================================================
# FRUIT DETECTION & CLASSIFICATION PROJECT - SOURCE PACKAGE
# ==============================================================================
# This package contains the modular implementation of a fruit detection and
# classification system using Convolutional Neural Networks (CNNs).
#
# Package Structure:
# ------------------
#   src/
#   ├── data/          - Data loading and augmentation utilities
#   ├── models/        - Neural network architectures and callbacks
#   ├── training/      - Training pipelines and optimization
#   ├── evaluation/    - Metrics calculation and reporting
#   ├── detection/     - Real-time fruit detection
#   ├── visualization/ - Plotting and visualization utilities
#   └── utils/         - Configuration and logging utilities
#
# Educational Focus:
# ------------------
# This project is designed as a learning resource that demonstrates:
#   1. Best practices in deep learning project organization
#   2. Transfer learning with pre-trained CNN architectures
#   3. Comprehensive evaluation metrics for classification tasks
#   4. Real-time object detection and classification
#
# Author: Learning Project
# ==============================================================================

__version__ = "2.0.0"
__author__ = "Learning Project"

# Package-level imports for convenience
# These allow users to import directly from src, e.g.:
#   from src import build_model, create_data_generators

from src.utils.logger import setup_logger
from src.utils.config_loader import load_config
