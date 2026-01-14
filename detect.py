#!/usr/bin/env python3
"""
==============================================================================
FRUIT DETECTION - DETECTION SCRIPT
==============================================================================

This script provides a command-line interface for running fruit detection
on video sources (webcam, video files) or images.

USAGE EXAMPLES:
===============

Run on webcam:
    python detect.py --source 0

Run on video file:
    python detect.py --source video.mp4

Run on image:
    python detect.py --source image.jpg --image

Save output video:
    python detect.py --source video.mp4 --save --output output.mp4

Use custom model:
    python detect.py --model checkpoints/best_model.h5

Adjust confidence threshold:
    python detect.py --source 0 --confidence 0.8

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

from src.utils.config_loader import load_config
from src.utils.logger import setup_logger
from src.detection.detector import FruitDetector, create_detector


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description='Run fruit detection on video or images',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --source 0                     # Webcam
  %(prog)s --source video.mp4             # Video file
  %(prog)s --source image.jpg --image     # Single image
  %(prog)s --source 0 --save              # Save output
        """
    )
    
    # Input/Output
    parser.add_argument(
        '--source', '-s',
        type=str,
        default='0',
        help='Video source: 0 for webcam, or path to video/image (default: 0)'
    )
    parser.add_argument(
        '--image',
        action='store_true',
        help='Process a single image instead of video'
    )
    parser.add_argument(
        '--output', '-o',
        type=str,
        default='output.mp4',
        help='Output video path when saving (default: output.mp4)'
    )
    parser.add_argument(
        '--save',
        action='store_true',
        help='Save output video'
    )
    
    # Model
    parser.add_argument(
        '--model', '-m',
        type=str,
        help='Path to trained model file (default: from config)'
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
        help='Path to configuration file (default: config/config.yaml)'
    )
    
    # Detection parameters
    parser.add_argument(
        '--confidence',
        type=float,
        help='Confidence threshold (0-1, default: from config)'
    )
    parser.add_argument(
        '--area-threshold',
        type=int,
        help='Minimum contour area threshold (default: from config)'
    )
    parser.add_argument(
        '--no-nms',
        action='store_true',
        help='Disable non-maximum suppression'
    )
    parser.add_argument(
        '--no-morphology',
        action='store_true',
        help='Disable morphological operations'
    )
    
    # Display
    parser.add_argument(
        '--no-fps',
        action='store_true',
        help='Hide FPS counter'
    )
    parser.add_argument(
        '--no-confidence',
        action='store_true',
        help='Hide confidence scores on detections'
    )
    
    return parser.parse_args()


def main():
    """Main detection entry point."""
    args = parse_args()
    logger = setup_logger('detect')
    
    logger.info("=" * 60)
    logger.info("FRUIT DETECTION")
    logger.info("=" * 60)
    
    # Load configuration
    config = load_config(args.config)
    
    # Override with CLI arguments
    det_cfg = config.detection
    
    if args.model:
        det_cfg.model_path = args.model
    if args.classes:
        det_cfg.class_names_path = args.classes
    if args.confidence:
        det_cfg.confidence_threshold = args.confidence
    if args.area_threshold:
        det_cfg.contour_area_threshold = args.area_threshold
    if args.no_nms:
        det_cfg.use_nms = False
    if args.no_morphology:
        det_cfg.use_morphology = False
    
    # Check if model exists
    if not os.path.exists(det_cfg.model_path):
        logger.error(f"Model not found: {det_cfg.model_path}")
        logger.info("Please train a model first using: python train.py")
        return 1
    
    # Create detector
    logger.info(f"Loading model: {det_cfg.model_path}")
    detector = FruitDetector(
        model_path=det_cfg.model_path,
        class_names_path=det_cfg.class_names_path,
        img_size=(config.data.img_height, config.data.img_width),
        confidence_threshold=det_cfg.confidence_threshold,
        contour_area_threshold=det_cfg.contour_area_threshold,
        use_morphology=det_cfg.use_morphology,
        kernel_size=det_cfg.kernel_size,
        use_nms=det_cfg.use_nms,
        nms_threshold=det_cfg.nms_threshold
    )
    
    if args.image:
        # Process single image
        logger.info(f"Processing image: {args.source}")
        
        import cv2
        result, detections = detector.process_image(args.source)
        
        logger.info(f"Found {len(detections)} detections:")
        for det in detections:
            logger.info(f"  - {det.class_name}: {det.confidence:.2f}")
        
        # Show result
        cv2.imshow('Detection Result', result)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        
        # Save if requested
        if args.save:
            output_path = args.output.replace('.mp4', '.jpg')
            cv2.imwrite(output_path, result)
            logger.info(f"Result saved to: {output_path}")
    else:
        # Process video
        logger.info(f"Starting video detection from: {args.source}")
        
        detector.run_video(
            source=args.source,
            show_fps=not args.no_fps,
            save_output=args.save,
            output_path=args.output,
            output_fps=det_cfg.output_fps
        )
    
    logger.info("Detection finished")
    return 0


if __name__ == '__main__':
    sys.exit(main())
