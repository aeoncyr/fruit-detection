"""
==============================================================================
ENHANCED FRUIT DETECTOR FOR REAL-TIME VIDEO
==============================================================================

This module provides an enhanced fruit detection pipeline for real-time
video processing, with improved detection algorithms and visualization.

DETECTION PIPELINE OVERVIEW:
============================

Our detection uses a two-stage approach:

STAGE 1: OBJECT PROPOSAL
------------------------
Find regions of interest (ROIs) that might contain objects.
Methods:
1. Contour detection (current)
2. Color-based segmentation
3. Edge detection + morphology

STAGE 2: CLASSIFICATION
-----------------------
For each ROI:
1. Extract and preprocess region
2. Run through trained CNN
3. Filter by confidence threshold

OBJECT DETECTION vs IMAGE CLASSIFICATION:
=========================================

IMAGE CLASSIFICATION:
- Input: Single image
- Output: Class label
- Assumption: One main object in image

OBJECT DETECTION:
- Input: Scene image
- Output: List of (bounding box, class, confidence)
- Can detect multiple objects

Our approach is a simplified object detection using:
- Classical CV for localization (finding boxes)
- CNN for classification (identifying content)

For production, consider true object detection models:
- YOLO (You Only Look Once): Fast, real-time
- SSD (Single Shot Detector): Good speed/accuracy balance
- Faster R-CNN: More accurate, slower

References:
-----------
- OpenCV Documentation: https://docs.opencv.org/
- Szeliski (2022): Computer Vision: Algorithms and Applications
==============================================================================
"""

import os
import time
from typing import List, Tuple, Optional, Dict, Any
import numpy as np
import cv2
import tensorflow as tf

from src.utils.config_loader import Config, DetectionConfig
from src.utils.logger import setup_logger
from src.data.data_loader import load_class_names

# Initialize logger
logger = setup_logger(__name__)


# ==============================================================================
# DETECTION RESULT CLASS
# ==============================================================================

class Detection:
    """
    Represents a single detection result.
    
    Attributes:
    -----------
    bbox : Tuple[int, int, int, int]
        Bounding box as (x, y, width, height).
    class_id : int
        Predicted class index.
    class_name : str
        Predicted class name.
    confidence : float
        Prediction confidence (0-1).
    """
    
    def __init__(
        self,
        bbox: Tuple[int, int, int, int],
        class_id: int,
        class_name: str,
        confidence: float
    ):
        self.bbox = bbox
        self.class_id = class_id
        self.class_name = class_name
        self.confidence = confidence
    
    @property
    def x(self) -> int:
        return self.bbox[0]
    
    @property
    def y(self) -> int:
        return self.bbox[1]
    
    @property
    def width(self) -> int:
        return self.bbox[2]
    
    @property
    def height(self) -> int:
        return self.bbox[3]
    
    @property
    def area(self) -> int:
        return self.width * self.height
    
    @property
    def center(self) -> Tuple[int, int]:
        return (self.x + self.width // 2, self.y + self.height // 2)
    
    def __repr__(self) -> str:
        return f"Detection({self.class_name}, conf={self.confidence:.2f}, bbox={self.bbox})"


# ==============================================================================
# FRUIT DETECTOR CLASS
# ==============================================================================

class FruitDetector:
    """
    Enhanced fruit detector for real-time video processing.
    
    DETECTION PIPELINE:
    ==================
    
    1. PREPROCESSING
       - Convert to grayscale
       - Apply Gaussian blur (noise reduction)
       - Adaptive thresholding for varying lighting
    
    2. MORPHOLOGICAL OPERATIONS
       - Opening: Remove small noise (erosion → dilation)
       - Closing: Fill small holes (dilation → erosion)
       - These clean up the binary mask
    
    3. CONTOUR DETECTION
       - Find contours in binary mask
       - Filter by area (remove too small/large)
       - Compute bounding boxes
    
    4. CLASSIFICATION
       - Extract ROI from original image
       - Preprocess for CNN (resize, normalize)
       - Run inference
       - Filter by confidence
    
    5. NON-MAXIMUM SUPPRESSION
       - Remove overlapping detections
       - Keep only highest confidence
    
    Example Usage:
    --------------
    >>> detector = FruitDetector('model.h5', 'classes.txt')
    >>> detector.run_video(0)  # Webcam
    >>> detector.run_video('video.mp4')  # Video file
    """
    
    def __init__(
        self,
        model_path: str,
        class_names_path: str,
        img_size: Tuple[int, int] = (224, 224),
        confidence_threshold: float = 0.6,
        contour_area_threshold: int = 1000,
        use_morphology: bool = True,
        kernel_size: int = 5,
        use_nms: bool = True,
        nms_threshold: float = 0.3
    ):
        """
        Initialize the fruit detector.
        
        Parameters:
        -----------
        model_path : str
            Path to trained Keras model (.h5 file).
        class_names_path : str
            Path to class names file.
        img_size : Tuple[int, int]
            Model input size (height, width).
        confidence_threshold : float
            Minimum confidence to show detection.
        contour_area_threshold : int
            Minimum contour area in pixels.
        use_morphology : bool
            Whether to apply morphological operations.
        kernel_size : int
            Size of morphological kernel.
        use_nms : bool
            Whether to apply non-maximum suppression.
        nms_threshold : float
            IoU threshold for NMS.
        """
        self.img_size = img_size
        self.confidence_threshold = confidence_threshold
        self.contour_area_threshold = contour_area_threshold
        self.use_morphology = use_morphology
        self.kernel_size = kernel_size
        self.use_nms = use_nms
        self.nms_threshold = nms_threshold
        
        # Load model
        logger.info(f"Loading model from: {model_path}")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found: {model_path}")
        self.model = tf.keras.models.load_model(model_path)
        
        # Load class names
        self.class_names = load_class_names(class_names_path)
        logger.info(f"Loaded {len(self.class_names)} classes")
        
        # Create morphological kernel
        self.morph_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, 
            (kernel_size, kernel_size)
        )
        
        # Performance tracking
        self.frame_times = []
        
        logger.info("Fruit detector initialized successfully")
    
    def preprocess_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Preprocess a frame for contour detection.
        
        PREPROCESSING STEPS:
        ====================
        
        1. GRAYSCALE CONVERSION
           Color doesn't help for finding object boundaries.
           Reduces computation (1 channel vs 3).
        
        2. GAUSSIAN BLUR
           Reduces high-frequency noise that creates false contours.
           kernel_size controls smoothing (larger = more smooth).
           
           Mathematical: G(x,y) = (1/2πσ²) × e^(-(x² + y²) / 2σ²)
        
        3. ADAPTIVE THRESHOLDING
           Creates binary mask (object vs background).
           
           "Adaptive" means threshold varies across image:
           - Handles uneven lighting
           - Each pixel compared to local neighborhood mean
           
           Types:
           - ADAPTIVE_THRESH_MEAN_C: Uses mean of neighborhood
           - ADAPTIVE_THRESH_GAUSSIAN_C: Uses Gaussian-weighted sum
        
        4. MORPHOLOGICAL OPERATIONS
           Clean up the binary mask.
           
           OPENING (erode → dilate):
           - Removes small noise points
           - Preserves shape of larger objects
           
           CLOSING (dilate → erode):
           - Fills small holes in objects
           - Connects nearby regions
        """
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Apply Gaussian blur to reduce noise
        # Kernel size must be odd: (7, 7)
        blurred = cv2.GaussianBlur(gray, (7, 7), 0)
        
        # Adaptive thresholding
        # Parameters:
        #   maxValue: Value for pixels above threshold (255 = white)
        #   adaptiveMethod: How neighborhood is computed
        #   thresholdType: BINARY_INV for dark background detection
        #   blockSize: Size of pixel neighborhood (must be odd)
        #   C: Constant subtracted from mean
        thresh = cv2.adaptiveThreshold(
            blurred, 
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            21,  # Block size
            4    # Constant C
        )
        
        # Apply morphological operations
        if self.use_morphology:
            # Opening: Remove small noise
            thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, self.morph_kernel)
            
            # Closing: Fill small holes
            thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, self.morph_kernel)
        
        return thresh
    
    def find_contours(self, binary_mask: np.ndarray) -> List[np.ndarray]:
        """
        Find contours in a binary mask.
        
        CONTOUR DETECTION:
        ==================
        
        A contour is a curve joining continuous points along a boundary.
        
        cv2.findContours parameters:
        - mode:
          * RETR_EXTERNAL: Only outermost contours (most common)
          * RETR_TREE: Full hierarchy of contours
          * RETR_LIST: All contours, no hierarchy
          
        - method:
          * CHAIN_APPROX_SIMPLE: Compress horizontal/vertical segments
          * CHAIN_APPROX_NONE: Store all contour points
          
        CHAIN_APPROX_SIMPLE saves memory by only storing endpoints.
        A rectangle only needs 4 points, not hundreds.
        """
        contours, _ = cv2.findContours(
            binary_mask,
            cv2.RETR_EXTERNAL,      # Only external contours
            cv2.CHAIN_APPROX_SIMPLE  # Compress to endpoints
        )
        
        # Filter by area
        filtered = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area > self.contour_area_threshold:
                filtered.append(cnt)
        
        return filtered
    
    def classify_roi(self, roi: np.ndarray) -> Tuple[int, str, float]:
        """
        Classify a region of interest using the CNN.
        
        Parameters:
        -----------
        roi : np.ndarray
            Region of interest (BGR image).
            
        Returns:
        --------
        Tuple[int, str, float]
            (class_id, class_name, confidence)
        """
        # Resize to model input size
        # cv2.resize uses (width, height) order!
        resized = cv2.resize(roi, (self.img_size[1], self.img_size[0]))
        
        # Convert BGR to RGB (OpenCV uses BGR, Keras uses RGB)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        
        # Normalize to [0, 1]
        normalized = rgb.astype(np.float32) / 255.0
        
        # Add batch dimension: (H, W, C) → (1, H, W, C)
        batch = np.expand_dims(normalized, axis=0)
        
        # Run inference
        predictions = self.model.predict(batch, verbose=0)
        
        # Get top prediction
        class_id = np.argmax(predictions[0])
        confidence = float(predictions[0][class_id])
        class_name = self.class_names[class_id]
        
        return class_id, class_name, confidence
    
    def non_maximum_suppression(
        self,
        detections: List[Detection]
    ) -> List[Detection]:
        """
        Apply Non-Maximum Suppression to remove overlapping detections.
        
        NON-MAXIMUM SUPPRESSION (NMS):
        ==============================
        
        Problem: Multiple overlapping bounding boxes for same object.
        Solution: Keep only the most confident detection.
        
        Algorithm:
        1. Sort detections by confidence (descending)
        2. Take highest confidence detection
        3. Remove all detections that overlap too much (IoU > threshold)
        4. Repeat with remaining detections
        
        IoU (Intersection over Union):
        ------------------------------
        
        IoU = Area(A ∩ B) / Area(A ∪ B)
        
        Where A and B are bounding boxes.
        
        IoU = 0: No overlap
        IoU = 1: Perfect overlap
        Typical threshold: 0.3 - 0.5
        """
        if len(detections) == 0:
            return []
        
        # Sort by confidence (descending)
        detections = sorted(detections, key=lambda d: d.confidence, reverse=True)
        
        keep = []
        
        while detections:
            # Keep the most confident
            best = detections.pop(0)
            keep.append(best)
            
            # Filter remaining
            remaining = []
            for det in detections:
                iou = self._compute_iou(best.bbox, det.bbox)
                if iou < self.nms_threshold:
                    remaining.append(det)
            
            detections = remaining
        
        return keep
    
    def _compute_iou(
        self,
        box1: Tuple[int, int, int, int],
        box2: Tuple[int, int, int, int]
    ) -> float:
        """
        Compute Intersection over Union between two boxes.
        
        Box format: (x, y, width, height)
        """
        x1, y1, w1, h1 = box1
        x2, y2, w2, h2 = box2
        
        # Compute coordinates of intersection rectangle
        xi1 = max(x1, x2)
        yi1 = max(y1, y2)
        xi2 = min(x1 + w1, x2 + w2)
        yi2 = min(y1 + h1, y2 + h2)
        
        # Compute intersection area
        intersection = max(0, xi2 - xi1) * max(0, yi2 - yi1)
        
        # Compute union area
        area1 = w1 * h1
        area2 = w2 * h2
        union = area1 + area2 - intersection
        
        # Compute IoU
        if union == 0:
            return 0
        return intersection / union
    
    def detect(self, frame: np.ndarray) -> List[Detection]:
        """
        Detect fruits in a single frame.
        
        Parameters:
        -----------
        frame : np.ndarray
            Input frame (BGR image).
            
        Returns:
        --------
        List[Detection]
            List of detections.
        """
        # Preprocess for contour detection
        binary = self.preprocess_frame(frame)
        
        # Find contours
        contours = self.find_contours(binary)
        
        detections = []
        
        for cnt in contours:
            # Get bounding box
            x, y, w, h = cv2.boundingRect(cnt)
            
            # Extract ROI
            roi = frame[y:y+h, x:x+w]
            
            # Skip if ROI is too small
            if roi.size == 0:
                continue
            
            # Classify
            class_id, class_name, confidence = self.classify_roi(roi)
            
            # Filter by confidence
            if confidence >= self.confidence_threshold:
                detection = Detection(
                    bbox=(x, y, w, h),
                    class_id=class_id,
                    class_name=class_name,
                    confidence=confidence
                )
                detections.append(detection)
        
        # Apply NMS
        if self.use_nms:
            detections = self.non_maximum_suppression(detections)
        
        return detections
    
    def draw_detections(
        self,
        frame: np.ndarray,
        detections: List[Detection],
        show_confidence: bool = True
    ) -> np.ndarray:
        """
        Draw detection results on a frame.
        
        VISUALIZATION DESIGN:
        ====================
        
        - Bounding box: Rectangle around detected object
        - Label: Class name with confidence
        - Colors: Different color for each class or confidence-based
        
        Design principles:
        - High contrast (readable on any background)
        - Non-intrusive (doesn't obscure the object)
        - Informative (shows key information)
        """
        result = frame.copy()
        
        for det in detections:
            x, y, w, h = det.bbox
            
            # Color based on confidence (green to red spectrum)
            # High confidence = green, low = yellow/red
            hue = int(det.confidence * 60)  # 0-60 in HSV is red to green
            color_hsv = np.uint8([[[hue, 255, 255]]])
            color_bgr = cv2.cvtColor(color_hsv, cv2.COLOR_HSV2BGR)[0][0]
            color = tuple(int(c) for c in color_bgr)
            
            # Draw bounding box
            cv2.rectangle(result, (x, y), (x + w, y + h), color, 2)
            
            # Prepare label
            if show_confidence:
                label = f"{det.class_name}: {det.confidence:.2f}"
            else:
                label = det.class_name
            
            # Calculate label size for background
            (label_w, label_h), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
            )
            
            # Draw label background
            cv2.rectangle(
                result,
                (x, y - label_h - 10),
                (x + label_w + 10, y),
                color,
                -1  # Filled
            )
            
            # Draw label text
            cv2.putText(
                result,
                label,
                (x + 5, y - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 0),  # Black text
                2
            )
        
        return result
    
    def draw_fps(
        self,
        frame: np.ndarray,
        fps: float
    ) -> np.ndarray:
        """
        Draw FPS counter on frame.
        """
        label = f"FPS: {fps:.1f}"
        
        # Draw background
        cv2.rectangle(frame, (10, 10), (120, 40), (0, 0, 0), -1)
        
        # Draw text
        cv2.putText(
            frame,
            label,
            (15, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )
        
        return frame
    
    def run_video(
        self,
        source,
        show_fps: bool = True,
        save_output: bool = False,
        output_path: str = 'output.mp4',
        output_fps: int = 30
    ) -> None:
        """
        Run detection on a video source.
        
        Parameters:
        -----------
        source : int or str
            Video source (0 for webcam, or path to video file).
        show_fps : bool
            Whether to display FPS counter.
        save_output : bool
            Whether to save output video.
        output_path : str
            Path for output video.
        output_fps : int
            FPS for output video.
        """
        # Open video capture
        if isinstance(source, str) and source.isdigit():
            source = int(source)
        
        cap = cv2.VideoCapture(source)
        
        if not cap.isOpened():
            logger.error(f"Could not open video source: {source}")
            return
        
        logger.info(f"Started video capture from: {source}")
        
        # Get video properties
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Setup video writer if saving
        writer = None
        if save_output:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_path, fourcc, output_fps, (width, height))
            logger.info(f"Saving output to: {output_path}")
        
        # FPS calculation
        fps_deque = []
        max_fps_samples = 30
        
        logger.info("Press 'q' to quit")
        
        try:
            while True:
                frame_start = time.time()
                
                # Read frame
                ret, frame = cap.read()
                if not ret:
                    logger.info("End of video stream")
                    break
                
                # Detect
                detections = self.detect(frame)
                
                # Draw results
                result = self.draw_detections(frame, detections)
                
                # Calculate FPS
                frame_time = time.time() - frame_start
                fps = 1.0 / frame_time if frame_time > 0 else 0
                
                fps_deque.append(fps)
                if len(fps_deque) > max_fps_samples:
                    fps_deque.pop(0)
                avg_fps = np.mean(fps_deque)
                
                # Draw FPS
                if show_fps:
                    result = self.draw_fps(result, avg_fps)
                
                # Save frame
                if writer:
                    writer.write(result)
                
                # Display
                cv2.imshow('Fruit Detector', result)
                
                # Check for quit
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    logger.info("User quit")
                    break
                    
        finally:
            cap.release()
            if writer:
                writer.release()
            cv2.destroyAllWindows()
            
        logger.info("Video processing finished")
    
    def process_image(self, image_path: str) -> Tuple[np.ndarray, List[Detection]]:
        """
        Process a single image.
        
        Parameters:
        -----------
        image_path : str
            Path to input image.
            
        Returns:
        --------
        Tuple[np.ndarray, List[Detection]]
            Annotated image and list of detections.
        """
        # Load image
        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(f"Could not load image: {image_path}")
        
        # Detect
        detections = self.detect(image)
        
        # Draw
        result = self.draw_detections(image, detections)
        
        return result, detections


def create_detector(config: Config) -> FruitDetector:
    """
    Create a FruitDetector from configuration.
    
    Parameters:
    -----------
    config : Config
        Configuration object.
        
    Returns:
    --------
    FruitDetector
        Configured detector.
    """
    det_cfg = config.detection
    
    return FruitDetector(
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
