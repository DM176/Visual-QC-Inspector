"""
Defect Detector for Visual QC Inspector
Uses YOLO models for automated defect detection.
"""

import cv2
import numpy as np
import time
from ultralytics import YOLO
import os

class DefectDetector:
    """Defect detection using YOLO models."""
    
    def __init__(self):
        self.models = {}
        self.current_model = None
        self.model_paths = {
            'YOLOv8n': 'yolov8n.pt',
            'YOLOv8s': 'yolov8s.pt', 
            'YOLOv8m': 'yolov8m.pt'
        }
        
        # Initialize with default model
        self.load_model('YOLOv8n')
        
    def load_model(self, model_name):
        """Load a YOLO model."""
        try:
            if model_name not in self.models:
                # Download model if not available
                model = YOLO(model_name.lower())
                self.models[model_name] = model
                
            self.current_model = self.models[model_name]
            return True
        except Exception as e:
            print(f"Error loading model {model_name}: {e}")
            return False
            
    def detect(self, image, confidence=0.5, model_name=None):
        """
        Detect defects in an image.
        
        Args:
            image: Input image (numpy array)
            confidence: Confidence threshold (0.0 to 1.0)
            model_name: Name of the model to use
            
        Returns:
            List of detection results with bounding boxes and confidence scores
        """
        if model_name and model_name != self.current_model:
            self.load_model(model_name)
            
        if self.current_model is None:
            raise RuntimeError("No model loaded")
            
        try:
            # Run inference
            start_time = time.time()
            results = self.current_model(image, conf=confidence, verbose=False)
            inference_time = time.time() - start_time
            
            # Process results
            detections = []
            
            for result in results:
                if result.boxes is not None:
                    boxes = result.boxes
                    for box in boxes:
                        # Get bounding box coordinates
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        
                        # Get confidence score
                        conf = box.conf[0].cpu().numpy()
                        
                        # Get class name
                        class_id = int(box.cls[0].cpu().numpy())
                        class_name = self.get_class_name(class_id)
                        
                        detection = {
                            'bbox': [float(x1), float(y1), float(x2), float(y2)],
                            'confidence': float(conf),
                            'class': class_name,
                            'class_id': class_id,
                            'inference_time': inference_time
                        }
                        
                        detections.append(detection)
                        
            return detections
            
        except Exception as e:
            print(f"Detection error: {e}")
            return []
            
    def get_class_name(self, class_id):
        """Get class name from class ID."""
        # COCO dataset classes (default for YOLO)
        coco_classes = [
            'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
            'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat',
            'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack',
            'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
            'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
            'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
            'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake',
            'chair', 'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop',
            'mouse', 'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink',
            'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier',
            'toothbrush'
        ]
        
        if 0 <= class_id < len(coco_classes):
            return coco_classes[class_id]
        else:
            return f"class_{class_id}"
            
    def detect_defects_specific(self, image, defect_types=None):
        """
        Detect specific types of defects.
        
        Args:
            image: Input image
            defect_types: List of defect types to detect
            
        Returns:
            List of defect detections
        """
        # For manufacturing defects, we might want to focus on specific classes
        # This is a simplified approach - in practice, you'd train a custom model
        
        if defect_types is None:
            defect_types = ['crack', 'scratch', 'dent', 'discoloration']
            
        # Run general detection first
        all_detections = self.detect(image)
        
        # Filter for defect types (this is a placeholder - you'd need custom training)
        defect_detections = []
        for detection in all_detections:
            # In a real implementation, you'd have a custom model trained on defect data
            # For now, we'll use a simple heuristic based on object size and confidence
            bbox = detection['bbox']
            area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
            
            # Simple heuristic: small objects with high confidence might be defects
            if area < 1000 and detection['confidence'] > 0.7:
                detection['defect_type'] = 'potential_defect'
                defect_detections.append(detection)
                
        return defect_detections
        
    def preprocess_image(self, image):
        """Preprocess image for better detection."""
        # Convert to RGB if needed
        if len(image.shape) == 3 and image.shape[2] == 3:
            # Ensure it's in BGR format for OpenCV
            if image.dtype != np.uint8:
                image = (image * 255).astype(np.uint8)
                
        # Apply basic preprocessing
        # Resize if too large
        max_size = 1024
        height, width = image.shape[:2]
        if max(height, width) > max_size:
            scale = max_size / max(height, width)
            new_width = int(width * scale)
            new_height = int(height * scale)
            image = cv2.resize(image, (new_width, new_height))
            
        # Apply slight Gaussian blur to reduce noise
        image = cv2.GaussianBlur(image, (3, 3), 0)
        
        return image
        
    def get_model_info(self):
        """Get information about the current model."""
        if self.current_model is None:
            return "No model loaded"
            
        model_name = "Unknown"
        for name, model in self.models.items():
            if model == self.current_model:
                model_name = name
                break
                
        return {
            'name': model_name,
            'loaded': True,
            'available_models': list(self.models.keys())
        }
        
    def benchmark_model(self, image, model_name=None):
        """Benchmark model performance on an image."""
        if model_name:
            self.load_model(model_name)
            
        if self.current_model is None:
            return None
            
        # Warm up
        for _ in range(3):
            self.current_model(image, verbose=False)
            
        # Benchmark
        times = []
        for _ in range(10):
            start_time = time.time()
            results = self.current_model(image, verbose=False)
            inference_time = time.time() - start_time
            times.append(inference_time)
            
        avg_time = np.mean(times)
        std_time = np.std(times)
        
        return {
            'average_time': avg_time,
            'std_time': std_time,
            'fps': 1.0 / avg_time,
            'model_name': model_name or 'current'
        } 