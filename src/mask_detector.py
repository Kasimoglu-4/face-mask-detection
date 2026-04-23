"""
Mask Detection Module

Combines face detection with mask classification to create
a complete mask detection system.
"""

import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras
import config
from src.face_detector import FaceDetector
from src.template_matching import TemplateMatcher


class MaskDetector:
    """
    Complete mask detection system
    
    This combines face detection (Haar Cascade) with mask classification (CNN).
    """
    
    def __init__(self, model_path=None, enable_template_matching=False):
        """
        Initialize the mask detector
        
        Args:
            model_path: Path to trained model file
            enable_template_matching: Whether to also use template matching for comparison
        """
        if model_path is None:
            model_path = config.MODEL_PATH
        
        # Load the trained CNN model
        print(f"Loading model from {model_path}...")
        self.model = keras.models.load_model(model_path)
        print("Model loaded successfully!")
        
        # Initialize the face detector
        self.face_detector = FaceDetector()

        # Optional template matcher (classical CV baseline for comparison)
        self.template_matcher = None
        if enable_template_matching:
            try:
                self.template_matcher = TemplateMatcher()
                print("Template matcher initialized.")
            except (FileNotFoundError, ValueError) as exc:
                print(f"[TemplateMatcher] Disabled ({exc})")
        
        # Class labels (ImageDataGenerator assigns them alphabetically)
        # So "with_mask" -> 0, "without_mask" -> 1
        self.classes = ['With Mask', 'Without Mask']
    
    def _apply_nms(self, faces, overlap_threshold=0.3):
        """
        Apply Non-Maximum Suppression to remove overlapping detections
        
        Args:
            faces: List of face bounding boxes [(x, y, w, h), ...]
            overlap_threshold: IoU threshold for suppression
        Returns:
            Filtered list of face bounding boxes
        """
        if len(faces) == 0:
            return faces
        
        # Convert to list if it's a numpy array
        if hasattr(faces, 'tolist'):
            faces = faces.tolist()
        
        if len(faces) == 1:
            return faces
        
        # Sort by area (largest first - we prefer larger detections)
        faces = sorted(faces, key=lambda x: x[2] * x[3], reverse=True)
        
        keep = []
        suppressed = set()
        
        for i, face1 in enumerate(faces):
            if i in suppressed:
                continue
            
            keep.append(face1)
            x1, y1, w1, h1 = face1
            
            for j in range(i + 1, len(faces)):
                if j in suppressed:
                    continue
                
                x2, y2, w2, h2 = faces[j]
                
                # Calculate intersection
                xi1 = max(x1, x2)
                yi1 = max(y1, y2)
                xi2 = min(x1 + w1, x2 + w2)
                yi2 = min(y1 + h1, y2 + h2)
                
                inter_width = max(0, xi2 - xi1)
                inter_height = max(0, yi2 - yi1)
                inter_area = inter_width * inter_height
                
                # Calculate union
                area1 = w1 * h1
                area2 = w2 * h2
                union_area = area1 + area2 - inter_area
                
                # Calculate IoU
                iou = inter_area / union_area if union_area > 0 else 0
                
                # Also check if smaller box is mostly inside larger box
                containment = inter_area / area2 if area2 > 0 else 0
                
                # Suppress if high overlap or if smaller box is contained
                if iou > overlap_threshold or containment > 0.5:
                    suppressed.add(j)
        
        return keep
    
    def _expand_face_regions(self, faces, image_height, image_width, expand_ratio=2.5):
        """
        Expand detected face regions to include full face
        
        Haar Cascade often only detects the upper part of the face (eyes/forehead)
        when a person is wearing a mask. This expands the region to include
        where the mask would be.
        
        Args:
            faces: List of face bounding boxes [(x, y, w, h), ...]
            image_height: Height of the original image
            image_width: Width of the original image
            expand_ratio: How much to expand the height (default 2.5 for static, 1.5 for realtime)
        Returns:
            Expanded list of face bounding boxes
        """
        if len(faces) == 0:
            return faces
        
        expanded_faces = []
        for face in faces:
            x, y, w, h = face
            
            # For typical faces, expand to include nose and mouth area
            # The detected region is often just eyes, which is ~1/3 of face height
            expand_height_ratio = expand_ratio
            expand_width_ratio = expand_ratio * 0.6  # Width expansion proportional to height
            
            new_h = int(h * expand_height_ratio)
            new_w = int(w * expand_width_ratio)
            
            # Center the width expansion
            new_x = max(0, x - (new_w - w) // 2)
            
            # Move slightly up to not cut off top of head, but mainly expand downward
            new_y = max(0, y - int(h * 0.3))
            
            # Ensure we don't go outside image bounds
            if new_x + new_w > image_width:
                new_w = image_width - new_x
            if new_y + new_h > image_height:
                new_h = image_height - new_y
            
            expanded_faces.append((new_x, new_y, new_w, new_h))
        
        return expanded_faces
    
    def preprocess_face(self, face_roi):
        """
        Preprocess a face image for the model
        
        Args:
            face_roi: Face region of interest (BGR image from OpenCV)
        Returns:
            Preprocessed image ready for prediction
        """
        # Resize to what the model expects
        face_resized = cv2.resize(face_roi, (config.IMG_SIZE, config.IMG_SIZE))
        
        # Convert BGR (OpenCV format) to RGB (model expects RGB)
        face_rgb = cv2.cvtColor(face_resized, cv2.COLOR_BGR2RGB)
        
        # Normalize pixel values to [0, 1]
        face_normalized = face_rgb.astype(np.float32) / 255.0
        
        # Add batch dimension (model expects batches)
        face_batch = np.expand_dims(face_normalized, axis=0)
        
        return face_batch
    
    def predict_mask(self, face_roi):
        """
        Predict whether a face has a mask or not
        
        Args:
            face_roi: Face region of interest
        Returns:
            (predicted_class, confidence) tuple
        """
        # Preprocess the face
        face_preprocessed = self.preprocess_face(face_roi)
        
        # Get prediction from the model
        predictions = self.model.predict(face_preprocessed, verbose=0)
        confidence = np.max(predictions[0])
        predicted_class = np.argmax(predictions[0])
        
        return predicted_class, confidence
    
    def detect_and_classify(self, image, realtime_mode=False):
        """
        Detect faces and classify their mask status
        
        Args:
            image: Input image (BGR format from OpenCV)
            realtime_mode: If True, use lenient detection for webcam. If False, use stricter detection for images.
        Returns:
            List of detection dictionaries with bbox, class, confidence, etc.
        """
        height, width = image.shape[:2]
        
        if realtime_mode:
            # For real-time webcam: use lenient parameters for faster detection
            faces = self.face_detector.detect_faces(image, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
        else:
            # For static images: use stricter parameters to avoid false positives
            # Calculate minimum face size based on image dimensions (face should be at least 10% of image)
            min_face_size = max(50, min(width, height) // 10)
            
            # Start with strict parameters
            faces = self.face_detector.detect_faces(image, scaleFactor=1.1, minNeighbors=6, minSize=(min_face_size, min_face_size))
            
            # If no faces found, try slightly more lenient
            if len(faces) == 0:
                faces = self.face_detector.detect_faces(image, scaleFactor=1.1, minNeighbors=4, minSize=(min_face_size, min_face_size))
            
            # If still no faces, reduce min size but keep strict neighbors
            if len(faces) == 0:
                min_face_size = max(30, min(width, height) // 15)
                faces = self.face_detector.detect_faces(image, scaleFactor=1.1, minNeighbors=5, minSize=(min_face_size, min_face_size))
        
        # Apply Non-Maximum Suppression to remove overlapping/duplicate detections
        faces = self._apply_nms(faces, overlap_threshold=0.3)
        
        # For static images: expand face regions to include full face
        # Haar Cascade often only detects the eye region when a mask is worn
        # For realtime mode, use moderate expansion to maintain performance
        if realtime_mode:
            faces = self._expand_face_regions(faces, height, width, expand_ratio=1.5)
        else:
            faces = self._expand_face_regions(faces, height, width, expand_ratio=2.5)
        
        detections = []
        for (x, y, w, h) in faces:
            # Extract the face region
            face_roi = image[y:y+h, x:x+w]
            
            # Predict mask status using CNN
            predicted_class, confidence = self.predict_mask(face_roi)
            
            detection = {
                'bbox': (x, y, w, h),
                'cnn_class': predicted_class,
                'cnn_confidence': confidence,
                'cnn_label': self.classes[predicted_class]
            }

            # If template matching is enabled, also get its prediction
            if self.template_matcher and face_roi.size > 0:
                tm_class, with_score, without_score = self.template_matcher.compare(face_roi)
                detection.update({
                    'tm_class': tm_class,
                    'tm_label': self.classes[tm_class],
                    'tm_with_score': with_score,
                    'tm_without_score': without_score,
                    'tm_agrees': tm_class == predicted_class
                })
            
            detections.append(detection)
        
        return detections
    
    def draw_detections(self, image, detections):
        """
        Draw detection results on the image
        
        Args:
            image: Input image
            detections: List of detection dictionaries
        Returns:
            Image with drawn boxes and labels
        """
        result_image = image.copy()
        
        for det in detections:
            x, y, w, h = det['bbox']
            class_id = det['cnn_class']
            confidence = det['cnn_confidence']
            label = det['cnn_label']
            
            # Choose color based on prediction
            # Class 0 = With Mask (green), Class 1 = Without Mask (red)
            if class_id == 0:  # With mask
                color = config.COLOR_WITH_MASK
            else:  # Without mask
                color = config.COLOR_WITHOUT_MASK
            
            # Draw the bounding box
            cv2.rectangle(result_image, (x, y), (x + w, y + h), color, 2)
            
            # Prepare the label text
            label_text = f"{label}: {confidence:.2f}"
            if 'tm_class' in det:
                label_text += f" | TM:{det['tm_label'][0]}({det['tm_with_score']:.2f}/{det['tm_without_score']:.2f})"
            
            # Get text size to draw a background rectangle
            (text_width, text_height), baseline = cv2.getTextSize(
                label_text, cv2.FONT_HERSHEY_SIMPLEX, config.FONT_SCALE, config.FONT_THICKNESS
            )
            
            # Draw background rectangle for better readability
            cv2.rectangle(
                result_image,
                (x, y - text_height - 10),
                (x + text_width, y),
                color,
                -1  # Filled rectangle
            )
            
            # Draw the label text
            cv2.putText(
                result_image,
                label_text,
                (x, y - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                config.FONT_SCALE,
                config.COLOR_TEXT,
                config.FONT_THICKNESS
            )
        
        return result_image


if __name__ == "__main__":
    # Test the mask detector
    print("Testing mask detector...")
    print("Note: You need to train the model first!")

