"""
Face Detection Module

Handles face detection using Haar Cascade classifier.
"""

import cv2
import os
import urllib.request
import config


class FaceDetector:
    """
    Detects faces in images using Haar Cascade classifier
    """
    
    def __init__(self, cascade_path=None):
        """
        Initialize the face detector
        
        Args:
            cascade_path: Path to Haar Cascade XML file (optional)
        """
        if cascade_path is None:
            cascade_path = config.FACE_CASCADE_PATH
        
        # Download the cascade file if we don't have it
        if not os.path.exists(cascade_path):
            print(f"Haar Cascade file not found. Downloading...")
            self._download_cascade(cascade_path)
        
        # Load the cascade classifier
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        
        if self.face_cascade.empty():
            raise ValueError(f"Failed to load Haar Cascade from {cascade_path}")
    
    def _download_cascade(self, save_path):
        """
        Download the Haar Cascade file from OpenCV's GitHub
        """
        try:
            os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
            urllib.request.urlretrieve(config.FACE_CASCADE_URL, save_path)
            print(f"Downloaded Haar Cascade to {save_path}")
        except Exception as e:
            print(f"Error downloading cascade: {e}")
            print("Please download manually from:")
            print(config.FACE_CASCADE_URL)
    
    def detect_faces(self, image, scaleFactor=1.05, minNeighbors=3, minSize=(20, 20)):
        """
        Detect faces in an image
        
        Args:
            image: Input image (BGR format)
            scaleFactor: How much to reduce image size at each scale (lower = more thorough)
            minNeighbors: How many neighbors each candidate needs (lower = more lenient)
            minSize: Minimum possible face size in pixels
        
        Returns:
            List of face bounding boxes [(x, y, w, h), ...]
        """
        # Convert to grayscale (Haar Cascade works on grayscale)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Detect faces with more lenient parameters for better detection
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=scaleFactor,
            minNeighbors=minNeighbors,
            minSize=minSize
        )
        
        return faces
    
    def draw_faces(self, image, faces):
        """
        Draw bounding boxes around detected faces
        
        Args:
            image: Input image
            faces: List of face bounding boxes
        Returns:
            Image with drawn bounding boxes
        """
        result_image = image.copy()
        for (x, y, w, h) in faces:
            cv2.rectangle(result_image, (x, y), (x + w, y + h), (255, 0, 0), 2)
        return result_image


if __name__ == "__main__":
    # Test the face detector
    detector = FaceDetector()
    print("Face detector initialized successfully!")

