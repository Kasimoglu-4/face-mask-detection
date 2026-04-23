"""
Utility script to automatically create template images from the dataset.

This script looks through your dataset, finds good example faces,
and saves them as templates for template matching.
"""

import os
import cv2
import numpy as np
from pathlib import Path
import config
from src.face_detector import FaceDetector


def create_template_images():
    """
    Create template images by finding good face examples from the dataset
    """
    templates_dir = Path("templates")
    templates_dir.mkdir(exist_ok=True)
    
    face_detector = FaceDetector()
    
    # We'll use 100x100 pixels as our standard template size
    template_size = (100, 100)
    
    print("Creating template images from dataset...")
    
    # Get paths to our data folders
    with_mask_path = config.WITH_MASK_DIR
    without_mask_path = config.WITHOUT_MASK_DIR
    
    # Try to find a good image with a mask
    print("Searching for a good example with mask...")
    with_mask_template = None
    for img_file in os.listdir(with_mask_path)[:100]:  # Check first 100 images
        if img_file.lower().endswith(('.jpg', '.jpeg', '.png')):
            img_path = os.path.join(with_mask_path, img_file)
            img = cv2.imread(img_path)
            if img is not None:
                faces = face_detector.detect_faces(img)
                if len(faces) > 0:
                    # Use the first face we find
                    x, y, w, h = faces[0]
                    face_roi = img[y:y+h, x:x+w]
                    # Convert to grayscale and resize
                    face_gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
                    face_resized = cv2.resize(face_gray, template_size)
                    with_mask_template = face_resized
                    print(f"  Found template from: {img_file}")
                    break
    
    if with_mask_template is None:
        # Fallback: just use the center of an image if we can't detect a face
        print("  No face detected, using center crop as fallback...")
        sample_img = cv2.imread(os.path.join(with_mask_path, os.listdir(with_mask_path)[0]))
        h, w = sample_img.shape[:2]
        center_crop = sample_img[h//4:3*h//4, w//4:3*w//4]
        with_mask_template = cv2.resize(cv2.cvtColor(center_crop, cv2.COLOR_BGR2GRAY), template_size)
    
    # Now do the same for images without masks
    print("Searching for a good example without mask...")
    without_mask_template = None
    for img_file in os.listdir(without_mask_path)[:100]:  # Check first 100 images
        if img_file.lower().endswith(('.jpg', '.jpeg', '.png')):
            img_path = os.path.join(without_mask_path, img_file)
            img = cv2.imread(img_path)
            if img is not None:
                faces = face_detector.detect_faces(img)
                if len(faces) > 0:
                    # Use the first face we find
                    x, y, w, h = faces[0]
                    face_roi = img[y:y+h, x:x+w]
                    # Convert to grayscale and resize
                    face_gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
                    face_resized = cv2.resize(face_gray, template_size)
                    without_mask_template = face_resized
                    print(f"  Found template from: {img_file}")
                    break
    
    if without_mask_template is None:
        # Fallback: use center crop
        print("  No face detected, using center crop as fallback...")
        sample_img = cv2.imread(os.path.join(without_mask_path, os.listdir(without_mask_path)[0]))
        h, w = sample_img.shape[:2]
        center_crop = sample_img[h//4:3*h//4, w//4:3*w//4]
        without_mask_template = cv2.resize(cv2.cvtColor(center_crop, cv2.COLOR_BGR2GRAY), template_size)
    
    # Save the templates
    with_mask_path = templates_dir / "with_mask_template.png"
    without_mask_path = templates_dir / "without_mask_template.png"
    
    cv2.imwrite(str(with_mask_path), with_mask_template)
    cv2.imwrite(str(without_mask_path), without_mask_template)
    
    print(f"\n✓ Template images created successfully!")
    print(f"  - {with_mask_path}")
    print(f"  - {without_mask_path}")
    print(f"  Template size: {template_size[0]}x{template_size[1]} pixels")


if __name__ == "__main__":
    create_template_images()

