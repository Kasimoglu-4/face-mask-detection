"""
Image Detection Script

Detects face masks in a single image.

Usage: python detect_image.py --image path/to/image.jpg
"""

import argparse
import cv2
import os
import config
from src.mask_detector import MaskDetector


def detect_in_image(image_path, output_path=None, enable_template=False):
    """
    Detect face masks in an image
    
    Args:
        image_path: Path to the image you want to check
        output_path: Where to save the result (optional - will display if not provided)
        enable_template: Whether to also try template matching for comparison
    """
    # Make sure the model exists
    if not os.path.exists(config.MODEL_PATH):
        print(f"Error: Model not found at {config.MODEL_PATH}")
        print("Please train the model first using: python train.py")
        return
    
    # Make sure the image exists
    if not os.path.exists(image_path):
        print(f"Error: Image not found at {image_path}")
        return
    
    # Load the image
    print(f"Loading image: {image_path}")
    image = cv2.imread(image_path)
    
    if image is None:
        print("Error: Could not load image")
        return
    
    # If the image is too small, make it bigger for better detection
    height, width = image.shape[:2]
    min_dimension = 200  # Faces smaller than this are hard to detect
    
    if width < min_dimension or height < min_dimension:
        scale_factor = max(min_dimension / width, min_dimension / height)
        new_width = int(width * scale_factor)
        new_height = int(height * scale_factor)
        print(f"Image too small ({width}x{height}), upsampling to ({new_width}x{new_height})...")
        image = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_CUBIC)
    
    # Initialize the detector
    print("Initializing mask detector...")
    detector = MaskDetector(enable_template_matching=enable_template)
    
    # Detect faces and check for masks
    print("Detecting faces and classifying masks...")
    detections = detector.detect_and_classify(image, realtime_mode=False)
    
    # Print what we found
    print(f"\nFound {len(detections)} face(s):")
    for i, det in enumerate(detections, 1):
        print(f"  Face {i}: {det['cnn_label']} (confidence: {det['cnn_confidence']:.2f})")
        if 'tm_class' in det:
            agreement = "✅" if det['tm_agrees'] else "⚠️"
            print(f"     Template: {det['tm_label']} (with={det['tm_with_score']:.2f}, without={det['tm_without_score']:.2f}) {agreement}")
    
    # Draw boxes and labels on the image
    result_image = detector.draw_detections(image, detections)
    
    # Save or show the result
    if output_path:
        cv2.imwrite(output_path, result_image)
        print(f"\nResult saved to: {output_path}")
    else:
        # Display the image
        cv2.imshow('Face Mask Detection', result_image)
        print("\nPress any key to close the window...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description='Detect face masks in an image')
    parser.add_argument('--image', '-i', type=str, required=True,
                        help='Path to input image')
    parser.add_argument('--output', '-o', type=str, default=None,
                        help='Path to save output image (optional)')
    parser.add_argument('--compare-template', action='store_true',
                        help='Enable template matching baseline and show comparison.')
    
    args = parser.parse_args()
    
    detect_in_image(args.image, args.output, enable_template=args.compare_template)


if __name__ == "__main__":
    main()

