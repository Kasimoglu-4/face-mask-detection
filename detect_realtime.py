"""
Real-time Face Mask Detection

Detects face masks from your webcam in real-time.

Usage: python detect_realtime.py [--compare-template]
"""

import argparse
import cv2
import os
import time
import config
from src.mask_detector import MaskDetector


def detect_realtime(enable_template=False):
    """
    Real-time face mask detection from webcam
    """
    # Make sure the model exists
    if not os.path.exists(config.MODEL_PATH):
        print(f"Error: Model not found at {config.MODEL_PATH}")
        print("Please train the model first using: python train.py")
        return
    
    # Initialize the detector
    print("Initializing mask detector...")
    detector = MaskDetector(enable_template_matching=enable_template)
    
    # Open the webcam
    print("Initializing webcam...")
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open webcam")
        return
    
    # Set webcam properties (optional, for better quality)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    print("\n" + "=" * 60)
    print("Real-time Face Mask Detection")
    print("Press 'q' to quit")
    print("=" * 60 + "\n")
    
    fps_start_time = time.time()
    fps_frame_count = 0
    fps = 0
    
    try:
        while True:
            # Grab a frame from the webcam
            ret, frame = cap.read()
            
            if not ret:
                print("Error: Could not read frame")
                break
            
            # Flip it so it looks like a mirror
            frame = cv2.flip(frame, 1)
            
            # Detect faces and check for masks
            detections = detector.detect_and_classify(frame, realtime_mode=True)
            
            # Draw boxes and labels
            result_frame = detector.draw_detections(frame, detections)
            
            # Calculate FPS (frames per second)
            fps_frame_count += 1
            if time.time() - fps_start_time >= 1.0:
                fps = fps_frame_count
                fps_frame_count = 0
                fps_start_time = time.time()
            
            # Show FPS on screen
            cv2.putText(
                result_frame,
                f"FPS: {fps}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )
            
            # Count how many people with/without masks
            # Class 0 = With Mask, Class 1 = Without Mask
            with_mask_count = sum(1 for d in detections if d['cnn_class'] == 0)
            without_mask_count = sum(1 for d in detections if d['cnn_class'] == 1)
            
            cv2.putText(
                result_frame,
                f"With Mask: {with_mask_count} | Without Mask: {without_mask_count}",
                (10, result_frame.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

            # If we're comparing with template matching, show agreement stats
            if enable_template:
                tm_agree = sum(1 for d in detections if d.get('tm_agrees'))
                tm_disagree = sum(1 for d in detections if 'tm_agrees' in d and not d['tm_agrees'])
                cv2.putText(
                    result_frame,
                    f"Template agree: {tm_agree} | disagree: {tm_disagree}",
                    (10, result_frame.shape[0] - 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 255),
                    2
                )
            
            # Show the result
            cv2.imshow('Face Mask Detection - Real-time', result_frame)
            
            # Press 'q' to quit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    
    except KeyboardInterrupt:
        print("\nStopping detection...")
    
    finally:
        # Clean up
        cap.release()
        cv2.destroyAllWindows()
        print("Webcam released. Goodbye!")


def main():
    parser = argparse.ArgumentParser(description='Real-time face mask detection')
    parser.add_argument('--compare-template', action='store_true',
                        help='Enable template matching baseline and display comparisons.')
    args = parser.parse_args()
    detect_realtime(enable_template=args.compare_template)


if __name__ == "__main__":
    main()

