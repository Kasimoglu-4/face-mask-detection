"""
Configuration file for Face Mask Detection Project

You can adjust these parameters to customize the project behavior.
"""

import os

# Dataset paths
DATA_DIR = "data"
WITH_MASK_DIR = os.path.join(DATA_DIR, "with_mask")
WITHOUT_MASK_DIR = os.path.join(DATA_DIR, "without_mask")

# Model parameters
IMG_SIZE = 224  # Input image size (224x224 is standard for transfer learning models)
BATCH_SIZE = 32  # Number of images to process at once during training
EPOCHS = 20  # How many times to go through the entire dataset
LEARNING_RATE = 0.001  # Starting learning rate (will be reduced if progress stalls)

# Data split ratios
TRAIN_SPLIT = 0.8  # 80% of data for training
VAL_SPLIT = 0.1    # 10% for validation (checking progress during training)
TEST_SPLIT = 0.1   # 10% for final testing

# Model paths
MODEL_DIR = "models"
MODEL_NAME = "face_mask_detector.h5"
MODEL_PATH = os.path.join(MODEL_DIR, MODEL_NAME)

# Results directory for output files
RESULTS_DIR = "results"

# Face detection settings
FACE_CASCADE_PATH = "haarcascade_frontalface_default.xml"
FACE_CASCADE_URL = "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml"

# Real-time detection settings
CONFIDENCE_THRESHOLD = 0.5  # Only show predictions if we're at least 50% confident
FONT_SCALE = 0.7
FONT_THICKNESS = 2

# Colors for bounding boxes (BGR format for OpenCV)
COLOR_WITH_MASK = (0, 255, 0)      # Green for people wearing masks
COLOR_WITHOUT_MASK = (0, 0, 255)    # Red for people not wearing masks
COLOR_TEXT = (255, 255, 255)       # White text

# Template matching settings (optional classical CV baseline for comparison)
TEMPLATE_DIR = "templates"
WITH_MASK_TEMPLATE = os.path.join(TEMPLATE_DIR, "with_mask_template.png")
WITHOUT_MASK_TEMPLATE = os.path.join(TEMPLATE_DIR, "without_mask_template.png")
TEMPLATE_METHOD = "TM_CCOEFF_NORMED"  # OpenCV template matching method

