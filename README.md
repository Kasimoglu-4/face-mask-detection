# Face Mask Detection Project

This is a computer vision project that can detect whether people are wearing face masks or not. It works with both images and real-time video from your webcam. The project uses deep learning with transfer learning (MobileNetV2) combined with Haar Cascade for detecting faces first.

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Quick Start](#-quick-start)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Dataset](#dataset)
- [Usage](#usage)
- [Training](#training)
- [Results](#results)
- [Technical Details](#technical-details)
- [Configuration](#configuration)
- [Troubleshooting](#troubleshooting)

---

## 🎯 Overview

This project works in two stages:

1. **Face Detection**: First, we find faces in images or video using Haar Cascade (a pre-trained OpenCV classifier)
2. **Mask Classification**: Then, we check if each face has a mask using a CNN model based on MobileNetV2

The cool thing here is that we're using **transfer learning**. Instead of training a model from scratch (which would take forever), we use MobileNetV2 that's already been trained on millions of images. We only train a small part on top (~2.2M parameters) specifically for mask detection, while keeping the base model frozen (~3.5M parameters). This is why training only takes about an hour instead of days!

The system works with:
- Live video from your webcam
- Static images  
- Multiple people in the same frame

## ✨ Features

- Real-time face mask detection using your webcam
- Works with single images too
- Can detect multiple faces at once
- Optional template-matching comparison (classical computer vision approach)
- Pretty good accuracy (~99% on validation data)
- Color-coded boxes: Green for mask, Red for no mask
- Shows FPS so you can see how fast it's running
- Memory-efficient training (doesn't load all images at once)
- Automatically downloads Haar Cascade file if you don't have it
- Compare MobileNetV2 with template-matching to see the difference

## 🚀 Quick Start

Here's how to get started quickly:

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train the model (this takes about 1 hour)
python train.py

# 3. Try it with your webcam
python detect_realtime.py

# 4. Or test it on a single image
python detect_image.py --image data/test_images/image.jpg

# Save the result to a file
python detect_image.py --image data/test_images/image.jpg --output result.jpg

# 5. (Optional) Create template images for comparison
python create_templates.py

# 6. (Optional) Compare MobileNetV2 vs Template Matching
python compare_models.py

# 7. (Optional) Generate nice visualization graphs
python visualize_results.py
```

**Typical workflow:**
1. Train the model → `python train.py`
2. Test it live → `python detect_realtime.py`
3. Test on images → `python detect_image.py --image path/to/image.jpg --output result.jpg`
4. (Optional) Make templates → `python create_templates.py`
5. (Optional) Compare methods → `python compare_models.py`
6. (Optional) Generate graphs → `python visualize_results.py`

The visualization script creates 5 graphs showing training progress, model comparisons, confusion matrices, and performance metrics. They'll be saved in the `visualizations/` folder.

For more details, check the [Usage](#usage) section below.

## 📁 Project Structure

```
computerVision_project/
│
├── data/                          # Dataset directory
│   ├── with_mask/                 # 3,725 images with masks
│   └── without_mask/              # 3,828 images without masks
│
├── models/                         # Saved models (created after training)
│   ├── face_mask_detector.h5      # Best model (saved during training)
│   └── face_mask_detector_final.h5 # Final model (saved after training)
│
├── results/                        # Training and evaluation results
│   ├── training_history.csv       # Training progress logs
│   ├── metrics_mobilenetv2.csv    # CNN model metrics
│   └── metrics_template_matching.csv # Template matching metrics
│
├── src/                           # Source code modules
│   ├── __init__.py
│   ├── data_preprocessing.py      # Data loading, splitting, and augmentation
│   ├── model.py                   # CNN model architecture (MobileNetV2)
│   ├── face_detector.py           # Face detection using Haar Cascade
│   ├── mask_detector.py           # Complete mask detection system
│   └── template_matching.py       # Template matching baseline implementation
│
├── templates/                     # Template images (created by create_templates.py)
│   ├── with_mask_template.png     # Template for masked faces
│   └── without_mask_template.png  # Template for unmasked faces
│
├── config.py                      # Configuration parameters
├── requirements.txt               # Python dependencies
├── train.py                       # Training script
├── detect_image.py                # Single image detection script
├── detect_realtime.py             # Real-time webcam detection script
├── create_templates.py            # Utility to create template images from dataset
├── compare_models.py              # Compare MobileNetV2 vs template matching
├── training_history.csv           # Training history logs (saved to results/)
├── haarcascade_frontalface_default.xml  # Haar Cascade file (auto-downloaded)
└── README.md                      # This file
```

## 🔧 Installation

### 1. Clone or Download the Repository

```bash
# If using git
git clone <repository-url>
cd computerVision_project
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

**Required packages:**
- TensorFlow >= 2.13.0
- Keras >= 2.13.0
- OpenCV >= 4.8.0
- NumPy >= 1.24.0
- Pandas >= 2.0.0
- Scikit-learn >= 1.3.0
- Matplotlib >= 3.7.0
- Pillow >= 10.0.0

### 3. Verify Dataset Structure

Make sure your dataset is organized as follows:

```
data/
├── with_mask/
│   └── *.jpg (3,725 images)
└── without_mask/
    └── *.jpg (3,828 images)
```

## 📊 Dataset

Here's what we're working with:

- **Total Images**: 7,553 face images
- **With Mask**: 3,725 images (49.3%)
- **Without Mask**: 3,828 images (50.7%)
- **Format**: JPG files
- **How we split it**: 
  - Training: 80% (6,043 images) - for teaching the model
  - Validation: 10% (754 images) - for checking progress during training
  - Test: 10% (756 images) - for final evaluation

The dataset is automatically split in a balanced way to make sure each part has a similar mix of masked and unmasked faces.

## 🚀 Usage

### Step 1: Train the Model

First, you need to train the model on the dataset:

```bash
python train.py
```

**What happens during training:**
- Loads all 7,553 images from the `data/` folder
- Splits them into training/validation/test sets (80/10/10)
- Uses data generators to load images on-the-fly (saves memory!)
- **Loads MobileNetV2 with pre-trained ImageNet weights** (already knows how to recognize patterns)
- **Only trains the new top layers** (~2.2M parameters) that learn to detect masks
- MobileNetV2's base (~3.5M parameters) stays frozen with its original knowledge
- Saves the best model to `models/face_mask_detector.h5` (based on validation accuracy)
- Saves the final model to `models/face_mask_detector_final.h5`
- Shows you training progress in real-time
- Saves training history to `results/training_history.csv` for later analysis

**How long does it take:**
- With GPU (CUDA): 30-60 minutes
- With CPU: 2-4 hours 

### Step 2: Real-time Detection (Webcam)

Now let's see it in action with your webcam:

```bash
python detect_realtime.py

# Want to compare with template-matching? Add this flag:
python detect_realtime.py --compare-template
```

**What you'll see:**
- Live video from your webcam
- Boxes around detected faces
- FPS counter (frames per second)
- Count of people with/without masks
- Optional template matching stats (if you use --compare-template)
- Color-coded boxes:
  - **Green** = Wearing a mask ✓
  - **Red** = Not wearing a mask ✗

**Controls:**
- Press `q` to quit

### Step 3: Single Image Detection

Detect masks in a single image:

```bash
# Display result on screen
python detect_image.py --image path/to/image.jpg

# For example:
python detect_image.py --image data\test_images\with_mask_25.jpg --output result.jpg

# Save result to file
python detect_image.py --image path/to/image.jpg --output result.jpg

# Compare CNN vs Template Matching (requires templates/)
python detect_image.py --image path/to/image.jpg --compare-template
```

### Step 4: Create Template Images (Optional)

If you want to compare the deep learning approach with a simpler template-matching method:

```bash
python create_templates.py
```

**What this does:**
- Looks through your dataset to find good example faces
- Extracts face crops from images with masks and without masks
- Converts them to grayscale and resizes to 100×100 pixels
- Saves them as `templates/with_mask_template.png` and `templates/without_mask_template.png`

The script tries to automatically detect faces and create templates. If it can't find a face, it'll just use the center part of the image instead.

### Step 5: Compare MobileNetV2 vs Template Matching

Want to see how much better deep learning is compared to traditional computer vision? Run this:

```bash
python compare_models.py

# You can also export results to CSV
python compare_models.py --output-csv comparison_metrics.csv

# Or save confusion matrices to a specific folder
python compare_models.py --confusion-matrix-dir results/

# Or both at once
python compare_models.py --output-csv comparison_metrics.csv --confusion-matrix-dir results/
```

**You'll need:**
- Trained model (`models/face_mask_detector.h5`)
- Templates (run `python create_templates.py` first)

**What you get:**
- A nice table comparing accuracy, error rate, and confidence between both methods
- Confusion matrices showing where each method makes mistakes
- Detailed reports with precision, recall, and F1-scores
- CSV files with all the metrics saved to `results/`:
  - `results/metrics_mobilenetv2.csv` - Everything about the deep learning model
  - `results/metrics_template_matching.csv` - Everything about template matching
  - Optional: `comparison_metrics.csv` - Side-by-side comparison (if you use --output-csv)

Spoiler alert: MobileNetV2 usually wins by a huge margin!

## 🎓 Training

### Model Architecture

Here's what we're using:

- **Base Model**: MobileNetV2 (already trained on ImageNet)
- **Input Size**: 224×224 pixel images (RGB color)
- **Output**: 2 classes (With Mask / Without Mask)
- **Method**: Transfer Learning (we freeze the base and only train on top)
- **Trainable Parameters**: About 2.2 million (just the new layers we add)

**How the model is structured:**
```
MobileNetV2 (frozen, with ImageNet knowledge)
    ↓
GlobalAveragePooling2D (reduces the features)
    ↓
Dropout (0.2) (prevents overfitting)
    ↓
Dense Layer (128 neurons with ReLU)
    ↓
Dropout (0.2) (more prevention)
    ↓
Dense Layer (2 neurons with Softmax) → [With Mask, Without Mask]
```

### What Actually Gets Trained?

This is important to understand!

**✅ What we train (during that ~1 hour):**
- **GlobalAveragePooling2D layer** - Learns how to summarize MobileNetV2's features
- **Dense(128) layer** - About 2.2 million parameters that learn mask-specific patterns
- **Dense(2) output layer** - Final weights for the yes/no mask decision
- **Total trainable**: About 2.2 million parameters

**❌ What we DON'T train (stays frozen):**
- **All of MobileNetV2's layers** - About 3.5 million parameters stay frozen
- These layers keep their knowledge from being trained on ImageNet
- They work as a "feature extractor" - they know how to find patterns in images
- We don't need to retrain them because they already know the basics!

**Why does training still take an hour?**
1. **Forward passes**: Even though MobileNetV2 is frozen, we still need to pass all 6,043 training images through it
2. **Data augmentation**: Each image gets randomly modified (rotated, zoomed, flipped) to help the model generalize
3. **20 epochs**: We go through the entire dataset 20 times
4. **Validation**: After each epoch, we test on 754 validation images
5. **Backward passes**: Gradients only flow through our new layers, but that still takes time

This is called **"Transfer Learning"** - we're taking MobileNetV2's knowledge about recognizing patterns and adapting it specifically for mask detection. Way faster than starting from scratch!

### Training Parameters

Here's what settings we use for training:

- **Batch Size**: 32 (processes 32 images at a time)
- **Epochs**: 20 (goes through the dataset 20 times)
- **Learning Rate**: 0.001 starting point (gets reduced if progress stalls)
- **Optimizer**: Adam (popular optimizer that works well)
- **Loss Function**: Categorical Crossentropy (standard for classification)

### Data Augmentation

To make the model more robust, we randomly transform training images:
- Rotation: up to ±20°
- Shift left/right/up/down: up to ±20%
- Horizontal flip: Yes (mirror image)
- Zoom: up to ±20%
- Shear: up to ±20° (slight distortion)

This helps the model work with different angles, lighting, and positions!

### Training Callbacks

These are automatic helpers during training:

- **ModelCheckpoint**: Automatically saves the best model when validation accuracy improves
- **EarlyStopping**: Stops training if the model isn't getting better (after 5 epochs of no improvement)
- **ReduceLROnPlateau**: Cuts learning rate in half when progress stalls (helps fine-tune)
- **CSVLogger**: Saves all training history to a CSV file for later analysis

### Memory Efficiency

We use **data generators** that load images as needed instead of loading everything into memory at once. This reduces memory usage from 2-3 GB down to about 500 MB during training. Pretty neat!

## 📈 Results

### Training Performance

Here's what we got from actual training:

- **Final Training Accuracy**: ~98.5%
- **Best Validation Accuracy**: ~99.18% (achieved at epoch 8)
- **Final Validation Loss**: 0.036
- **Test Accuracy**: ~94-97% (tested on completely unseen data)

Pretty good results!

### Real-time Performance

How fast does it run?

- **FPS**: Around 15-30 frames per second (depends on your computer)
  - One person: ~18-22 FPS
  - Multiple people (3-4): ~12-15 FPS
- **Processing Time per Face**:
  - With CPU: ~15-25 milliseconds
  - With GPU: ~5-10 milliseconds

### Detection Accuracy

Accuracy varies depending on conditions:

- **Frontal faces**: ~94-97% (best case)
- **Side profiles**: ~60-70% (Haar Cascade struggles with profiles)
- **Low light**: ~80-85% (still decent)

## 🔍 Technical Details

### Face Detection

- **Method**: Haar Cascade Classifier (a classical computer vision technique)
- **Cascade File**: `haarcascade_frontalface_default.xml`
- **Auto-download**: The code will download this file automatically if you don't have it
- **Limitations**: Works great for frontal faces, but struggles with side profiles

### Mask Classification

- **Model**: CNN using MobileNetV2 as the backbone
- **Input**: 224×224 RGB images (normalized to values between 0 and 1)
- **Output**: Probability scores for 2 classes (uses Softmax)
- **Confidence Threshold**: 0.5 (we only show predictions we're at least 50% sure about)

### How It All Works Together

1. **Face Detection**: Find all faces in the image/video frame using Haar Cascade
2. **ROI Extraction**: Cut out just the face regions
3. **Preprocessing**: Resize each face to 224×224 and normalize the pixels
4. **Classification**: Run through our trained model to predict mask or no mask (optionally also try template matching)
5. **Visualization**: Draw colored boxes and labels on the image

## ⚙️ Configuration

You can adjust various settings by editing `config.py`:

```python
# Model settings
IMG_SIZE = 224              # Input image size (224x224 is standard for transfer learning)
BATCH_SIZE = 32             # How many images to process at once
EPOCHS = 20                 # How many times to go through the dataset
LEARNING_RATE = 0.001       # Starting learning rate

# How to split the data
TRAIN_SPLIT = 0.8           # 80% for training
VAL_SPLIT = 0.1             # 10% for validation
TEST_SPLIT = 0.1            # 10% for testing

# Detection settings
CONFIDENCE_THRESHOLD = 0.5  # Only show predictions above 50% confidence

# Box colors (BGR format for OpenCV)
COLOR_WITH_MASK = (0, 255, 0)      # Green
COLOR_WITHOUT_MASK = (0, 0, 255)   # Red

# Template matching settings (optional)
TEMPLATE_DIR = "templates"
WITH_MASK_TEMPLATE = "templates/with_mask_template.png"
WITHOUT_MASK_TEMPLATE = "templates/without_mask_template.png"
TEMPLATE_METHOD = "TM_CCOEFF_NORMED"
```

## 🐛 Troubleshooting

### Model Not Found Error

```
Error: Model not found at models/face_mask_detector.h5
```

**Fix**: You need to train the model first! Run `python train.py`

### Webcam Won't Open

```
Error: Could not open webcam
```

**Fixes to try**:
- Make sure your webcam is actually connected
- Try changing the camera index (0, 1, or 2) in `detect_realtime.py`
- On Linux, you might need to install `v4l-utils`

### Out of Memory Error

Running out of RAM during training?

**Try these**:
- Reduce batch size in `config.py` (try 16 or 8 instead of 32)
- Reduce image size in `config.py` (try 128 or 160 instead of 224)
- Use a smaller subset of the dataset for testing

### Import Errors

Missing packages?

**Fix**: Install everything you need:
```bash
pip install -r requirements.txt
```

### Haar Cascade File Not Found

The script should download this automatically, but if it doesn't:
- Check your internet connection
- Or manually download from: https://github.com/opencv/opencv/blob/master/data/haarcascades/haarcascade_frontalface_default.xml
- Put it in the project root folder

### Low FPS in Real-time Detection

Is it running slowly?

**Try these fixes**:
- Use a GPU if you have one (way faster!)
- Reduce the webcam resolution in `detect_realtime.py`
- Close other programs to free up resources

## 📝 Notes

Some important things to remember:

- **Pre-trained models**: Both Haar Cascade (for finding faces) and MobileNetV2 (for feature extraction) come pre-trained. We're not training them from scratch!
- **What you actually train**: Only the top classification layers (~2.2M parameters) get trained on your mask dataset during that ~1 hour training session
- **Why it's fast**: Training takes ~1 hour instead of days because we're using transfer learning - MobileNetV2's 3.5M parameters stay frozen with their ImageNet knowledge
- The Haar Cascade file downloads automatically the first time you run the code
- Make sure you have a webcam if you want to try real-time detection
- For faster training, use a GPU with CUDA support (NVIDIA GPU)
- Training history and metrics get saved to the `results/` folder for easy access
- To use template matching for comparison, run `python create_templates.py` first, or manually place template images in the `templates/` directory

## 🎯 Future Improvements

Ideas for making this even better:

- [ ] Use MTCNN instead of Haar Cascade for better face detection (especially for side profiles)
- [ ] Add support for processing video files (not just live webcam)
- [ ] Create a web interface using Flask or FastAPI
- [ ] Add batch processing for multiple images at once
- [ ] Convert to TensorFlow Lite for mobile apps
- [ ] Deploy on edge devices (Raspberry Pi, Jetson Nano)
- [ ] Classify different types of masks (surgical, N95, cloth, etc.)

## 📚 Additional Resources

- [OpenCV Documentation](https://docs.opencv.org/)
- [TensorFlow Documentation](https://www.tensorflow.org/)
- [Keras Documentation](https://keras.io/)
- [MobileNetV2 Paper](https://arxiv.org/abs/1801.04381)

## 📄 License

This project is for educational purposes.

---

## 🎓 What You'll Learn

Working through this project will teach you about:

1. **Data Preprocessing**: How to load, split, and augment image datasets
2. **Transfer Learning**: Using pre-trained models instead of starting from scratch
3. **Face Detection**: Classic computer vision with Haar Cascade
4. **Real-time Processing**: Integrating webcam feeds with OpenCV
5. **Model Training**: Callbacks, early stopping, learning rate scheduling
6. **Complete CV Pipeline**: Building an end-to-end computer vision system

---

Made with effort for my computer vision course! Hope you find it useful. 😊
