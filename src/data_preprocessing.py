"""
Data Preprocessing Module

Handles loading, splitting, and augmenting the dataset.
Uses generators to avoid loading all images into memory at once.
"""

import os
import shutil
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import config


def get_file_list():
    """
    Get a list of all image files and their labels
    
    Returns: (file_paths, labels) - lists of file paths and their corresponding labels
    """
    file_paths = []
    labels = []
    
    # Get all images with masks
    with_mask_path = config.WITH_MASK_DIR
    if os.path.exists(with_mask_path):
        for img_file in os.listdir(with_mask_path):
            if img_file.lower().endswith(('.jpg', '.jpeg', '.png')):
                file_paths.append(os.path.join(with_mask_path, img_file))
                labels.append(1)  # Label 1 = with mask
    
    # Get all images without masks
    without_mask_path = config.WITHOUT_MASK_DIR
    if os.path.exists(without_mask_path):
        for img_file in os.listdir(without_mask_path):
            if img_file.lower().endswith(('.jpg', '.jpeg', '.png')):
                file_paths.append(os.path.join(without_mask_path, img_file))
                labels.append(0)  # Label 0 = without mask
    
    print(f"Found {len(file_paths)} images")
    print(f"  - With mask: {sum(labels)}")
    print(f"  - Without mask: {len(labels) - sum(labels)}")
    
    return file_paths, labels


def create_train_val_test_split():
    """
    Split files into training, validation, and test sets
    
    This function splits the file paths (not the actual images)
    to use with flow_from_directory which is memory-efficient.
    """
    # Get all file paths and labels
    file_paths, labels = get_file_list()
    
    # First split: separate out training data
    train_files, temp_files, train_labels, temp_labels = train_test_split(
        file_paths, labels,
        test_size=(config.VAL_SPLIT + config.TEST_SPLIT),
        random_state=42,
        stratify=labels  # Keep class balance
    )
    
    # Second split: divide the rest into validation and test
    val_size = config.VAL_SPLIT / (config.VAL_SPLIT + config.TEST_SPLIT)
    val_files, test_files, val_labels, test_labels = train_test_split(
        temp_files, temp_labels,
        test_size=(1 - val_size),
        random_state=42,
        stratify=temp_labels  # Keep class balance
    )
    
    print(f"\nData split:")
    print(f"  - Training: {len(train_files)} images")
    print(f"  - Validation: {len(val_files)} images")
    print(f"  - Testing: {len(test_files)} images")
    
    return train_files, val_files, test_files, train_labels, val_labels, test_labels


def get_data_generators_from_directory():
    """
    Create data generators using flow_from_directory (memory-efficient approach)
    
    This loads images on-the-fly instead of loading everything into memory.
    Much better for large datasets!
    
    Returns: (train_generator, val_generator, test_generator)
    """
    # Create temporary directory structure for train/val/test
    temp_data_dir = "temp_data_split"
    train_dir = os.path.join(temp_data_dir, "train")
    val_dir = os.path.join(temp_data_dir, "validation")
    test_dir = os.path.join(temp_data_dir, "test")
    
    # Create the directories
    for split_dir in [train_dir, val_dir, test_dir]:
        for class_dir in ["with_mask", "without_mask"]:
            os.makedirs(os.path.join(split_dir, class_dir), exist_ok=True)
    
    # Get the file splits
    train_files, val_files, test_files, train_labels, val_labels, test_labels = create_train_val_test_split()
    
    # Copy files to appropriate directories (only if we haven't done this before)
    if not os.path.exists(os.path.join(train_dir, "with_mask", "placeholder.txt")):
        print("\nOrganizing files into train/val/test directories...")
        print("(This only happens once)")
        
        # Copy training files
        for file_path, label in zip(train_files, train_labels):
            filename = os.path.basename(file_path)
            dest_dir = os.path.join(train_dir, "with_mask" if label == 1 else "without_mask")
            shutil.copy2(file_path, os.path.join(dest_dir, filename))
        
        # Copy validation files
        for file_path, label in zip(val_files, val_labels):
            filename = os.path.basename(file_path)
            dest_dir = os.path.join(val_dir, "with_mask" if label == 1 else "without_mask")
            shutil.copy2(file_path, os.path.join(dest_dir, filename))
        
        # Copy test files
        for file_path, label in zip(test_files, test_labels):
            filename = os.path.basename(file_path)
            dest_dir = os.path.join(test_dir, "with_mask" if label == 1 else "without_mask")
            shutil.copy2(file_path, os.path.join(dest_dir, filename))
        
        # Create a marker file so we know we've done this already
        with open(os.path.join(train_dir, "with_mask", "placeholder.txt"), 'w') as f:
            f.write("done")
        
        print("File organization complete!")
    
    # Set up data augmentation for training (helps the model generalize better)
    train_datagen = ImageDataGenerator(
        rescale=1./255,  # Normalize pixel values to [0, 1]
        rotation_range=20,  # Randomly rotate images
        width_shift_range=0.2,  # Randomly shift horizontally
        height_shift_range=0.2,  # Randomly shift vertically
        horizontal_flip=True,  # Randomly flip images
        zoom_range=0.2,  # Randomly zoom in/out
        shear_range=0.2,  # Randomly shear/distort
        fill_mode='nearest'  # Fill in new pixels with nearest values
    )
    
    # No augmentation for validation and test (we want the real data)
    val_datagen = ImageDataGenerator(rescale=1./255)
    test_datagen = ImageDataGenerator(rescale=1./255)
    
    # Create generators
    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=(config.IMG_SIZE, config.IMG_SIZE),
        batch_size=config.BATCH_SIZE,
        class_mode='categorical',
        shuffle=True,
        seed=42
    )
    
    val_generator = val_datagen.flow_from_directory(
        val_dir,
        target_size=(config.IMG_SIZE, config.IMG_SIZE),
        batch_size=config.BATCH_SIZE,
        class_mode='categorical',
        shuffle=False,
        seed=42
    )
    
    test_generator = test_datagen.flow_from_directory(
        test_dir,
        target_size=(config.IMG_SIZE, config.IMG_SIZE),
        batch_size=config.BATCH_SIZE,
        class_mode='categorical',
        shuffle=False,
        seed=42
    )
    
    print(f"\nGenerators created:")
    print(f"  - Training: {train_generator.samples} samples")
    print(f"  - Validation: {val_generator.samples} samples")
    print(f"  - Testing: {test_generator.samples} samples")
    
    return train_generator, val_generator, test_generator


if __name__ == "__main__":
    # Test data generators
    train_gen, val_gen, test_gen = get_data_generators_from_directory()
    print("\nData generators created successfully!")
    print(f"Train samples: {train_gen.samples}")
    print(f"Validation samples: {val_gen.samples}")
    print(f"Test samples: {test_gen.samples}")

