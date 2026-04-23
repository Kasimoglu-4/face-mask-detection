"""
Model Architecture Module

Defines the CNN model for face mask detection using transfer learning.
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
import config


def build_model():
    """
    Build a CNN model using transfer learning with MobileNetV2
    
    We use MobileNetV2 (pre-trained on ImageNet) as our base and add
    custom layers on top for mask detection.
    
    Returns: Compiled Keras model ready for training
    """
    # Load pre-trained MobileNetV2 (without the top classification layers)
    base_model = MobileNetV2(
        input_shape=(config.IMG_SIZE, config.IMG_SIZE, 3),
        include_top=False,
        weights='imagenet'  # Use ImageNet pre-trained weights
    )
    
    # Freeze the base model so we don't train it (saves time and memory)
    base_model.trainable = False
    
    # Build our custom model on top
    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dropout(0.2),  # Dropout to prevent overfitting
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(2, activation='softmax')  # 2 classes: with_mask, without_mask
    ])
    
    # Compile the model with Adam optimizer
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=config.LEARNING_RATE),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model


def build_simple_cnn():
    """
    Build a simple CNN from scratch (alternative to transfer learning)
    
    This is a simpler model that doesn't use pre-trained weights.
    It will take longer to train and might not be as accurate.
    
    Returns: Compiled Keras model
    """
    model = models.Sequential([
        # First convolutional block
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(config.IMG_SIZE, config.IMG_SIZE, 3)),
        layers.MaxPooling2D(2, 2),
        
        # Second convolutional block
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D(2, 2),
        
        # Third convolutional block
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.MaxPooling2D(2, 2),
        
        # Fourth convolutional block
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.MaxPooling2D(2, 2),
        
        # Flatten and fully connected layers
        layers.Flatten(),
        layers.Dropout(0.5),
        layers.Dense(512, activation='relu'),
        layers.Dense(2, activation='softmax')
    ])
    
    # Compile the model
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=config.LEARNING_RATE),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model


def load_saved_model(model_path):
    """
    Load a previously trained model from disk
    
    Args:
        model_path: Path to the saved model file (.h5)
    Returns: Loaded Keras model
    """
    return keras.models.load_model(model_path)


if __name__ == "__main__":
    # Test the model creation
    print("Building model...")
    model = build_model()
    model.summary()
    print("\nModel created successfully!")

