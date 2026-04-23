"""
Training Script for Face Mask Detection Model

This script trains the model on your dataset.
Just run: python train.py
"""

import os
import tensorflow as tf
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, CSVLogger
import config
from src.data_preprocessing import get_data_generators_from_directory
from src.model import build_model


def train_model():
    """
    Main training function
    
    We use generators to load images on-the-fly instead of loading
    everything into memory at once. Much more memory efficient!
    """
    print("=" * 60)
    print("Face Mask Detection - Model Training")
    print("=" * 60)
    
    # Create models directory if it doesn't exist
    os.makedirs(config.MODEL_DIR, exist_ok=True)
    
    # Create results directory for output files
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    
    # Create data generators (loads images on-the-fly to save memory)
    print("\n[1/4] Creating data generators...")
    print("(Using memory-efficient generators - images loaded as needed)")
    train_generator, val_generator, test_generator = get_data_generators_from_directory()
    
    # Build model
    print("\n[2/4] Building model...")
    model = build_model()
    model.summary()
    
    # Setup callbacks (these help during training)
    print("\n[3/4] Setting up callbacks...")
    callbacks = [
        # Save the best model automatically
        ModelCheckpoint(
            config.MODEL_PATH,
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        ),
        # Stop early if we're not improving
        EarlyStopping(
            monitor='val_loss',
            patience=5,
            restore_best_weights=True,
            verbose=1
        ),
        # Reduce learning rate when we plateau
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=3,
            min_lr=0.00001,
            verbose=1
        ),
        # Log everything to CSV
        CSVLogger(os.path.join(config.RESULTS_DIR, 'training_history.csv'), append=False)
    ]
    
    # Calculate how many steps per epoch
    steps_per_epoch = train_generator.samples // config.BATCH_SIZE
    validation_steps = val_generator.samples // config.BATCH_SIZE
    
    # Let's train!
    print("\n[4/4] Training model...")
    print(f"Steps per epoch: {steps_per_epoch}")
    print(f"Validation steps: {validation_steps}")
    print(f"Epochs: {config.EPOCHS}")
    print("-" * 60)
    
    history = model.fit(
        train_generator,
        steps_per_epoch=steps_per_epoch,
        epochs=config.EPOCHS,
        validation_data=val_generator,
        validation_steps=validation_steps,
        callbacks=callbacks,
        verbose=1
    )
    
    # Let's see how well we did on the test set
    print("\n" + "=" * 60)
    print("Evaluating on test set...")
    test_steps = test_generator.samples // config.BATCH_SIZE
    test_loss, test_accuracy = model.evaluate(test_generator, steps=test_steps, verbose=1)
    print(f"\nTest Accuracy: {test_accuracy:.4f}")
    print(f"Test Loss: {test_loss:.4f}")
    
    # Save the final model
    final_model_path = config.MODEL_PATH.replace('.h5', '_final.h5')
    model.save(final_model_path)
    print(f"\nModel saved to: {final_model_path}")
    print("=" * 60)
    print("Training completed!")
    
    return history, model


if __name__ == "__main__":
    # Set GPU memory growth if you have a GPU (prevents memory errors)
    gpus = tf.config.experimental.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError as e:
            print(e)
    
    # Start training!
    history, model = train_model()

