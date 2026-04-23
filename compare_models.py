"""
Comparison Script

This script evaluates and compares MobileNetV2 CNN vs template-matching
on the test data, showing metrics like accuracy, error rate, and confidence.
"""

import argparse
import math
import os
from typing import Dict, Any, Tuple

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, classification_report
from tensorflow import keras

import config
from src.data_preprocessing import get_data_generators_from_directory
from src.template_matching import TemplateMatcher


def _rgb_batch_to_bgr_images(batch: np.ndarray) -> np.ndarray:
    """
    Convert normalized RGB batch (float32 [0,1]) to uint8 BGR images
    for use with template matching.
    """
    batch_uint8 = np.clip(batch * 255.0, 0, 255).astype(np.uint8)
    return np.array([cv2.cvtColor(img, cv2.COLOR_RGB2BGR) for img in batch_uint8])


def calculate_detailed_metrics(true_labels: np.ndarray, predictions: np.ndarray, 
                              class_labels: list, model_name: str) -> pd.DataFrame:
    """
    Calculate comprehensive metrics including confusion matrix values,
    precision, recall, F1-score, and more.
    """
    from sklearn.metrics import precision_score, recall_score, f1_score
    
    # Confusion matrix
    cm = confusion_matrix(true_labels, predictions, labels=[0, 1])
    
    # Extract TP, FP, TN, FN for each class
    # Class 0 (With Mask)
    tp_0 = cm[0, 0]  # True Positive: predicted With Mask, actually With Mask
    fn_0 = cm[0, 1]  # False Negative: predicted Without Mask, actually With Mask
    fp_0 = cm[1, 0]  # False Positive: predicted With Mask, actually Without Mask
    tn_0 = cm[1, 1]  # True Negative: predicted Without Mask, actually Without Mask
    
    # Class 1 (Without Mask)
    tp_1 = cm[1, 1]  # True Positive: predicted Without Mask, actually Without Mask
    fn_1 = cm[1, 0]  # False Negative: predicted With Mask, actually Without Mask
    fp_1 = cm[0, 1]  # False Positive: predicted Without Mask, actually With Mask
    tn_1 = cm[0, 0]  # True Negative: predicted With Mask, actually Without Mask
    
    # Calculate metrics for each class
    precision_0 = precision_score(true_labels, predictions, labels=[0, 1], pos_label=0, zero_division=0)
    recall_0 = recall_score(true_labels, predictions, labels=[0, 1], pos_label=0, zero_division=0)
    f1_0 = f1_score(true_labels, predictions, labels=[0, 1], pos_label=0, zero_division=0)
    support_0 = int(np.sum(true_labels == 0))
    
    precision_1 = precision_score(true_labels, predictions, labels=[0, 1], pos_label=1, zero_division=0)
    recall_1 = recall_score(true_labels, predictions, labels=[0, 1], pos_label=1, zero_division=0)
    f1_1 = f1_score(true_labels, predictions, labels=[0, 1], pos_label=1, zero_division=0)
    support_1 = int(np.sum(true_labels == 1))
    
    # Overall metrics
    accuracy = (tp_0 + tp_1) / (tp_0 + tn_0 + fp_0 + fn_0) if (tp_0 + tn_0 + fp_0 + fn_0) > 0 else 0.0
    macro_precision = (precision_0 + precision_1) / 2
    macro_recall = (recall_0 + recall_1) / 2
    macro_f1 = (f1_0 + f1_1) / 2
    total_samples = len(true_labels)
    
    # Build essential metrics table
    metrics_data = {
        'Metric': [
            # Confusion Matrix - Class 0 (With Mask)
            'True Positive (With Mask)',
            'False Positive (With Mask)',
            'True Negative (With Mask)',
            'False Negative (With Mask)',
            # Confusion Matrix - Class 1 (Without Mask)
            'True Positive (Without Mask)',
            'False Positive (Without Mask)',
            'True Negative (Without Mask)',
            'False Negative (Without Mask)',
            # Class 0 Metrics
            'Precision (With Mask)',
            'Recall (With Mask)',
            'F1-Score (With Mask)',
            'Support (With Mask)',
            # Class 1 Metrics
            'Precision (Without Mask)',
            'Recall (Without Mask)',
            'F1-Score (Without Mask)',
            'Support (Without Mask)',
            # Overall Metrics
            'Accuracy',
            'Macro Avg Precision',
            'Macro Avg Recall',
            'Macro Avg F1-Score',
            'Total Samples',
        ],
        'Value': [
            tp_0, fp_0, tn_0, fn_0,
            tp_1, fp_1, tn_1, fn_1,
            precision_0, recall_0, f1_0, support_0,
            precision_1, recall_1, f1_1, support_1,
            accuracy, macro_precision, macro_recall, macro_f1,
            total_samples,
        ]
    }
    
    df = pd.DataFrame(metrics_data)
    return df


def evaluate_models(output_csv: str | None = None, confusion_matrix_dir: str | None = None) -> pd.DataFrame:
    if not os.path.exists(config.MODEL_PATH):
        raise FileNotFoundError(
            f"Trained model not found at '{config.MODEL_PATH}'. "
            "Train the model first via `python train.py`."
        )

    # Ensure data generators exist / are prepared
    _, _, test_generator = get_data_generators_from_directory()
    test_generator.reset()

    cnn_model = keras.models.load_model(config.MODEL_PATH)
    template_matcher = TemplateMatcher()

    steps = math.ceil(test_generator.samples / config.BATCH_SIZE)

    # Collect all predictions and true labels for confusion matrices
    all_true_labels = []
    all_cnn_predictions = []
    all_tm_predictions = []

    stats: Dict[str, Dict[str, Any]] = {
        "MobileNetV2": {
            "correct": 0,
            "total": 0,
            "conf_correct_sum": 0.0,
            "conf_incorrect_sum": 0.0,
            "incorrect": 0,
        },
        "Template Matching": {
            "correct": 0,
            "total": 0,
            "conf_correct_sum": 0.0,
            "conf_incorrect_sum": 0.0,
            "incorrect": 0,
        },
    }

    for _ in range(steps):
        try:
            batch_images, batch_labels = next(test_generator)
        except StopIteration:
            break

        batch_size = batch_images.shape[0]
        true_classes = np.argmax(batch_labels, axis=1)

        # CNN predictions
        cnn_preds = cnn_model.predict(batch_images, verbose=0)
        cnn_classes = np.argmax(cnn_preds, axis=1)
        cnn_confidences = np.max(cnn_preds, axis=1)

        # Template predictions
        bgr_images = _rgb_batch_to_bgr_images(batch_images)
        tm_classes = []
        tm_confidences = []
        for img in bgr_images:
            pred_class, with_score, without_score = template_matcher.compare(img)
            tm_classes.append(pred_class)
            tm_confidences.append(with_score if pred_class == 0 else without_score)
        tm_classes = np.array(tm_classes)
        tm_confidences = np.array(tm_confidences)

        # Collect for confusion matrices
        all_true_labels.extend(true_classes.tolist())
        all_cnn_predictions.extend(cnn_classes.tolist())
        all_tm_predictions.extend(tm_classes.tolist())

        # Update stats
        for name, pred_classes, confidences in [
            ("MobileNetV2", cnn_classes, cnn_confidences),
            ("Template Matching", tm_classes, tm_confidences),
        ]:
            stats[name]["total"] += batch_size
            correct_mask = pred_classes == true_classes
            incorrect_mask = ~correct_mask

            stats[name]["correct"] += int(np.sum(correct_mask))
            stats[name]["incorrect"] += int(np.sum(incorrect_mask))

            if np.any(correct_mask):
                stats[name]["conf_correct_sum"] += float(np.sum(confidences[correct_mask]))
            if np.any(incorrect_mask):
                stats[name]["conf_incorrect_sum"] += float(np.sum(confidences[incorrect_mask]))

    rows = []
    for name, s in stats.items():
        accuracy = s["correct"] / s["total"] if s["total"] else 0.0
        error_rate = 1.0 - accuracy
        avg_conf_correct = (
            s["conf_correct_sum"] / s["correct"] if s["correct"] else float("nan")
        )
        avg_conf_incorrect = (
            s["conf_incorrect_sum"] / s["incorrect"] if s["incorrect"] else float("nan")
        )
        rows.append(
            {
                "Model": name,
                "Samples": s["total"],
                "Accuracy": accuracy,
                "Error Rate": error_rate,
                "Avg Confidence (Correct)": avg_conf_correct,
                "Avg Confidence (Incorrect)": avg_conf_incorrect,
            }
        )

    df = pd.DataFrame(rows)
    if output_csv:
        df.to_csv(output_csv, index=False)
        print(f"\nSaved comparison table to {output_csv}")

    print("\nModel Comparison (Test Split):")
    print(df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # Generate confusion matrices
    all_true_labels = np.array(all_true_labels)
    all_cnn_predictions = np.array(all_cnn_predictions)
    all_tm_predictions = np.array(all_tm_predictions)

    # Class labels: 0 = With Mask, 1 = Without Mask
    class_labels = ["With Mask", "Without Mask"]

    # Generate confusion matrices
    cnn_cm = confusion_matrix(all_true_labels, all_cnn_predictions, labels=[0, 1])
    tm_cm = confusion_matrix(all_true_labels, all_tm_predictions, labels=[0, 1])

    # Create DataFrames for confusion matrices
    cnn_cm_df = pd.DataFrame(
        cnn_cm,
        index=[f"True {label}" for label in class_labels],
        columns=[f"Predicted {label}" for label in class_labels]
    )
    tm_cm_df = pd.DataFrame(
        tm_cm,
        index=[f"True {label}" for label in class_labels],
        columns=[f"Predicted {label}" for label in class_labels]
    )

    # Calculate detailed metrics for both models
    cnn_metrics_df = calculate_detailed_metrics(all_true_labels, all_cnn_predictions, class_labels, "MobileNetV2")
    tm_metrics_df = calculate_detailed_metrics(all_true_labels, all_tm_predictions, class_labels, "Template Matching")
    
    # Combine confusion matrix and detailed metrics into single files
    # Add a separator row and combine confusion matrix with metrics
    separator_row = pd.DataFrame([['---', '---']], columns=['Metric', 'Value'])
    
    # For confusion matrix, convert to the same format as metrics
    # Use array indexing since cnn_cm and tm_cm are numpy arrays
    cnn_cm_flat = pd.DataFrame({
        'Metric': [
            'Confusion Matrix - Predicted With Mask / True With Mask',
            'Confusion Matrix - Predicted Without Mask / True With Mask',
            'Confusion Matrix - Predicted With Mask / True Without Mask',
            'Confusion Matrix - Predicted Without Mask / True Without Mask'
        ],
        'Value': [
            int(cnn_cm[0, 0]),  # TP With Mask
            int(cnn_cm[0, 1]),  # FN With Mask
            int(cnn_cm[1, 0]),  # FP With Mask
            int(cnn_cm[1, 1])   # TP Without Mask
        ]
    })
    
    tm_cm_flat = pd.DataFrame({
        'Metric': [
            'Confusion Matrix - Predicted With Mask / True With Mask',
            'Confusion Matrix - Predicted Without Mask / True With Mask',
            'Confusion Matrix - Predicted With Mask / True Without Mask',
            'Confusion Matrix - Predicted Without Mask / True Without Mask'
        ],
        'Value': [
            int(tm_cm[0, 0]),  # TP With Mask
            int(tm_cm[0, 1]),  # FN With Mask
            int(tm_cm[1, 0]),  # FP With Mask
            int(tm_cm[1, 1])   # TP Without Mask
        ]
    })
    
    # Combine confusion matrix + separator + detailed metrics
    cnn_combined = pd.concat([cnn_cm_flat, separator_row, cnn_metrics_df], ignore_index=True)
    tm_combined = pd.concat([tm_cm_flat, separator_row, tm_metrics_df], ignore_index=True)
    
    # Create results directory if it doesn't exist
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    
    # Save combined files to results directory
    if confusion_matrix_dir:
        os.makedirs(confusion_matrix_dir, exist_ok=True)
        cnn_path = os.path.join(confusion_matrix_dir, "metrics_mobilenetv2.csv")
        tm_path = os.path.join(confusion_matrix_dir, "metrics_template_matching.csv")
        
        cnn_combined.to_csv(cnn_path, index=False)
        tm_combined.to_csv(tm_path, index=False)
        
        print(f"\nCombined metrics files saved:")
        print(f"  - MobileNetV2: {cnn_path}")
        print(f"  - Template Matching: {tm_path}")
    else:
        # Default: save to results directory
        cnn_path = os.path.join(config.RESULTS_DIR, "metrics_mobilenetv2.csv")
        tm_path = os.path.join(config.RESULTS_DIR, "metrics_template_matching.csv")
        
        cnn_combined.to_csv(cnn_path, index=False)
        tm_combined.to_csv(tm_path, index=False)
        
        print(f"\nCombined metrics files saved to results directory:")
        print(f"  - {cnn_path}")
        print(f"  - {tm_path}")

    # Print confusion matrices
    print("\n" + "="*60)
    print("Confusion Matrix - MobileNetV2")
    print("="*60)
    print(cnn_cm_df.to_string())
    
    print("\n" + "="*60)
    print("Confusion Matrix - Template Matching")
    print("="*60)
    print(tm_cm_df.to_string())

    # Print classification reports
    print("\n" + "="*60)
    print("Classification Report - MobileNetV2")
    print("="*60)
    print(classification_report(all_true_labels, all_cnn_predictions, 
                                target_names=class_labels, digits=4))
    
    print("\n" + "="*60)
    print("Classification Report - Template Matching")
    print("="*60)
    print(classification_report(all_true_labels, all_tm_predictions, 
                                target_names=class_labels, digits=4))

    # Print detailed metrics tables
    print("\n" + "="*60)
    print("Detailed Metrics Matrix - MobileNetV2")
    print("="*60)
    print(cnn_metrics_df.to_string(index=False, float_format=lambda x: f"{x:.4f}" if isinstance(x, float) else str(x)))
    
    print("\n" + "="*60)
    print("Detailed Metrics Matrix - Template Matching")
    print("="*60)
    print(tm_metrics_df.to_string(index=False, float_format=lambda x: f"{x:.4f}" if isinstance(x, float) else str(x)))

    return df


def main():
    parser = argparse.ArgumentParser(
        description="Compare MobileNetV2 CNN and template matching on the test set."
    )
    parser.add_argument(
        "--output-csv",
        type=str,
        default=None,
        help="Optional path to export the comparison table as CSV.",
    )
    parser.add_argument(
        "--confusion-matrix-dir",
        type=str,
        default=None,
        help="Optional directory to save combined metrics files (confusion matrix + detailed metrics) as CSV. Default: current directory.",
    )
    args = parser.parse_args()
    evaluate_models(args.output_csv, args.confusion_matrix_dir)


if __name__ == "__main__":
    main()

