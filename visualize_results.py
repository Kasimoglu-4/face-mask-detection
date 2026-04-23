"""
Results Visualization Script

Generates nice-looking graphs from training and evaluation results.

Usage: python visualize_results.py
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

# Set style for prettier plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10

# Create output directory for our visualizations
OUTPUT_DIR = "visualizations"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def plot_training_history():
    """Create plots showing training and validation accuracy/loss over epochs"""
    print("Generating training history plots...")
    
    # Read training history from results directory
    history_path = os.path.join('results', 'training_history.csv')
    if not os.path.exists(history_path):
        # Fallback to old location if file doesn't exist in results
        history_path = 'training_history.csv'
    
    history = pd.read_csv(history_path)
    
    # Create figure with 2 subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Plot 1: Accuracy
    ax1.plot(history['epoch'], history['accuracy'], 'o-', label='Training Accuracy', linewidth=2, markersize=8)
    ax1.plot(history['epoch'], history['val_accuracy'], 's-', label='Validation Accuracy', linewidth=2, markersize=8)
    ax1.set_xlabel('Epoch', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Accuracy', fontsize=12, fontweight='bold')
    ax1.set_title('Model Accuracy Over Training Epochs', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim([0.9, 1.0])
    
    # Plot 2: Loss
    ax2.plot(history['epoch'], history['loss'], 'o-', label='Training Loss', linewidth=2, markersize=8, color='orange')
    ax2.plot(history['epoch'], history['val_loss'], 's-', label='Validation Loss', linewidth=2, markersize=8, color='red')
    ax2.set_xlabel('Epoch', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Loss', fontsize=12, fontweight='bold')
    ax2.set_title('Model Loss Over Training Epochs', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/training_history.png', dpi=300, bbox_inches='tight')
    print(f"  [OK] Saved: {OUTPUT_DIR}/training_history.png")
    plt.close()


def plot_model_comparison():
    """Compare MobileNetV2 vs Template Matching side-by-side"""
    print("Generating model comparison plot...")
    
    # Read metrics from results directory
    mobilenet_path = os.path.join('results', 'metrics_mobilenetv2.csv')
    template_path = os.path.join('results', 'metrics_template_matching.csv')
    
    # Fallback to old location if files don't exist in results
    if not os.path.exists(mobilenet_path):
        mobilenet_path = 'metrics_mobilenetv2.csv'
    if not os.path.exists(template_path):
        template_path = 'metrics_template_matching.csv'
    
    mobilenet = pd.read_csv(mobilenet_path)
    template = pd.read_csv(template_path)
    
    # Extract key metrics
    metrics = ['Accuracy', 'Macro Avg Precision', 'Macro Avg Recall', 'Macro Avg F1-Score']
    
    mobilenet_values = []
    template_values = []
    
    for metric in metrics:
        mobilenet_values.append(float(mobilenet[mobilenet['Metric'] == metric]['Value'].values[0]))
        template_values.append(float(template[template['Metric'] == metric]['Value'].values[0]))
    
    # Create bar plot
    x = np.arange(len(metrics))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(12, 7))
    bars1 = ax.bar(x - width/2, mobilenet_values, width, label='MobileNetV2 (CNN)', color='#2ecc71', alpha=0.8)
    bars2 = ax.bar(x + width/2, template_values, width, label='Template Matching', color='#e74c3c', alpha=0.8)
    
    # Customize plot
    ax.set_xlabel('Metrics', fontsize=13, fontweight='bold')
    ax.set_ylabel('Score', fontsize=13, fontweight='bold')
    ax.set_title('MobileNetV2 vs Template Matching: Performance Comparison', fontsize=15, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=11)
    ax.legend(fontsize=12)
    ax.set_ylim([0, 1.1])
    ax.grid(True, axis='y', alpha=0.3)
    
    # Add value labels on bars
    def add_value_labels(bars):
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.1%}',
                   ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    add_value_labels(bars1)
    add_value_labels(bars2)
    
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/model_comparison.png', dpi=300, bbox_inches='tight')
    print(f"  [OK] Saved: {OUTPUT_DIR}/model_comparison.png")
    plt.close()


def plot_confusion_matrices():
    """Create heatmap visualizations of confusion matrices for both models"""
    print("Generating confusion matrix heatmaps...")
    
    # Read metrics from results directory
    mobilenet_path = os.path.join('results', 'metrics_mobilenetv2.csv')
    template_path = os.path.join('results', 'metrics_template_matching.csv')
    
    # Fallback to old location if files don't exist in results
    if not os.path.exists(mobilenet_path):
        mobilenet_path = 'metrics_mobilenetv2.csv'
    if not os.path.exists(template_path):
        template_path = 'metrics_template_matching.csv'
    
    mobilenet = pd.read_csv(mobilenet_path)
    template = pd.read_csv(template_path)
    
    def extract_confusion_matrix(df):
        """Extract confusion matrix from metrics dataframe"""
        cm = np.zeros((2, 2))
        cm[0, 0] = float(df[df['Metric'] == 'Confusion Matrix - Predicted With Mask / True With Mask']['Value'].values[0])
        cm[0, 1] = float(df[df['Metric'] == 'Confusion Matrix - Predicted Without Mask / True With Mask']['Value'].values[0])
        cm[1, 0] = float(df[df['Metric'] == 'Confusion Matrix - Predicted With Mask / True Without Mask']['Value'].values[0])
        cm[1, 1] = float(df[df['Metric'] == 'Confusion Matrix - Predicted Without Mask / True Without Mask']['Value'].values[0])
        return cm
    
    cm_mobilenet = extract_confusion_matrix(mobilenet)
    cm_template = extract_confusion_matrix(template)
    
    # Create figure with 2 subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Plot MobileNetV2 confusion matrix
    sns.heatmap(cm_mobilenet, annot=True, fmt='.0f', cmap='Greens', 
                xticklabels=['With Mask', 'Without Mask'],
                yticklabels=['With Mask', 'Without Mask'],
                ax=ax1, cbar_kws={'label': 'Count'}, linewidths=2, linecolor='white')
    ax1.set_xlabel('Predicted Label', fontsize=12, fontweight='bold')
    ax1.set_ylabel('True Label', fontsize=12, fontweight='bold')
    ax1.set_title('MobileNetV2 Confusion Matrix\n(Accuracy: 98.4%)', fontsize=13, fontweight='bold')
    
    # Plot Template Matching confusion matrix
    sns.heatmap(cm_template, annot=True, fmt='.0f', cmap='Reds',
                xticklabels=['With Mask', 'Without Mask'],
                yticklabels=['With Mask', 'Without Mask'],
                ax=ax2, cbar_kws={'label': 'Count'}, linewidths=2, linecolor='white')
    ax2.set_xlabel('Predicted Label', fontsize=12, fontweight='bold')
    ax2.set_ylabel('True Label', fontsize=12, fontweight='bold')
    ax2.set_title('Template Matching Confusion Matrix\n(Accuracy: 42.7%)', fontsize=13, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/confusion_matrices.png', dpi=300, bbox_inches='tight')
    print(f"  [OK] Saved: {OUTPUT_DIR}/confusion_matrices.png")
    plt.close()


def plot_class_wise_performance():
    """Create plots showing performance metrics for each class separately"""
    print("Generating class-wise performance plot...")
    
    # Read metrics from results directory
    mobilenet_path = os.path.join('results', 'metrics_mobilenetv2.csv')
    template_path = os.path.join('results', 'metrics_template_matching.csv')
    
    # Fallback to old location if files don't exist in results
    if not os.path.exists(mobilenet_path):
        mobilenet_path = 'metrics_mobilenetv2.csv'
    if not os.path.exists(template_path):
        template_path = 'metrics_template_matching.csv'
    
    mobilenet = pd.read_csv(mobilenet_path)
    template = pd.read_csv(template_path)
    
    # Extract class-wise metrics
    classes = ['With Mask', 'Without Mask']
    metrics = ['Precision', 'Recall', 'F1-Score']
    
    # Prepare data
    data = {
        'MobileNetV2': {
            'With Mask': [],
            'Without Mask': []
        },
        'Template Matching': {
            'With Mask': [],
            'Without Mask': []
        }
    }
    
    for metric in metrics:
        # MobileNetV2
        data['MobileNetV2']['With Mask'].append(
            float(mobilenet[mobilenet['Metric'] == f'{metric} (With Mask)']['Value'].values[0])
        )
        data['MobileNetV2']['Without Mask'].append(
            float(mobilenet[mobilenet['Metric'] == f'{metric} (Without Mask)']['Value'].values[0])
        )
        # Template Matching
        data['Template Matching']['With Mask'].append(
            float(template[template['Metric'] == f'{metric} (With Mask)']['Value'].values[0])
        )
        data['Template Matching']['Without Mask'].append(
            float(template[template['Metric'] == f'{metric} (Without Mask)']['Value'].values[0])
        )
    
    # Create subplots for each class
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    x = np.arange(len(metrics))
    width = 0.35
    
    # Plot for "With Mask" class
    bars1 = ax1.bar(x - width/2, data['MobileNetV2']['With Mask'], width, 
                    label='MobileNetV2', color='#3498db', alpha=0.8)
    bars2 = ax1.bar(x + width/2, data['Template Matching']['With Mask'], width,
                    label='Template Matching', color='#e67e22', alpha=0.8)
    ax1.set_xlabel('Metrics', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Score', fontsize=12, fontweight='bold')
    ax1.set_title('Performance: "With Mask" Class', fontsize=13, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics, fontsize=11)
    ax1.legend(fontsize=11)
    ax1.set_ylim([0, 1.1])
    ax1.grid(True, axis='y', alpha=0.3)
    
    # Add value labels
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.2f}',
                    ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    # Plot for "Without Mask" class
    bars3 = ax2.bar(x - width/2, data['MobileNetV2']['Without Mask'], width,
                    label='MobileNetV2', color='#2ecc71', alpha=0.8)
    bars4 = ax2.bar(x + width/2, data['Template Matching']['Without Mask'], width,
                    label='Template Matching', color='#e74c3c', alpha=0.8)
    ax2.set_xlabel('Metrics', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Score', fontsize=12, fontweight='bold')
    ax2.set_title('Performance: "Without Mask" Class', fontsize=13, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(metrics, fontsize=11)
    ax2.legend(fontsize=11)
    ax2.set_ylim([0, 1.1])
    ax2.grid(True, axis='y', alpha=0.3)
    
    # Add value labels
    for bars in [bars3, bars4]:
        for bar in bars:
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.2f}',
                    ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/class_wise_performance.png', dpi=300, bbox_inches='tight')
    print(f"  [OK] Saved: {OUTPUT_DIR}/class_wise_performance.png")
    plt.close()


def plot_all_metrics_summary():
    """Create a comprehensive summary with all important metrics in one figure"""
    print("Generating comprehensive metrics summary...")
    
    # Read training history and metrics from results directory
    history_path = os.path.join('results', 'training_history.csv')
    mobilenet_path = os.path.join('results', 'metrics_mobilenetv2.csv')
    
    # Fallback to old location if files don't exist in results
    if not os.path.exists(history_path):
        history_path = 'training_history.csv'
    if not os.path.exists(mobilenet_path):
        mobilenet_path = 'metrics_mobilenetv2.csv'
    
    history = pd.read_csv(history_path)
    mobilenet = pd.read_csv(mobilenet_path)
    
    # Create figure with multiple subplots
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.3)
    
    # 1. Training Accuracy
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(history['epoch'], history['accuracy'], 'o-', label='Training', linewidth=2)
    ax1.plot(history['epoch'], history['val_accuracy'], 's-', label='Validation', linewidth=2)
    ax1.set_xlabel('Epoch', fontweight='bold')
    ax1.set_ylabel('Accuracy', fontweight='bold')
    ax1.set_title('Training Progress: Accuracy', fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim([0.9, 1.0])
    
    # 2. Training Loss
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(history['epoch'], history['loss'], 'o-', label='Training', linewidth=2, color='orange')
    ax2.plot(history['epoch'], history['val_loss'], 's-', label='Validation', linewidth=2, color='red')
    ax2.set_xlabel('Epoch', fontweight='bold')
    ax2.set_ylabel('Loss', fontweight='bold')
    ax2.set_title('Training Progress: Loss', fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. Final Metrics
    ax3 = fig.add_subplot(gs[0, 2])
    final_metrics = ['Accuracy', 'Precision\n(With Mask)', 'Recall\n(With Mask)', 'F1-Score\n(With Mask)']
    values = [
        float(mobilenet[mobilenet['Metric'] == 'Accuracy']['Value'].values[0]),
        float(mobilenet[mobilenet['Metric'] == 'Precision (With Mask)']['Value'].values[0]),
        float(mobilenet[mobilenet['Metric'] == 'Recall (With Mask)']['Value'].values[0]),
        float(mobilenet[mobilenet['Metric'] == 'F1-Score (With Mask)']['Value'].values[0])
    ]
    bars = ax3.bar(final_metrics, values, color=['#2ecc71', '#3498db', '#9b59b6', '#e74c3c'], alpha=0.8)
    ax3.set_ylabel('Score', fontweight='bold')
    ax3.set_title('Final Model Performance', fontweight='bold')
    ax3.set_ylim([0.95, 1.0])
    ax3.grid(True, axis='y', alpha=0.3)
    for bar in bars:
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}', ha='center', va='bottom', fontweight='bold')
    
    # 4. Confusion Matrix
    ax4 = fig.add_subplot(gs[1, :])
    cm = np.array([
        [370, 3],
        [9, 374]
    ])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['With Mask', 'Without Mask'],
                yticklabels=['With Mask', 'Without Mask'],
                ax=ax4, cbar_kws={'label': 'Count'}, linewidths=2, linecolor='white',
                annot_kws={'size': 14, 'weight': 'bold'})
    ax4.set_xlabel('Predicted Label', fontsize=12, fontweight='bold')
    ax4.set_ylabel('True Label', fontsize=12, fontweight='bold')
    ax4.set_title('MobileNetV2 Final Confusion Matrix (Test Set: 756 samples)', 
                  fontsize=13, fontweight='bold')
    
    # Add overall title
    fig.suptitle('Face Mask Detection: Complete Training & Evaluation Results', 
                 fontsize=16, fontweight='bold', y=0.98)
    
    plt.savefig(f'{OUTPUT_DIR}/complete_summary.png', dpi=300, bbox_inches='tight')
    print(f"  [OK] Saved: {OUTPUT_DIR}/complete_summary.png")
    plt.close()


def main():
    """Generate all visualizations"""
    print("=" * 60)
    print("Face Mask Detection - Results Visualization")
    print("=" * 60)
    print()
    
    try:
        # Generate all the plots
        plot_training_history()
        plot_model_comparison()
        plot_confusion_matrices()
        plot_class_wise_performance()
        plot_all_metrics_summary()
        
        print()
        print("=" * 60)
        print("[SUCCESS] All visualizations generated successfully!")
        print(f"[SUCCESS] Saved to: {OUTPUT_DIR}/ directory")
        print("=" * 60)
        print()
        print("Generated files:")
        print(f"  1. {OUTPUT_DIR}/training_history.png - Training progress over epochs")
        print(f"  2. {OUTPUT_DIR}/model_comparison.png - MobileNetV2 vs Template Matching")
        print(f"  3. {OUTPUT_DIR}/confusion_matrices.png - Confusion matrices for both models")
        print(f"  4. {OUTPUT_DIR}/class_wise_performance.png - Per-class performance metrics")
        print(f"  5. {OUTPUT_DIR}/complete_summary.png - Comprehensive results summary")
        print()
        
    except Exception as e:
        print(f"\n[ERROR] Error generating visualizations: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
