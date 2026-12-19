import os
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import config

# Set styling
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.sans-serif'] = 'Arial'
plt.rcParams['axes.edgecolor'] = '#cccccc'

def generate_all_evaluation_figures():
    res_path = os.path.join(config.OUTPUT_DIR, "results.json")
    if not os.path.exists(res_path):
        print(f"Error: {res_path} not found. Run train.py first.")
        return

    with open(res_path, "r") as f:
        results = json.load(f)

    print("Generating comprehensive evaluation figures...")

    # -----------------------------------------------------------
    # 1. Model Comparison: ML Baseline (SVM, RF) vs CNN vs CRNN
    # Answers UTS Question 1
    # -----------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 5))
    models = ['SVM (RBF)', 'Random Forest', '2D-CNN', 'CRNN (CNN+GRU)']
    accs = [
        results['ml_baseline']['svm_acc'] * 100,
        results['ml_baseline']['rf_acc'] * 100,
        results['cnn']['test_acc'] * 100,
        results['crnn']['test_acc'] * 100
    ]
    colors = ['#7f8c8d', '#95a5a6', '#2980b9', '#27ae60']
    bars = ax.bar(models, accs, color=colors, width=0.55, edgecolor='black', linewidth=1)
    ax.set_ylim(0, 105)
    ax.set_ylabel('Test Accuracy (%)', fontsize=12, fontweight='bold')
    ax.set_title('Perbandingan Performa: Classical ML vs Deep Learning\n(Spoken Digit Recognition)', fontsize=13, fontweight='bold')
    
    for bar in bars:
        h = bar.get_height()
        ax.annotate(f'{h:.2f}%',
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 4), textcoords="offset points",
                    ha='center', va='bottom', fontsize=11, fontweight='bold')

    plt.tight_layout()
    comp_path = os.path.join(config.FIGURES_DIR, "model_comparison.png")
    plt.savefig(comp_path, dpi=300)
    plt.close()
    print(f"  Saved: {comp_path}")

    # -----------------------------------------------------------
    # 2. Training vs Validation Curves (CNN)
    # Answers UTS Question 5 (Proof of Generalization vs Overfitting)
    # -----------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    epochs = range(1, len(results['cnn']['history']['train_loss']) + 1)
    
    # Loss Curve
    ax1.plot(epochs, results['cnn']['history']['train_loss'], 'b-o', label='Training Loss', linewidth=2, markersize=4)
    ax1.plot(epochs, results['cnn']['history']['val_loss'], 'r--s', label='Validation Loss', linewidth=2, markersize=4)
    ax1.set_xlabel('Epoch', fontsize=11, fontweight='bold')
    ax1.set_ylabel('Cross-Entropy Loss', fontsize=11, fontweight='bold')
    ax1.set_title('Kurva Loss (Training vs Validation)\nBukti Konvergensi & Mencegah Overfitting', fontsize=12, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, linestyle='--', alpha=0.6)

    # Accuracy Curve
    ax2.plot(epochs, [a * 100 for a in results['cnn']['history']['train_acc']], 'b-o', label='Training Accuracy', linewidth=2, markersize=4)
    ax2.plot(epochs, [a * 100 for a in results['cnn']['history']['val_acc']], 'g--^', label='Validation Accuracy', linewidth=2, markersize=4)
    ax2.set_xlabel('Epoch', fontsize=11, fontweight='bold')
    ax2.set_ylabel('Accuracy (%)', fontsize=11, fontweight='bold')
    ax2.set_title('Kurva Akurasi (Training vs Validation)\nGeneralization Gap Terjaga Stabil', fontsize=12, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, linestyle='--', alpha=0.6)

    plt.tight_layout()
    curve_path = os.path.join(config.FIGURES_DIR, "train_val_curves_cnn.png")
    plt.savefig(curve_path, dpi=300)
    plt.close()
    print(f"  Saved: {curve_path}")

    # -----------------------------------------------------------
    # 3. Confusion Matrix 10x10 for CNN
    # -----------------------------------------------------------
    y_true = np.array(results['cnn']['targets'])
    y_pred = np.array(results['cnn']['preds'])
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    fig, ax = plt.subplots(figsize=(8, 7))
    sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=config.DIGIT_NAMES, yticklabels=config.DIGIT_NAMES,
                cbar_kws={'label': 'Normalized Accuracy'}, ax=ax)
    ax.set_xlabel('Predicted Digit Label', fontsize=12, fontweight='bold')
    ax.set_ylabel('True Digit Label', fontsize=12, fontweight='bold')
    ax.set_title(f'Confusion Matrix 2D-CNN (Test Accuracy: {results["cnn"]["test_acc"]*100:.2f}%)\n10 Kelas Digit (0 - 9)', fontsize=13, fontweight='bold')
    
    plt.tight_layout()
    cm_path = os.path.join(config.FIGURES_DIR, "confusion_matrix_cnn.png")
    plt.savefig(cm_path, dpi=300)
    plt.close()
    print(f"  Saved: {cm_path}")

    # -----------------------------------------------------------
    # 4. Activation Function Ablation Study
    # Answers UTS Question 3
    # -----------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    act_data = results['activation_ablation']
    acts = list(act_data.keys())
    act_accs = [act_data[a]['test_acc'] * 100 for a in acts]
    act_labels = [a.upper().replace('_', ' ') for a in acts]

    bars = ax1.bar(act_labels, act_accs, color=['#3498db', '#1abc9c', '#e74c3c'], width=0.5, edgecolor='black')
    ax1.set_ylim(0, 105)
    ax1.set_ylabel('Test Accuracy (%)', fontsize=11, fontweight='bold')
    ax1.set_title('Perbandingan Akurasi Berdasarkan Fungsi Aktivasi\n(ReLU vs LeakyReLU vs Tanh)', fontsize=12, fontweight='bold')
    for bar in bars:
        h = bar.get_height()
        ax1.annotate(f'{h:.2f}%',
                     xy=(bar.get_x() + bar.get_width() / 2, h),
                     xytext=(0, 4), textcoords="offset points",
                     ha='center', va='bottom', fontsize=11, fontweight='bold')

    # Convergence speed curves (Train Loss)
    epochs_act = range(1, len(act_data['relu']['train_loss_curve']) + 1)
    ax2.plot(epochs_act, act_data['relu']['train_loss_curve'], 'b-o', label='ReLU (Cepat Konvergen, Non-linear)', linewidth=2)
    ax2.plot(epochs_act, act_data['leaky_relu']['train_loss_curve'], 'g--s', label='LeakyReLU (No Dying ReLU)', linewidth=2)
    ax2.plot(epochs_act, act_data['tanh']['train_loss_curve'], 'r-.^', label='Tanh (Slower / Saturation Gradient)', linewidth=2)
    ax2.set_xlabel('Epoch', fontsize=11, fontweight='bold')
    ax2.set_ylabel('Training Loss', fontsize=11, fontweight='bold')
    ax2.set_title('Kecepatan Konvergensi Training Loss Antar Aktivasi\n(Bukti Keunggulan ReLU)', fontsize=12, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, linestyle='--', alpha=0.6)

    plt.tight_layout()
    act_path = os.path.join(config.FIGURES_DIR, "activation_comparison.png")
    plt.savefig(act_path, dpi=300)
    plt.close()
    print(f"  Saved: {act_path}")

    # -----------------------------------------------------------
    # 5. Class Imbalance Impact & Mitigation
    # Answers UTS Question 4
    # -----------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9, 5))
    imb = results['imbalance_experiment']
    
    categories = ['Minority Digits (0,1,2) Recall', 'Majority Digits (3-9) Recall', 'Overall Test Accuracy']
    case_a = [
        imb['raw_imbalance']['minority_recall'] * 100,
        imb['raw_imbalance']['majority_recall'] * 100,
        imb['raw_imbalance']['overall_acc'] * 100
    ]
    case_b = [
        imb['mitigated_imbalance']['minority_recall'] * 100,
        imb['mitigated_imbalance']['majority_recall'] * 100,
        imb['mitigated_imbalance']['overall_acc'] * 100
    ]

    x = np.arange(len(categories))
    w = 0.35
    rects1 = ax.bar(x - w/2, case_a, w, label='Tanpa Solusi (Imbalanced Raw)', color='#e74c3c', edgecolor='black')
    rects2 = ax.bar(x + w/2, case_b, w, label='Dengan Solusi (Weighted Loss + Augmentation)', color='#2ecc71', edgecolor='black')

    ax.set_ylabel('Performa (%)', fontsize=11, fontweight='bold')
    ax.set_title('Dampak Data Imbalance dan Efektivitas Solusi\n(Weighted CrossEntropy + Audio Augmentation)', fontsize=13, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=10, fontweight='bold')
    ax.set_ylim(0, 115)
    ax.legend(fontsize=11)

    for r in rects1:
        h = r.get_height()
        ax.annotate(f'{h:.1f}%', xy=(r.get_x() + r.get_width()/2, h),
                    xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=10)
    for r in rects2:
        h = r.get_height()
        ax.annotate(f'{h:.1f}%', xy=(r.get_x() + r.get_width()/2, h),
                    xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=10, fontweight='bold')

    plt.tight_layout()
    imb_path = os.path.join(config.FIGURES_DIR, "imbalance_solution.png")
    plt.savefig(imb_path, dpi=300)
    plt.close()
    print(f"  Saved: {imb_path}")

    # Generate Text Classification Report
    cr = classification_report(y_true, y_pred, target_names=config.DIGIT_NAMES, digits=4)
    with open(os.path.join(config.OUTPUT_DIR, "classification_report.txt"), "w") as f:
        f.write("CLASSIFICATION REPORT - 2D CNN (AUDIO-MNIST / FSDD)\n")
        f.write("=" * 60 + "\n")
        f.write(cr)
    print("All evaluation artifacts successfully generated!")

if __name__ == "__main__":
    generate_all_evaluation_figures()

