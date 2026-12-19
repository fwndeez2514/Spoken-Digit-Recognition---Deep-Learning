import os
import json
import time
import copy
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from collections import Counter

import config
from dataset import (
    get_audio_metadata, 
    create_stratified_splits, 
    create_imbalanced_train_split,
    SpokenDigitDataset
)
from models import AudioCNN2D, AudioCRNN, train_ml_baseline

def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, labels in loader:
        inputs = inputs.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        _, preds = torch.max(outputs, 1)
        correct += torch.sum(preds == labels.data).item()
        total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc

def evaluate_model(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for inputs, labels in loader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs = model(inputs)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * inputs.size(0)
            _, preds = torch.max(outputs, 1)
            correct += torch.sum(preds == labels.data).item()
            total += labels.size(0)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc, np.array(all_preds), np.array(all_labels)

def train_and_validate(model, train_loader, val_loader, criterion, optimizer, 
                       epochs=config.EPOCHS, device=config.DEVICE, lr_scheduler=None):
    history = {
        "train_loss": [], "train_acc": [],
        "val_loss": [], "val_acc": []
    }
    best_acc = 0.0
    best_model_weights = copy.deepcopy(model.state_dict())

    for epoch in range(epochs):
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, _, _ = evaluate_model(model, val_loader, criterion, device)

        if lr_scheduler is not None:
            lr_scheduler.step(val_loss)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        if val_acc > best_acc:
            best_acc = val_acc
            best_model_weights = copy.deepcopy(model.state_dict())

        if (epoch + 1) % 5 == 0 or epoch == epochs - 1:
            print(f"Epoch [{epoch+1:2d}/{epochs}] | Train Loss: {train_loss:.4f} Acc: {train_acc*100:.2f}% | Val Loss: {val_loss:.4f} Acc: {val_acc*100:.2f}%", flush=True)

    model.load_state_dict(best_model_weights)
    return model, history, best_acc

def run_all_experiments():
    print("=" * 60)
    print("SPOKEN DIGIT RECOGNITION - DEEP LEARNING EXPERIMENTS")
    print("=" * 60)

    device = torch.device(config.DEVICE)
    metadata = get_audio_metadata()
    print(f"Total audio files found: {len(metadata)}")

    # Stratified Splits
    train_meta, val_meta, test_meta = create_stratified_splits(metadata)
    print(f"Dataset split: Train={len(train_meta)}, Val={len(val_meta)}, Test={len(test_meta)}")

    results = {}

    # -------------------------------------------------------------
    # 1. Classical Machine Learning Baseline (UTS Soal 1)
    # -------------------------------------------------------------
    print("\n[1/5] Training Classical ML Baseline (SVM & Random Forest)...")
    ml_res = train_ml_baseline(train_meta, test_meta)
    print(f"  SVM (RBF) Test Accuracy: {ml_res['svm_test_acc']*100:.2f}%")
    print(f"  Random Forest Test Accuracy: {ml_res['rf_test_acc']*100:.2f}%")
    results["ml_baseline"] = {
        "svm_acc": ml_res["svm_test_acc"],
        "rf_acc": ml_res["rf_test_acc"]
    }

    # Prepare PyTorch Datasets & Loaders
    train_ds = SpokenDigitDataset(train_meta, is_train=True, augment=True)
    val_ds = SpokenDigitDataset(val_meta, is_train=False, augment=False)
    test_ds = SpokenDigitDataset(test_meta, is_train=False, augment=False)

    train_loader = DataLoader(train_ds, batch_size=config.BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=config.BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=config.BATCH_SIZE, shuffle=False)

    # -------------------------------------------------------------
    # 2. Main Model: 2D CNN (AudioCNN2D)
    # -------------------------------------------------------------
    print("\n[2/5] Training Main 2D-CNN Model...")
    cnn_model = AudioCNN2D(num_classes=config.NUM_CLASSES, activation="relu").to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(cnn_model.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)

    cnn_model, cnn_history, cnn_best_val = train_and_validate(
        cnn_model, train_loader, val_loader, criterion, optimizer, epochs=25, device=device, lr_scheduler=scheduler
    )
    test_loss, test_acc, cnn_preds, test_labels = evaluate_model(cnn_model, test_loader, criterion, device)
    print(f"  CNN Test Accuracy: {test_acc*100:.2f}%")

    torch.save(cnn_model.state_dict(), os.path.join(config.MODELS_DIR, "best_cnn.pth"))
    results["cnn"] = {
        "history": cnn_history,
        "test_loss": float(test_loss),
        "test_acc": float(test_acc),
        "preds": cnn_preds.tolist(),
        "targets": test_labels.tolist()
    }

    # -------------------------------------------------------------
    # 3. Main Model: CRNN (AudioCRNN)
    # -------------------------------------------------------------
    print("\n[3/5] Training CRNN Model (CNN + BiGRU)...")
    crnn_model = AudioCRNN(num_classes=config.NUM_CLASSES, rnn_hidden=64, num_layers=2).to(device)
    optimizer_crnn = torch.optim.Adam(crnn_model.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY)
    scheduler_crnn = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer_crnn, mode='min', factor=0.5, patience=3)

    crnn_model, crnn_history, crnn_best_val = train_and_validate(
        crnn_model, train_loader, val_loader, criterion, optimizer_crnn, epochs=25, device=device, lr_scheduler=scheduler_crnn
    )
    crnn_test_loss, crnn_test_acc, crnn_preds, _ = evaluate_model(crnn_model, test_loader, criterion, device)
    print(f"  CRNN Test Accuracy: {crnn_test_acc*100:.2f}%")

    torch.save(crnn_model.state_dict(), os.path.join(config.MODELS_DIR, "best_crnn.pth"))
    results["crnn"] = {
        "history": crnn_history,
        "test_loss": float(crnn_test_loss),
        "test_acc": float(crnn_test_acc),
        "preds": crnn_preds.tolist()
    }

    # -------------------------------------------------------------
    # 4. Activation Function Ablation Study (UTS Soal 3)
    # ReLU vs LeakyReLU vs Tanh
    # -------------------------------------------------------------
    print("\n[4/5] Running Activation Function Ablation Experiment (UTS Soal 3)...")
    activations = ["relu", "leaky_relu", "tanh"]
    act_results = {}

    for act in activations:
        print(f"  Evaluating Activation: {act.upper()}...")
        model_act = AudioCNN2D(num_classes=config.NUM_CLASSES, activation=act).to(device)
        opt_act = torch.optim.Adam(model_act.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY)
        model_act, hist_act, _ = train_and_validate(
            model_act, train_loader, val_loader, criterion, opt_act, epochs=15, device=device
        )
        _, act_test_acc, _, _ = evaluate_model(model_act, test_loader, criterion, device)
        print(f"  -> {act.upper()} Final Test Acc: {act_test_acc*100:.2f}%")
        act_results[act] = {
            "test_acc": float(act_test_acc),
            "val_acc_curve": hist_act["val_acc"],
            "train_loss_curve": hist_act["train_loss"]
        }
    results["activation_ablation"] = act_results

    # -------------------------------------------------------------
    # 5. Class Imbalance Impact & Solution Experiment (UTS Soal 4)
    # -------------------------------------------------------------
    print("\n[5/5] Running Class Imbalance & Mitigation Experiment (UTS Soal 4)...")
    # Digits 0, 1, 2 made minority (15% samples)
    imbalanced_train_meta = create_imbalanced_train_split(train_meta, minority_digits=[0, 1, 2], minority_ratio=0.15)
    counts = Counter([m["digit"] for m in imbalanced_train_meta])
    print(f"  Imbalanced train distribution: {sorted(counts.items())}")

    # Case A: Imbalanced without solution (Standard CrossEntropy, no augmentation)
    ds_imb_raw = SpokenDigitDataset(imbalanced_train_meta, is_train=True, augment=False)
    loader_imb_raw = DataLoader(ds_imb_raw, batch_size=config.BATCH_SIZE, shuffle=True)
    model_imb_raw = AudioCNN2D().to(device)
    opt_imb_raw = torch.optim.Adam(model_imb_raw.parameters(), lr=config.LEARNING_RATE)
    model_imb_raw, _, _ = train_and_validate(model_imb_raw, loader_imb_raw, val_loader, criterion, opt_imb_raw, epochs=15, device=device)
    _, acc_imb_raw, preds_imb_raw, _ = evaluate_model(model_imb_raw, test_loader, criterion, device)

    # Compute minority vs majority recall for Case A
    from sklearn.metrics import recall_score
    recalls_raw = recall_score(test_labels, preds_imb_raw, average=None)
    minority_rec_raw = float(np.mean(recalls_raw[[0, 1, 2]]))
    majority_rec_raw = float(np.mean(recalls_raw[3:]))

    # Case B: Imbalanced WITH solutions (Weighted CrossEntropy + Audio Augmentation)
    class_weights = []
    total_samples = len(imbalanced_train_meta)
    for c in range(10):
        c_count = counts.get(c, 1)
        class_weights.append(total_samples / (10.0 * c_count))
    weights_tensor = torch.tensor(class_weights, dtype=torch.float32).to(device)
    weighted_criterion = nn.CrossEntropyLoss(weight=weights_tensor)

    ds_imb_sol = SpokenDigitDataset(imbalanced_train_meta, is_train=True, augment=True)
    loader_imb_sol = DataLoader(ds_imb_sol, batch_size=config.BATCH_SIZE, shuffle=True)
    model_imb_sol = AudioCNN2D().to(device)
    opt_imb_sol = torch.optim.Adam(model_imb_sol.parameters(), lr=config.LEARNING_RATE)
    model_imb_sol, _, _ = train_and_validate(model_imb_sol, loader_imb_sol, val_loader, weighted_criterion, opt_imb_sol, epochs=15, device=device)
    _, acc_imb_sol, preds_imb_sol, _ = evaluate_model(model_imb_sol, test_loader, criterion, device)

    recalls_sol = recall_score(test_labels, preds_imb_sol, average=None)
    minority_rec_sol = float(np.mean(recalls_sol[[0, 1, 2]]))
    majority_rec_sol = float(np.mean(recalls_sol[3:]))

    print(f"  Case A (No Sol): Overall Acc={acc_imb_raw*100:.2f}%, Minority Recall={minority_rec_raw*100:.2f}%")
    print(f"  Case B (Sol):    Overall Acc={acc_imb_sol*100:.2f}%, Minority Recall={minority_rec_sol*100:.2f}%")

    results["imbalance_experiment"] = {
        "raw_imbalance": {
            "overall_acc": float(acc_imb_raw),
            "minority_recall": minority_rec_raw,
            "majority_recall": majority_rec_raw
        },
        "mitigated_imbalance": {
            "overall_acc": float(acc_imb_sol),
            "minority_recall": minority_rec_sol,
            "majority_recall": majority_rec_sol
        }
    }

    # Save results to json
    res_path = os.path.join(config.OUTPUT_DIR, "results.json")
    with open(res_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nAll experiments complete! Results saved to {res_path}")

if __name__ == "__main__":
    run_all_experiments()
