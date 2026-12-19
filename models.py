import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

def get_activation(name):
    name = name.lower()
    if name == "relu":
        return nn.ReLU(inplace=True)
    elif name == "leaky_relu":
        return nn.LeakyReLU(0.1, inplace=True)
    elif name == "tanh":
        return nn.Tanh()
    elif name == "gelu":
        return nn.GELU()
    else:
        raise ValueError(f"Unsupported activation: {name}")

class AudioCNN2D(nn.Module):
    """
    2D CNN for Spectrogram Image Classification.
    Accepts input shape: (B, 1, n_mels, time_steps)
    """
    def __init__(self, num_classes=10, activation="relu", dropout_rate=0.3):
        super(AudioCNN2D, self).__init__()
        self.activation_name = activation
        
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.act1 = get_activation(activation)
        self.pool1 = nn.MaxPool2d(2, 2)
        self.drop1 = nn.Dropout2d(0.2)

        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.act2 = get_activation(activation)
        self.pool2 = nn.MaxPool2d(2, 2)
        self.drop2 = nn.Dropout2d(0.25)

        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.act3 = get_activation(activation)
        self.pool3 = nn.MaxPool2d(2, 2)
        self.drop3 = nn.Dropout2d(dropout_rate)

        self.gap = nn.AdaptiveAvgPool2d((4, 4))
        self.fc1 = nn.Linear(128 * 4 * 4, 128)
        self.bn_fc = nn.BatchNorm1d(128)
        self.act_fc = get_activation(activation)
        self.drop_fc = nn.Dropout(dropout_rate)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        # x: (B, 1, 64, 63)
        x = self.drop1(self.pool1(self.act1(self.bn1(self.conv1(x)))))
        x = self.drop2(self.pool2(self.act2(self.bn2(self.conv2(x)))))
        x = self.drop3(self.pool3(self.act3(self.bn3(self.conv3(x)))))
        
        x = self.gap(x)
        x = torch.flatten(x, 1)
        x = self.drop_fc(self.act_fc(self.bn_fc(self.fc1(x))))
        logits = self.fc2(x)
        return logits

class AudioCRNN(nn.Module):
    """
    CRNN: Convolutional Recurrent Neural Network.
    CNN extracts localized time-frequency patterns,
    followed by Bidirectional GRU to capture temporal dynamics of phonemes.
    """
    def __init__(self, num_classes=10, rnn_hidden=64, num_layers=2, dropout_rate=0.3):
        super(AudioCRNN, self).__init__()
        
        # Feature Extractor (Conv + Pool along frequency axis)
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(kernel_size=(2, 1))  # Keep time resolution
        
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(kernel_size=(2, 1))

        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(64)
        self.pool3 = nn.MaxPool2d(kernel_size=(2, 2))

        # Recurrent Network
        # After 3 pools on freq 64: 64 -> 32 -> 16 -> 8. Channel=64. Freq*Channel = 8*64 = 512
        self.rnn_input_dim = 64 * 8
        self.gru = nn.GRU(
            input_size=self.rnn_input_dim,
            hidden_size=rnn_hidden,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout_rate if num_layers > 1 else 0
        )
        
        # Classifier
        self.fc1 = nn.Linear(rnn_hidden * 2, 64)
        self.drop = nn.Dropout(dropout_rate)
        self.fc2 = nn.Linear(64, num_classes)

    def forward(self, x):
        # x: (B, 1, 64, T)
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.pool1(x)  # (B, 32, 32, T)

        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool2(x)  # (B, 64, 16, T)

        x = F.relu(self.bn3(self.conv3(x)))
        x = self.pool3(x)  # (B, 64, 8, T//2)

        # Prepare for RNN: (B, T_new, Channels * Freq_new)
        B, C, F_dim, T_dim = x.size()
        x = x.permute(0, 3, 1, 2).contiguous() # (B, T, C, F)
        x = x.view(B, T_dim, C * F_dim)        # (B, T, 512)

        # GRU Forward
        gru_out, _ = self.gru(x)               # (B, T, 2*hidden)
        
        # Global Average Pooling over time steps
        context = torch.mean(gru_out, dim=1)   # (B, 2*hidden)

        out = self.drop(F.relu(self.fc1(context)))
        logits = self.fc2(out)
        return logits

def train_ml_baseline(train_meta, test_meta):
    """
    Trains classical ML baseline (SVM and Random Forest) using MFCC summary features.
    Answers UTS Question 1!
    """
    from preprocess import load_audio, extract_mfcc
    
    def extract_dataset_features(meta_list):
        X = []
        y = []
        for m in meta_list:
            audio = load_audio(m["path"])
            feat = extract_mfcc(audio)
            X.append(feat)
            y.append(m["digit"])
        return np.array(X, dtype=np.float32), np.array(y, dtype=np.int64)

    X_train, y_train = extract_dataset_features(train_meta)
    X_test, y_test = extract_dataset_features(test_meta)

    # 1. Support Vector Machine (RBF)
    svm = SVC(kernel="rbf", C=5.0, probability=True, random_state=42)
    svm.fit(X_train, y_train)
    svm_acc = svm.score(X_test, y_test)

    # 2. Random Forest
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    rf_acc = rf.score(X_test, y_test)

    return {
        "svm_model": svm,
        "rf_model": rf,
        "svm_test_acc": float(svm_acc),
        "rf_test_acc": float(rf_acc),
        "feature_dim": X_train.shape[1]
    }
