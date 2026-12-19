import os
import glob
import random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
import config
from preprocess import load_audio, extract_mel_spectrogram, extract_mfcc, augment_audio, spec_augment

def get_audio_metadata(data_dir=config.DATA_DIR):
    """
    Parses audio file names in FSDD.
    Naming format: {digit}_{speaker}_{index}.wav
    Returns list of dicts: [{'path': ..., 'digit': int, 'speaker': str, 'filename': str}]
    """
    files = glob.glob(os.path.join(data_dir, "*.wav"))
    meta = []
    for f in files:
        basename = os.path.basename(f)
        parts = basename.replace(".wav", "").split("_")
        if len(parts) >= 3:
            digit = int(parts[0])
            speaker = parts[1]
            meta.append({
                "path": f,
                "digit": digit,
                "speaker": speaker,
                "filename": basename
            })
    return meta

class SpokenDigitDataset(Dataset):
    _spec_cache = {}

    def __init__(self, metadata, is_train=False, augment=False):
        self.metadata = metadata
        self.is_train = is_train
        self.augment = augment

        # Pre-cache clean spectrograms in memory
        for item in self.metadata:
            path = item["path"]
            if path not in SpokenDigitDataset._spec_cache:
                y = load_audio(path)
                SpokenDigitDataset._spec_cache[path] = extract_mel_spectrogram(y)

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, idx):
        item = self.metadata[idx]
        label = item["digit"]
        path = item["path"]

        spec = SpokenDigitDataset._spec_cache[path]
        if self.is_train and self.augment:
            spec = spec_augment(spec)

        # Shape: (1, n_mels, time_steps)
        spec_tensor = torch.tensor(spec, dtype=torch.float32).unsqueeze(0)
        label_tensor = torch.tensor(label, dtype=torch.long)
        return spec_tensor, label_tensor

def create_stratified_splits(metadata, test_size=config.TEST_SIZE, val_size=config.VAL_SIZE, seed=config.RANDOM_SEED):
    labels = [m["digit"] for m in metadata]
    train_val_meta, test_meta = train_test_split(
        metadata, test_size=test_size, stratify=labels, random_state=seed
    )
    val_rel_size = val_size / (1.0 - test_size)
    train_val_labels = [m["digit"] for m in train_val_meta]
    train_meta, val_meta = train_test_split(
        train_val_meta, test_size=val_rel_size, stratify=train_val_labels, random_state=seed
    )
    return train_meta, val_meta, test_meta

def create_speaker_independent_splits(metadata, test_speakers=config.TEST_SPEAKERS, val_speaker="theo"):
    train_meta = [m for m in metadata if m["speaker"] not in test_speakers and m["speaker"] != val_speaker]
    val_meta = [m for m in metadata if m["speaker"] == val_speaker]
    test_meta = [m for m in metadata if m["speaker"] in test_speakers]
    return train_meta, val_meta, test_meta

def create_imbalanced_train_split(train_meta, minority_digits=[0, 1, 2], minority_ratio=0.15, seed=config.RANDOM_SEED):
    """
    Creates an imbalanced training set to experiment on UTS Soal 4
    """
    random.seed(seed)
    imbalanced_train = []
    for item in train_meta:
        if item["digit"] in minority_digits:
            if random.random() < minority_ratio:
                imbalanced_train.append(item)
        else:
            imbalanced_train.append(item)
    return imbalanced_train
