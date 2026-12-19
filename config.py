import os

# Project Directories
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data", "fsdd", "recordings")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
MODELS_DIR = os.path.join(OUTPUT_DIR, "models")
FIGURES_DIR = os.path.join(OUTPUT_DIR, "figures")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")

for d in [OUTPUT_DIR, MODELS_DIR, FIGURES_DIR, REPORTS_DIR]:
    os.makedirs(d, exist_ok=True)

# Audio Preprocessing Configuration
SAMPLE_RATE = 8000       # Native sample rate of FSDD
DURATION = 1.0           # Fixed duration in seconds
TARGET_LENGTH = int(SAMPLE_RATE * DURATION)  # 8000 samples

# Spectrogram Configuration
N_FFT = 512
HOP_LENGTH = 128
N_MELS = 64
N_MFCC = 20

# Model & Training Hyperparameters
NUM_CLASSES = 10
DIGIT_NAMES = [str(i) for i in range(10)]
BATCH_SIZE = 32
LEARNING_RATE = 0.001
EPOCHS = 25
WEIGHT_DECAY = 1e-4
DEVICE = "cpu"  # PyTorch device (cpu or cuda)

# Data Split Strategy
RANDOM_SEED = 42
TEST_SIZE = 0.15
VAL_SIZE = 0.15
TEST_SPEAKERS = ["jackson"]  # Dedicated speaker for speaker-independent evaluation

