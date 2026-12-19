import numpy as np
import librosa
import soundfile as sf
import config

def load_audio(file_path, target_sr=config.SAMPLE_RATE, target_length=config.TARGET_LENGTH):
    """
    Loads an audio file, resamples to target_sr, removes leading/trailing silence,
    and pads or truncates to fixed length.
    """
    try:
        y, sr = librosa.load(file_path, sr=target_sr, mono=True)
    except Exception:
        # Fallback to soundfile
        y, sr = sf.read(file_path)
        if len(y.shape) > 1:
            y = np.mean(y, axis=1)
        if sr != target_sr:
            y = librosa.resample(y, orig_sr=sr, target_sr=target_sr)

    # Trim silence
    y_trimmed, _ = librosa.effects.trim(y, top_db=25)
    if len(y_trimmed) < 100:  # If silence trimming removed almost everything
        y_trimmed = y

    # Pad or truncate to target_length
    if len(y_trimmed) < target_length:
        pad_width = target_length - len(y_trimmed)
        # Pad centered
        pad_left = pad_width // 2
        pad_right = pad_width - pad_left
        y_proc = np.pad(y_trimmed, (pad_left, pad_right), mode='constant')
    else:
        # Center crop
        start = (len(y_trimmed) - target_length) // 2
        y_proc = y_trimmed[start:start + target_length]

    # Normalize amplitude
    max_val = np.max(np.abs(y_proc))
    if max_val > 0:
        y_proc = y_proc / max_val

    return y_proc.astype(np.float32)

def extract_mel_spectrogram(y, sr=config.SAMPLE_RATE, n_fft=config.N_FFT, 
                           hop_length=config.HOP_LENGTH, n_mels=config.N_MELS):
    """
    Extracts log-mel spectrogram from normalized 1D audio signal.
    Returns: 2D array of shape (n_mels, time_steps)
    """
    mel_spec = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels, power=2.0
    )
    # Convert to log scale (dB)
    log_mel_spec = librosa.power_to_db(mel_spec, ref=np.max)
    # Normalize to [0, 1] range for neural network stability
    norm_spec = (log_mel_spec - log_mel_spec.min()) / (log_mel_spec.max() - log_mel_spec.min() + 1e-8)
    return norm_spec.astype(np.float32)

def extract_mfcc(y, sr=config.SAMPLE_RATE, n_mfcc=config.N_MFCC):
    """
    Extracts MFCC features and computes summary statistics (mean, std)
    Useful for ML baseline (SVM / Random Forest).
    """
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc, n_fft=config.N_FFT, hop_length=config.HOP_LENGTH)
    # Summary statistics across time
    mean = np.mean(mfcc, axis=1)
    std = np.std(mfcc, axis=1)
    return np.hstack([mean, std]).astype(np.float32)

def augment_audio(y, sr=config.SAMPLE_RATE):
    """
    Fast and effective audio data augmentation:
    - Time Shift (rolling signal)
    - Additive White Gaussian Noise
    """
    aug_y = y.copy()
    
    # 1. Random Time Shift (±10%)
    if np.random.rand() > 0.3:
        shift = int(np.random.uniform(-0.1, 0.1) * len(y))
        aug_y = np.roll(aug_y, shift)
    
    # 2. Additive White Gaussian Noise (SNR ~15-25 dB)
    if np.random.rand() > 0.3:
        noise = np.random.randn(len(aug_y)).astype(np.float32)
        noise_level = np.random.uniform(0.005, 0.02)
        aug_y = aug_y + noise_level * noise

    # Re-normalize
    max_val = np.max(np.abs(aug_y))
    if max_val > 0:
        aug_y = aug_y / max_val
        
    return aug_y.astype(np.float32)

def spec_augment(spec, max_mask_time=8, max_mask_freq=8):
    """
    SpecAugment (Park et al.): Masks bands of time and frequency on the spectrogram.
    Very fast and highly effective for speech neural networks!
    """
    aug_spec = spec.copy()
    num_mels, num_time = aug_spec.shape

    # Frequency Masking
    if np.random.rand() > 0.4:
        f = int(np.random.uniform(0, max_mask_freq))
        f0 = int(np.random.uniform(0, num_mels - f))
        aug_spec[f0:f0+f, :] = 0

    # Time Masking
    if np.random.rand() > 0.4:
        t = int(np.random.uniform(0, max_mask_time))
        t0 = int(np.random.uniform(0, num_time - t))
        aug_spec[:, t0:t0+t] = 0

    return aug_spec
