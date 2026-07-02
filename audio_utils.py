import librosa
import numpy as np

TARGET_RMS = 0.1 


def load_audio(path, target_sr: int, *, trim_silence: bool = True) -> np.ndarray:
    y, _ = librosa.load(str(path), sr=target_sr, mono=True)

    if trim_silence and len(y) > 0:
        y, _ = librosa.effects.trim(y, top_db=30)

    if len(y) > 0:
        rms = float(np.sqrt(np.mean(y ** 2)))
        if rms > 1e-8:
            y = y * (TARGET_RMS / rms)
        y = np.clip(y, -1.0, 1.0)

    return y.astype(np.float32)


def sliding_windows(y: np.ndarray, window_samples: int, hop_samples: int) -> list[np.ndarray]:
    if len(y) <= window_samples:
        out = np.zeros(window_samples, dtype=np.float32)
        out[: len(y)] = y
        return [out]

    windows = []
    for start in range(0, len(y) - window_samples + 1, hop_samples):
        windows.append(y[start : start + window_samples])

    last_start = len(windows) * hop_samples
    if len(y) - last_start > window_samples * 0.25:
        tail = np.zeros(window_samples, dtype=np.float32)
        chunk = y[-window_samples:]
        tail[: len(chunk)] = chunk
        windows.append(tail)

    return windows