from pathlib import Path
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from panns_inference import AudioTagging

from audio_utils import load_audio, sliding_windows

ROOT = Path(r"C:\\Users\\Anass\\Documents\\MSc. Applied Data Science\\Data")
MANIFEST_CSV = ROOT / "manifest.csv"
SPLITS_CSV   = ROOT / "splits.csv"
OUT_DIR      = ROOT / "embeddings_max_pooling" / "cnn14"

SAMPLE_RATE    = 32000   # CNN14 was trained at 32 kHz
WINDOW_SECONDS = 10      # CNN14 training segment length
HOP_FRACTION   = 0.5     # 50% overlap

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(MANIFEST_CSV)
    splits   = pd.read_csv(SPLITS_CSV)
    df       = manifest.merge(splits[["audio_id", "split"]], on="audio_id")
    print(f"loaded {len(df)} audio files\n")

    print(f"loading CNN14 (device={DEVICE})...")
    at = AudioTagging(checkpoint_path=None, device=DEVICE)

    window_samples = SAMPLE_RATE * WINDOW_SECONDS
    hop_samples    = int(window_samples * HOP_FRACTION)

    features, labels, audio_ids, split_col = [], [], [], []
    failures = []

    for row in tqdm(df.itertuples(index=False), total=len(df), desc="CNN14"):
        full_path = ROOT / row.file_path
        try:
            y = load_audio(full_path, target_sr=SAMPLE_RATE)
            if len(y) == 0:
                raise ValueError("empty after silence trim")

            wins = sliding_windows(y, window_samples, hop_samples)
            batch = np.stack(wins)
            _, embedding = at.inference(batch)

            emb = embedding.max(axis=0)
            norm = np.linalg.norm(emb)
            if norm > 1e-8:
                emb = emb / norm

            features.append(emb)
            labels.append(row.signal_id)
            audio_ids.append(row.audio_id)
            split_col.append(row.split)
        except Exception as e:
            failures.append((row.audio_id, str(e)))

    features  = np.stack(features).astype(np.float32)
    labels    = np.array(labels)
    audio_ids = np.array(audio_ids)
    split_col = np.array(split_col)

    for split_name in np.unique(split_col):
        mask = split_col == split_name
        np.save(OUT_DIR / f"{split_name}_features.npy",  features[mask])
        np.save(OUT_DIR / f"{split_name}_labels.npy",    labels[mask])
        np.save(OUT_DIR / f"{split_name}_audio_ids.npy", audio_ids[mask])
        print(f"  {split_name:>13}: {mask.sum():>4} samples  →  features {features[mask].shape}")

    if failures:
        print(f"\n⊘ {len(failures)} files failed; first 5:")
        for aid, msg in failures[:5]:
            print(f"    {aid}: {msg}")

    print(f"\n✓ CNN14 embeddings → {OUT_DIR}")


if __name__ == "__main__":
    main()