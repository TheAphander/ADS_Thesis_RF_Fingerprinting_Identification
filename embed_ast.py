from pathlib import Path
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import ASTFeatureExtractor, ASTModel

from audio_utils import load_audio, sliding_windows

ROOT = Path(r"C:\\Users\\Anass\\Documents\\MSc. Applied Data Science\\Data")
MANIFEST_CSV = ROOT / "manifest.csv"
SPLITS_CSV   = ROOT / "splits.csv"
OUT_DIR      = ROOT / "embeddings_max_pooling" / "ast"

SAMPLE_RATE    = 16000   # AST was trained at 16 kHz
WINDOW_SECONDS = 10
HOP_FRACTION   = 0.5

MODEL_NAME = "MIT/ast-finetuned-audioset-10-10-0.4593"
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(MANIFEST_CSV)
    splits   = pd.read_csv(SPLITS_CSV)
    df       = manifest.merge(splits[["audio_id", "split"]], on="audio_id")
    print(f"loaded {len(df)} audio files\n")

    print(f"loading AST (device={DEVICE})... will auto-download on first run")
    feat_ext = ASTFeatureExtractor.from_pretrained(MODEL_NAME)
    model    = ASTModel.from_pretrained(MODEL_NAME).to(DEVICE)
    model.eval()

    window_samples = SAMPLE_RATE * WINDOW_SECONDS
    hop_samples    = int(window_samples * HOP_FRACTION)

    features, labels, audio_ids, split_col = [], [], [], []
    failures = []

    for row in tqdm(df.itertuples(index=False), total=len(df), desc="AST"):
        full_path = ROOT / row.file_path
        try:
            y = load_audio(full_path, target_sr=SAMPLE_RATE)
            if len(y) == 0:
                raise ValueError("empty after silence trim")

            wins = sliding_windows(y, window_samples, hop_samples)
            inputs = feat_ext(wins, sampling_rate=SAMPLE_RATE, return_tensors="pt")
            inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

            with torch.no_grad():
                out = model(**inputs)
                embedding = out.pooler_output.cpu().numpy()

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

    print(f"\n✓ AST embeddings → {OUT_DIR}")

if __name__ == "__main__":
    main()