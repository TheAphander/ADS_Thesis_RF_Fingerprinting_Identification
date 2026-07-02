from pathlib import Path
from itertools import product

import numpy as np
from sklearn.decomposition import PCA

ROOT = Path(r"C:\Users\Anass\Documents\MSc. Applied Data Science\Data")

POOLINGS  = ["mean", "max"]
EMBEDDERS = ["ast", "cnn14"]

FIT_SPLIT        = "known_train"
TRANSFORM_SPLITS = ["known_train", "known_test", "novel_A", "novel_B"]

NORMALIZE = True 
WHITEN    = False
SEED      = 42

def target_dims(n_features: int, n_samples: int):
    """Union of powers-of-2 and multiples-of-64, capped at the PCA ceiling."""
    ceiling = min(n_features, n_samples - 1)
    pow2    = {2 ** i for i in range(4, 13)}
    mult64  = {64 * i for i in range(1, 65)}
    ks = sorted(k for k in (pow2 | mult64) if 1 <= k <= ceiling)
    return ks, ceiling


def load_split(emb_dir: Path, split: str):
    X   = np.load(emb_dir / f"{split}_features.npy")
    y   = np.load(emb_dir / f"{split}_labels.npy",    allow_pickle=True)
    ids = np.load(emb_dir / f"{split}_audio_ids.npy", allow_pickle=True)
    return X, y, ids


def l2norm(X: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    n = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.maximum(n, eps)

def reduce_variant(emb_dir: Path):
    Xtr, _, _ = load_split(emb_dir, FIT_SPLIT)
    n_samples, n_features = Xtr.shape

    ks, ceiling = target_dims(n_features, n_samples)
    print(f"\n{emb_dir.relative_to(ROOT)}: D={n_features}, "
          f"n_train={n_samples}, PCA ceiling={ceiling}")
    print(f"  target dims: {ks}")

    splits = {s: load_split(emb_dir, s) for s in TRANSFORM_SPLITS}

    for k in ks:
        pca = PCA(n_components=k, whiten=WHITEN, random_state=SEED)
        pca.fit(Xtr)

        out_dir = emb_dir / "pca" / f"k{k}"
        out_dir.mkdir(parents=True, exist_ok=True)

        for s, (X, y, ids) in splits.items():
            Z = pca.transform(X)
            if NORMALIZE:
                Z = l2norm(Z)
            np.save(out_dir / f"{s}_features.npy",  Z.astype(np.float32))
            np.save(out_dir / f"{s}_labels.npy",    y)
            np.save(out_dir / f"{s}_audio_ids.npy", ids)

        evr = float(pca.explained_variance_ratio_.sum())
        print(f"  k={k:>4}: explained variance = {evr:.3f}  ->  {out_dir.relative_to(ROOT)}")


def main():
    for pooling, embedder in product(POOLINGS, EMBEDDERS):
        emb_dir = ROOT / f"embeddings_{pooling}_pooling" / embedder
        if not emb_dir.exists():
            print(f"skip (missing dir): {emb_dir}")
            continue
        reduce_variant(emb_dir)
    print("\n done.")


if __name__ == "__main__":
    main()