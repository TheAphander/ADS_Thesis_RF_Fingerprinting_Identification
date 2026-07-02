from pathlib import Path
from collections import defaultdict
from itertools import product

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT        = Path(r"C:\Users\Anass\Documents\MSc. Applied Data Science\Data")
RESULTS_DIR = ROOT / "results"

POOLINGS  = ["mean", "max"]
EMBEDDERS = ["ast", "cnn14"]

REFERENCE_SPLIT = "known_train"
ID_TEST_SPLIT   = "known_test"
OOD_SPLITS      = ["novel_A", "novel_B"]
EXCLUDE_SELF    = False
KS              = (1, 5, 10, 20) 
RETRIEVAL_KS    = (1, 3, 5, 10)

def load_split(emb_dir: Path, split: str):
    feats     = np.load(emb_dir / f"{split}_features.npy")
    labels    = np.load(emb_dir / f"{split}_labels.npy",    allow_pickle=True)
    audio_ids = np.load(emb_dir / f"{split}_audio_ids.npy", allow_pickle=True)
    return feats, labels, audio_ids

def warn_if_not_normalized(feats, tag):
    norms = np.linalg.norm(feats, axis=1)
    if not np.allclose(norms, 1.0, atol=1e-3):
        print(f"  ⚠ {tag}: not unit-norm (min={norms.min():.3f}, max={norms.max():.3f})")

def eval_dirs(base_dir: Path):
    """Yield (dir, pca_k, source) for the full embeddings + each pca/k* folder."""
    head = np.load(base_dir / f"{REFERENCE_SPLIT}_features.npy", mmap_mode="r")
    yield base_dir, int(head.shape[1]), "full"
    pca_root = base_dir / "pca"
    if pca_root.exists():
        for d in sorted(pca_root.glob("k*"), key=lambda p: int(p.name[1:])):
            yield d, int(d.name[1:]), "pca"

def knn_ood_scores(reference, queries, k=10, exclude_self=False) -> np.ndarray:
    ref = torch.as_tensor(np.asarray(reference), dtype=torch.float32)
    q   = torch.as_tensor(np.asarray(queries),   dtype=torch.float32)
    dists = 1 - torch.matmul(q, ref.transpose(-2, -1))           # cosine distance
    take = k + 1 if exclude_self else k
    kth = dists.topk(take, dim=1, largest=False).values[:, -1]
    return (-kth).cpu().numpy()

def fpr_at_tpr(scores_id, scores_ood, tpr=0.95) -> float:
    thr = np.quantile(scores_id, 1.0 - tpr)
    return float((scores_ood >= thr).mean())

def evaluate_ood(scores_id, scores_ood) -> dict:
    y = np.concatenate([np.ones_like(scores_id), np.zeros_like(scores_ood)])
    s = np.concatenate([scores_id, scores_ood])
    return {
        "AUROC":    float(roc_auc_score(y, s)),
        "AUPR_in":  float(average_precision_score(y, s)),
        "AUPR_out": float(average_precision_score(1 - y, -s)),
        "FPR@95":   fpr_at_tpr(scores_id, scores_ood),
        "n_id":     int(len(scores_id)),
        "n_ood":    int(len(scores_ood)),
    }

def retrieval_metrics(query_feats, query_labels, ref_feats, ref_labels,
                      ks=(1, 5, 10)) -> dict:
    q = torch.as_tensor(np.asarray(query_feats), dtype=torch.float32)
    r = torch.as_tensor(np.asarray(ref_feats),   dtype=torch.float32)
    order = torch.cdist(q, r).argsort(dim=1).cpu().numpy()
    query_labels = np.asarray(query_labels)
    ref_labels   = np.asarray(ref_labels)

    aps, recalls, hits = [], {k: [] for k in ks}, {k: [] for k in ks}
    aps_by_class, n_skipped = defaultdict(list), 0

    for i in range(len(query_labels)):
        ranked = ref_labels[order[i]]
        rel    = (ranked == query_labels[i]).astype(np.int32)
        total_rel = int(rel.sum())
        if total_rel == 0:
            n_skipped += 1
            continue
        cum   = np.cumsum(rel)
        ranks = np.arange(1, len(rel) + 1)
        ap    = float((cum[rel == 1] / ranks[rel == 1]).mean())
        aps.append(ap)
        aps_by_class[query_labels[i]].append(ap)
        for k in ks:
            recalls[k].append(rel[:k].sum() / total_rel)
            hits[k].append(float(rel[:k].sum() > 0))

    out = {
        "mAP":       float(np.mean(aps)) if aps else float("nan"),
        "mAP_macro": float(np.mean([np.mean(v) for v in aps_by_class.values()]))
                     if aps_by_class else float("nan"),
        "n_queries": len(aps),
        "n_skipped": n_skipped,
    }
    for k in ks:
        out[f"recall@{k}"] = float(np.mean(recalls[k])) if recalls[k] else float("nan")
        out[f"acc@{k}"]    = float(np.mean(hits[k]))    if hits[k]    else float("nan")
    return out

def main():
    retrieval_rows, novelty_rows = [], []

    for pooling, embedder in product(POOLINGS, EMBEDDERS):
        base = ROOT / f"embeddings_{pooling}_pooling" / embedder
        if not base.exists():
            print(f"skip (missing): {base}")
            continue

        for emb_dir, pca_k, source in eval_dirs(base):
            tag = f"{pooling}/{embedder}/{source}:{pca_k}"
            print(f"evaluating {tag}")

            ref_f, ref_l, _ = load_split(emb_dir, REFERENCE_SPLIT)
            id_f,  id_l,  _ = load_split(emb_dir, ID_TEST_SPLIT)
            warn_if_not_normalized(ref_f, f"{tag} {REFERENCE_SPLIT}")
            warn_if_not_normalized(id_f,  f"{tag} {ID_TEST_SPLIT}")

            rm = retrieval_metrics(id_f, id_l, ref_f, ref_l, ks=RETRIEVAL_KS)
            retrieval_rows.append({
                "pooling": pooling, "embedder": embedder,
                "source": source, "pca_k": pca_k,
                "mAP": rm["mAP"], "mAP_macro": rm["mAP_macro"],
                **{f"recall@{k}": rm[f"recall@{k}"] for k in RETRIEVAL_KS},
                **{f"acc@{k}":    rm[f"acc@{k}"]    for k in RETRIEVAL_KS},
                "n_queries": rm["n_queries"], "n_skipped": rm["n_skipped"],
            })

            ood = {s: load_split(emb_dir, s)[0] for s in OOD_SPLITS}
            for s, of in ood.items():
                warn_if_not_normalized(of, f"{tag} {s}")
            for knn_k in KS:
                if knn_k >= len(ref_f):
                    continue
                s_id = knn_ood_scores(ref_f, id_f, k=knn_k, exclude_self=EXCLUDE_SELF)
                for s, of in ood.items():
                    m = evaluate_ood(s_id, knn_ood_scores(ref_f, of, k=knn_k))
                    novelty_rows.append({
                        "pooling": pooling, "embedder": embedder,
                        "source": source, "pca_k": pca_k,
                        "knn_k": knn_k, "novel_split": s,
                        **m,
                    })

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ret_df = pd.DataFrame(retrieval_rows).sort_values(
        ["pooling", "embedder", "pca_k"]).reset_index(drop=True)
    nov_df = pd.DataFrame(novelty_rows).sort_values(
        ["pooling", "embedder", "pca_k", "knn_k", "novel_split"]).reset_index(drop=True)

    ret_path = RESULTS_DIR / "retrieval_results.csv"
    nov_path = RESULTS_DIR / "novelty_results.csv"
    ret_df.to_csv(ret_path, index=False)
    nov_df.to_csv(nov_path, index=False)

    print(f"\n✓ retrieval: {len(ret_df)} rows -> {ret_path}")
    print(f"✓ novelty:   {len(nov_df)} rows -> {nov_path}")


if __name__ == "__main__":
    main()