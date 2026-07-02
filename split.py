from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\Anass\Documents\MSc. Applied Data Science\Data")

MANIFEST_CSV = ROOT / "manifest.csv"
SIGNALS_CSV  = ROOT / "signals.csv"
SPLITS_CSV   = ROOT / "splits.csv"

RARE_THRESHOLD = 3 
TEST_RATIO     = 0.30
SEED           = 42

def split_known_signal(audio_ids, rng):
    """70/30 train/test for one known signal. >=1 in each when n >= 2."""
    ids = list(audio_ids)
    rng.shuffle(ids)
    n = len(ids)
    n_test  = max(1, round(n * TEST_RATIO))
    n_train = max(1, n - n_test)
    n_test  = n - n_train      # reconcile after the guards
    return dict(zip(ids, ["known_train"] * n_train + ["known_test"] * n_test))

def main():
    manifest = pd.read_csv(MANIFEST_CSV)
    signals  = pd.read_csv(SIGNALS_CSV)
    print(f"loaded {len(manifest)} audio files across "
          f"{manifest['signal_id'].nunique()} signals\n")

    source_of = dict(zip(signals["signal_id"], signals["source_type"]))
    rng = np.random.default_rng(SEED)

    audio_by_signal = (manifest.groupby("signal_id")["audio_id"]
                               .apply(list).to_dict())

    bad = [s for s in audio_by_signal
           if source_of.get(s) not in ("identified", "unidentified")]
    if bad:
        raise RuntimeError(f"{len(bad)} signals have missing/unknown source_type, "
                           f"e.g. {bad[:5]}")

    #   unidentified = novel_B
    #   identified & <3 recordings = novel_A
    #   identified & >= 3 recordings = known
    unid_signals     = [s for s in audio_by_signal if source_of[s] == "unidentified"]
    ident_signals    = [s for s in audio_by_signal if source_of[s] == "identified"]
    rare_signals     = [s for s in ident_signals if len(audio_by_signal[s]) <  RARE_THRESHOLD]
    abundant_signals = [s for s in ident_signals if len(audio_by_signal[s]) >= RARE_THRESHOLD]
    known_signals    = set(abundant_signals)

    print(f"  unidentified signals          → novel_B:  {len(unid_signals):>4}")
    print(f"  identified rare (<{RARE_THRESHOLD})           → novel_A:  {len(rare_signals):>4}")
    print(f"  identified abundant (>={RARE_THRESHOLD})       → known:    {len(known_signals):>4}")

    split_assignments = {}

    for sid in unid_signals:
        for aid in audio_by_signal[sid]:
            split_assignments[aid] = "novel_B"

    for sid in rare_signals:
        for aid in audio_by_signal[sid]:
            split_assignments[aid] = "novel_A"

    for sid in known_signals:
        split_assignments.update(split_known_signal(audio_by_signal[sid], rng))

    splits = manifest[["audio_id", "signal_id"]].copy()
    splits["split"] = splits["audio_id"].map(split_assignments)

    missing = splits["split"].isna().sum()
    if missing:
        raise RuntimeError(f"{missing} audio_ids were not assigned a split")

    splits.to_csv(SPLITS_CSV, index=False)

    known = splits[splits.split.isin(["known_train", "known_test"])]
    print("\nknown_train / known_test ratio:")
    print(known["split"].value_counts(normalize=True).to_string())

    print(f"\n✓ splits → {SPLITS_CSV.name}\n")
    print("audio files per split:")
    print(splits["split"].value_counts().to_string())

    print("\nsignals (classes) per split:")
    for split_name in ["known_train", "known_test", "novel_A", "novel_B"]:
        n_sigs = splits.loc[splits["split"] == split_name, "signal_id"].nunique()
        print(f"  {split_name:>13}: {n_sigs:>4} signals")

    # ── Sanity checks ──
    novel_sigs = set(splits.loc[splits["split"].isin(["novel_A", "novel_B"]), "signal_id"])
    known_sigs = set(splits.loc[splits["split"].str.startswith("known"), "signal_id"])
    assert not (novel_sigs & known_sigs), f"class-disjoint violated: {novel_sigs & known_sigs}"

    known_unid = [s for s in known_sigs if source_of[s] == "unidentified"]
    assert not known_unid, f"unidentified leaked into known: {known_unid[:5]}"
    print("\n✓ class-disjoint verified; no unidentified signal in the known pool")


if __name__ == "__main__":
    main()