from pathlib import Path
import pandas as pd
import soundfile as sf
from tqdm import tqdm

ROOT = Path(r"C:\\Users\\Anass\\Documents\\MSc. Applied Data Science\\Data")
MIN_DURATION = 1.0

AUDIO_FILES_CSV = ROOT / "audio_files.csv"
MANIFEST_CSV    = ROOT / "manifest.csv"
BAD_FILES_CSV   = ROOT / "bad_files.csv"

def get_audio_info(path: Path):
    try:
        info = sf.info(str(path))
        return {
            "duration":    float(info.duration),
            "sample_rate": int(info.samplerate),
            "channels":    int(info.channels),
            "format":      info.format.lower(),
        }
    except Exception:
        pass

    try:
        import librosa
        duration = librosa.get_duration(path=str(path))
        y, sr = librosa.load(str(path), sr=None, duration=0.1, mono=False)
        channels = 1 if y.ndim == 1 else int(y.shape[0])
        return {
            "duration":    float(duration),
            "sample_rate": int(sr),
            "channels":    channels,
            "format":      path.suffix.lower().lstrip("."),
        }
    except Exception:
        return None

def main():
    df = pd.read_csv(AUDIO_FILES_CSV)
    print(f"loaded {len(df)} audio rows from {AUDIO_FILES_CSV.name}\n")

    good_rows = []
    bad_rows  = []

    for row in tqdm(df.itertuples(index=False), total=len(df), desc="probing audio"):
        audio_id  = row.audio_id
        signal_id = row.signal_id
        rel_path  = row.audio_file

        if pd.isna(rel_path) or not rel_path:
            bad_rows.append({
                "audio_id":  audio_id,
                "signal_id": signal_id,
                "file_path": "",
                "reason":    "no local file (external host or download failed)",
            })
            continue

        full_path = ROOT / rel_path
        if not full_path.exists():
            bad_rows.append({
                "audio_id":  audio_id,
                "signal_id": signal_id,
                "file_path": str(rel_path),
                "reason":    "file missing on disk",
            })
            continue

        info = get_audio_info(full_path)
        if info is None:
            bad_rows.append({
                "audio_id":  audio_id,
                "signal_id": signal_id,
                "file_path": str(rel_path),
                "reason":    "decode failed",
            })
            continue

        if info["duration"] < MIN_DURATION:
            bad_rows.append({
                "audio_id":  audio_id,
                "signal_id": signal_id,
                "file_path": str(rel_path),
                "reason":    f"too short ({info['duration']:.2f}s)",
            })
            continue

        good_rows.append({
            "audio_id":    audio_id,
            "signal_id":   signal_id,
            "file_path":   str(rel_path),
            "duration":    round(info["duration"], 3),
            "sample_rate": info["sample_rate"],
            "channels":    info["channels"],
            "format":      info["format"],
        })

    manifest_df = pd.DataFrame(good_rows)
    bad_df      = pd.DataFrame(bad_rows)

    manifest_df.to_csv(MANIFEST_CSV,  index=False)
    bad_df.to_csv(BAD_FILES_CSV, index=False)

    print()
    print(f"✓ manifest:  {len(manifest_df):>5} files → {MANIFEST_CSV.name}")
    print(f"⊘ bad:       {len(bad_df):>5} files → {BAD_FILES_CSV.name}")

    if len(bad_df):
        print("\nbad files breakdown:")
        print(bad_df["reason"].value_counts().to_string())

    if len(manifest_df):
        n_signals = manifest_df["signal_id"].nunique()
        print(f"\nsignals represented in manifest:  {n_signals}")
        print(f"avg samples per signal:           {len(manifest_df) / n_signals:.2f}")
        print(f"duration (s) — min/median/max:    "
              f"{manifest_df['duration'].min():.2f} / "
              f"{manifest_df['duration'].median():.2f} / "
              f"{manifest_df['duration'].max():.2f}")
        print("\nformat distribution:")
        print(manifest_df["format"].value_counts().to_string())


if __name__ == "__main__":
    main()