"""Download and unify Option B climate-change stance datasets.

Downloads:
1. GWStance / GWSD (Luo et al., EMNLP 2020) — exact target claim:
   "Climate change / global warming is a serious concern."
2. SemEval-2016 Task 6 Climate Stance via TweetEval (`stance_climate`) —
   exact target claim: "Climate Change is a Real Concern".

Produces leakage-free train / val / test CSV splits in `data/processed/`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import urllib.request

import pandas as pd
from sklearn.model_selection import train_test_split


TARGET_CLAIM = "Climate change and global warming is a serious concern."
VALID_LABELS = ("Favour", "Against", "None")

DATA_URLS = {
    "GWSD.tsv": "https://raw.githubusercontent.com/yiweiluo/GWStance/master/GWSD.tsv",
    "tweeteval_stance_climate_train.parquet": (
        "https://huggingface.co/datasets/cardiffnlp/tweet_eval/resolve/main/"
        "stance_climate/train-00000-of-00001.parquet"
    ),
    "tweeteval_stance_climate_validation.parquet": (
        "https://huggingface.co/datasets/cardiffnlp/tweet_eval/resolve/main/"
        "stance_climate/validation-00000-of-00001.parquet"
    ),
    "tweeteval_stance_climate_test.parquet": (
        "https://huggingface.co/datasets/cardiffnlp/tweet_eval/resolve/main/"
        "stance_climate/test-00000-of-00001.parquet"
    ),
}

TWEETEVAL_LABEL_MAP = {0: "None", 1: "Against", 2: "Favour"}
GWSD_PROB_COL_MAP = {"agree": "Favour", "disagree": "Against", "neutral": "None"}


def download_file(url: str, dest: Path, force: bool = False) -> Path:
    """Download a file from `url` to `dest` unless it already exists."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force:
        return dest
    req = urllib.request.Request(url, headers={"User-Agent": "python-nlp-project"})
    with urllib.request.urlopen(req, timeout=30) as resp, dest.open("wb") as fh:
        fh.write(resp.read())
    return dest


def load_gwsd(raw_dir: Path, val_ratio: float = 0.15, seed: int = 42) -> pd.DataFrame:
    """Load GWSD.tsv, remove repeated screening rows, and assign splits."""
    df = pd.read_csv(raw_dir / "GWSD.tsv", sep="\t")
    # The 5 calibration/screen sentences (s0..s4) are repeated across batches and have NaN Bayesian probs.
    df = df.dropna(subset=["agree", "disagree", "neutral"]).copy()
    df["label"] = df[["agree", "disagree", "neutral"]].idxmax(axis=1).map(GWSD_PROB_COL_MAP)
    df["id"] = "gwsd_" + df["guid"].astype(str)
    df["text"] = df["sentence"].astype(str).str.strip()
    df["language"] = "en"
    df["source"] = "gwsd"

    test_mask = df["in_held_out_test"].astype(bool)
    df["split"] = "train"
    df.loc[test_mask, "split"] = "test"

    non_test_idx = df.index[~test_mask]
    _, val_idx = train_test_split(
        non_test_idx,
        test_size=val_ratio,
        stratify=df.loc[non_test_idx, "label"],
        random_state=seed,
    )
    df.loc[val_idx, "split"] = "val"
    return df[["id", "text", "language", "label", "source", "split"]]


def load_semeval_tweeteval(raw_dir: Path) -> pd.DataFrame:
    """Load SemEval-2016 climate stance splits from TweetEval parquet files."""
    frames: list[pd.DataFrame] = []
    split_files = {
        "train": "tweeteval_stance_climate_train.parquet",
        "val": "tweeteval_stance_climate_validation.parquet",
        "test": "tweeteval_stance_climate_test.parquet",
    }
    for split_name, fname in split_files.items():
        part = pd.read_parquet(raw_dir / fname)
        part["label"] = part["label"].map(TWEETEVAL_LABEL_MAP)
        part["id"] = [f"semeval_{split_name}_{i}" for i in range(len(part))]
        part["text"] = part["text"].astype(str).str.strip()
        part["language"] = "en"
        part["source"] = "semeval2016"
        part["split"] = split_name
        frames.append(part[["id", "text", "language", "label", "source", "split"]])
    return pd.concat(frames, ignore_index=True)


def deduplicate_splits(df: pd.DataFrame) -> pd.DataFrame:
    """Deduplicate exact normalized texts while prioritizing test > val > train."""
    split_priority = {"test": 0, "val": 1, "train": 2}
    work = df.copy()
    work["_norm"] = work["text"].str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
    work["_prio"] = work["split"].map(split_priority)
    work = work.sort_values(["_prio", "id"]).drop_duplicates(subset=["_norm"], keep="first")
    return work.drop(columns=["_norm", "_prio"]).reset_index(drop=True)


def build_datasets(
    data_dir: Path,
    force_download: bool = False,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    """Download raw files and export unified train/val/test CSVs."""
    raw_dir = data_dir / "raw"
    proc_dir = data_dir / "processed"
    proc_dir.mkdir(parents=True, exist_ok=True)

    for fname, url in DATA_URLS.items():
        download_file(url, raw_dir / fname, force=force_download)

    gwsd_df = load_gwsd(raw_dir, val_ratio=val_ratio, seed=seed)
    semeval_df = load_semeval_tweeteval(raw_dir)
    combined = deduplicate_splits(pd.concat([gwsd_df, semeval_df], ignore_index=True))

    combined.to_csv(proc_dir / "stance_en_all.csv", index=False)
    splits: dict[str, pd.DataFrame] = {}
    for split_name in ("train", "val", "test"):
        sub = combined[combined["split"] == split_name].reset_index(drop=True)
        sub.to_csv(proc_dir / f"stance_en_{split_name}.csv", index=False)
        splits[split_name] = sub
    return splits


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and prepare climate stance datasets.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Root data directory.")
    parser.add_argument("--force", action="store_true", help="Re-download raw files.")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="GWSD validation ratio.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for split.")
    args = parser.parse_args()

    splits = build_datasets(
        data_dir=args.data_dir,
        force_download=args.force,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    for name, df in splits.items():
        counts = df["label"].value_counts().to_dict()
        sources = df["source"].value_counts().to_dict()
        print(f"[{name}] n={len(df)} | labels={counts} | sources={sources}")


if __name__ == "__main__":
    main()
