"""Translate English climate-stance splits into Hindi (`hi`) and Bengali (`bn`).

Supports:
- `nllb`: `facebook/nllb-200-distilled-600M` (offline HuggingFace model; supports both Hindi & Bengali)
- `gemini`: Gemini API via `google-genai` (uses GEMINI_API_KEY; optional YouTube-style paraphrasing)

Reuses loaded models across splits/languages and saves incremental checkpoints after
every batch so interrupted runs resume cleanly.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time
from typing import Callable, Iterable

import pandas as pd
from tqdm import tqdm

from src.evaluate import read_stance_csv


NLLB_LANG_CODES = {"hi": "hin_Deva", "bn": "ben_Beng"}


class NLLBTranslator:
    """Reusable NLLB-200 translator that keeps the model loaded across splits/languages."""

    def __init__(
        self,
        model_name: str = "facebook/nllb-200-distilled-600M",
        num_beams: int = 1,
        max_len: int = 128,
    ) -> None:
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.num_beams = num_beams
        self.max_len = max_len
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, src_lang="eng_Latn")
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(self.device)
        self.model.eval()

    def translate_batch(self, texts: list[str], target_lang: str) -> list[str]:
        """Translate a single batch of English texts into `target_lang` (`hi` or `bn`)."""
        if target_lang not in NLLB_LANG_CODES:
            raise ValueError(f"Unsupported NLLB language: {target_lang}")
        forced_bos = self.tokenizer.convert_tokens_to_ids(NLLB_LANG_CODES[target_lang])
        with self.torch.no_grad():
            enc = self.tokenizer(
                texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.max_len,
            ).to(self.device)
            gen = self.model.generate(
                **enc,
                forced_bos_token_id=forced_bos,
                max_length=None,
                max_new_tokens=self.max_len,
                num_beams=self.num_beams,
            )
            return self.tokenizer.batch_decode(gen, skip_special_tokens=True)


def make_gemini_translator(
    model_name: str = "gemini-2.5-flash",
    youtube_style: bool = False,
) -> Callable[[list[str], str], list[str]]:
    """Build a batch translation callable backed by `google-genai`."""
    from google import genai

    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise EnvironmentError("Set GEMINI_API_KEY (or GOOGLE_API_KEY) to use the Gemini translation backend.")

    client = genai.Client(api_key=api_key)
    style_note = (
        "Use natural conversational social-media/YouTube comment phrasing while preserving exact stance."
        if youtube_style
        else "Translate faithfully while preserving exact stance, sarcasm, and negation."
    )

    def _translate(texts: list[str], target_lang: str) -> list[str]:
        lang_name = {"hi": "Hindi (Devanagari script)", "bn": "Bengali (Bengali script)"}[target_lang]
        outputs: list[str] = []
        for txt in texts:
            prompt = (
                f"Translate the following comment into {lang_name}. {style_note} "
                f"Return ONLY the translated text.\n\nComment: {txt}"
            )
            resp = client.models.generate_content(model=model_name, contents=prompt)
            outputs.append((resp.text or "").strip())
        return outputs

    return _translate


def _load_cache(cache_path: Path, target_lang: str) -> dict[str, str]:
    """Load previously translated rows from CSV, `.csv.tmp`, and append-only `.ckpt.jsonl`."""
    cache: dict[str, str] = {}
    suffix = f"_{target_lang}"
    for csv_candidate in (cache_path, cache_path.with_suffix(".csv.tmp")):
        if csv_candidate.exists():
            prev = read_stance_csv(csv_candidate)
            for rid, txt in zip(prev["id"].astype(str), prev["text"].astype(str)):
                base_id = rid[: -len(suffix)] if rid.endswith(suffix) else rid
                cache[base_id] = txt

    ckpt_path = cache_path.with_suffix(".ckpt.jsonl")
    if ckpt_path.exists():
        with ckpt_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                cache[str(rec["id"])] = str(rec["text"])
    return cache


def _append_ckpt(ckpt_path: Path, batch_items: list[tuple[str, str]]) -> None:
    """Append newly translated `(id, text)` pairs to `.ckpt.jsonl` without replacing files."""
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    with ckpt_path.open("a", encoding="utf-8") as fh:
        for rid, txt in batch_items:
            fh.write(json.dumps({"id": rid, "text": txt}, ensure_ascii=False) + "\n")


def _write_final_csv(
    df: pd.DataFrame,
    cache: dict[str, str],
    target_lang: str,
    backend: str,
    cache_path: Path,
) -> pd.DataFrame:
    """Persist translated rows to `cache_path` once at the end of a split."""
    done_mask = df["id"].astype(str).isin(cache)
    out = df[done_mask].copy()
    out["id"] = out["id"].astype(str) + f"_{target_lang}"
    out["text"] = df.loc[done_mask, "id"].astype(str).map(cache)
    out["language"] = target_lang
    out["source"] = out["source"].astype(str) + f"_trans_{backend}"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_suffix(".csv.tmp")
    out.to_csv(tmp_path, index=False, encoding="utf-8-sig")
    for attempt in range(5):
        try:
            os.replace(tmp_path, cache_path)
            break
        except PermissionError:
            if attempt == 4:
                try:
                    out.to_csv(cache_path, index=False, encoding="utf-8-sig")
                except PermissionError:
                    print(f"[warn] {cache_path} locked by another process; kept {tmp_path} ({len(out)} rows).")
                break
            time.sleep(0.3 * (attempt + 1))
    return out


def translate_dataframe(
    df: pd.DataFrame,
    target_lang: str,
    backend: str,
    cache_path: Path,
    batch_fn: Callable[[list[str], str], list[str]],
    batch_size: int = 32,
) -> pd.DataFrame:
    """Translate a dataframe incrementally using append-only `.ckpt.jsonl` checkpoints."""
    cache = _load_cache(cache_path, target_lang)
    ckpt_path = cache_path.with_suffix(".ckpt.jsonl")

    missing = df[~df["id"].astype(str).isin(cache)].copy()
    if not missing.empty:
        ids = missing["id"].astype(str).tolist()
        texts = missing["text"].astype(str).tolist()
        for start in tqdm(range(0, len(texts), batch_size), desc=f"{backend} -> {target_lang} ({cache_path.stem})"):
            b_ids = ids[start : start + batch_size]
            b_texts = texts[start : start + batch_size]
            translated = batch_fn(b_texts, target_lang)
            pairs = list(zip(b_ids, translated))
            for rid, tr_txt in pairs:
                cache[rid] = tr_txt
            _append_ckpt(ckpt_path, pairs)

    return _write_final_csv(df, cache, target_lang, backend, cache_path)


def merge_indic_splits(proc_dir: Path, langs: Iterable[str]) -> None:
    """Combine translated Hindi/Bengali splits into unified multilingual train/val/test CSVs."""
    for split in ("train", "val", "test"):
        parts: list[pd.DataFrame] = []
        for lang in langs:
            p = proc_dir / f"stance_{lang}_{split}.csv"
            tmp_p = p.with_suffix(".csv.tmp")
            candidates = [c for c in (p, tmp_p) if c.exists()]
            if candidates:
                best = max(candidates, key=lambda c: c.stat().st_size)
                parts.append(read_stance_csv(best))
        if parts:
            merged = pd.concat(parts, ignore_index=True)
            merged.to_csv(proc_dir / f"stance_indic_{split}.csv", index=False, encoding="utf-8-sig")
            print(f"[merged indic {split}] n={len(merged)} | langs={merged['language'].value_counts().to_dict()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Translate stance splits into Hindi and Bengali.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--langs", nargs="+", default=["hi", "bn"], choices=["hi", "bn"])
    parser.add_argument("--splits", nargs="+", default=["val", "test", "train"], choices=["train", "val", "test"])
    parser.add_argument("--backend", default="nllb", choices=["nllb", "gemini"])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-beams", type=int, default=1)
    parser.add_argument("--max-len", type=int, default=128)
    parser.add_argument("--limit", type=int, default=0, help="Optional max rows per split (0 = all).")
    parser.add_argument("--youtube-style", action="store_true", help="Gemini only: conversational YouTube phrasing.")
    args = parser.parse_args()

    if args.backend == "nllb":
        translator = NLLBTranslator(num_beams=args.num_beams, max_len=args.max_len)
        batch_fn = translator.translate_batch
    else:
        batch_fn = make_gemini_translator(youtube_style=args.youtube_style)

    proc_dir = args.data_dir / "processed"
    for split in args.splits:
        src_path = proc_dir / f"stance_en_{split}.csv"
        if not src_path.exists():
            raise FileNotFoundError(f"Missing {src_path}. Run `python -m src.download_datasets` first.")
        df = read_stance_csv(src_path)
        if args.limit > 0:
            df = df.head(args.limit).copy()
        for lang in args.langs:
            out_path = proc_dir / f"stance_{lang}_{split}.csv"
            translate_dataframe(
                df=df,
                target_lang=lang,
                backend=args.backend,
                cache_path=out_path,
                batch_fn=batch_fn,
                batch_size=args.batch_size,
            )
    merge_indic_splits(proc_dir, args.langs)


if __name__ == "__main__":
    main()
