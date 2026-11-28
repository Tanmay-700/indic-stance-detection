"""Script to publish the fine-tuned IndicBERTv2 climate stance model to Hugging Face Model Hub.

Creates the model repository, uploads model weights and tokenizer, and sets up
the interactive Inference API Widget with Hindi and Bengali sample inputs.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from huggingface_hub import HfApi, create_repo

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CKPT = ROOT / "outputs" / "indicbert_v2" / "best_checkpoint"

MODEL_CARD_TEMPLATE = """---
language:
- hi
- bn
- en
license: mit
tags:
- text-classification
- stance-detection
- climate-change
- global-warming
- indic-nlp
- transformers
- indicbert
pipeline_tag: text-classification
widget:
- text: "जलवायु परिवर्तन और ग्लोबल वार्मिंग हमारी धरती के लिए बहुत गंभीर खतरा है 🌍"
  example_title: "Hindi Pro-Climate (Favour)"
- text: "ग्लोबल वार्मिंग बस एक अफवाह है, मौसम तो हमेशा बदलता रहता है।"
  example_title: "Hindi Skeptic (Against)"
- text: "जलবায়ু পরিবর্তন আমাদের ভবিষ্যৎ প্রজন্মের জন্য এক ভয়াবহ সংকট।"
  example_title: "Bengali Pro-Climate (Favour)"
- text: "গাছ কেটে ফেললে কোনো ক্ষতি হয় না, প্রকৃতি নিজেই সব ঠিক করে নেবে।"
  example_title: "Bengali Skeptic (Against)"
- text: "आज दिल्ली में हल्की बारिश हो रही है और मौसम काफी सुहावना है।"
  example_title: "Hindi Neutral (None)"
---

# IndicBERTv2 for Climate Change Stance Detection (Hindi & Bengali)

Fine-tuned transformer model for automated 3-class stance classification on social media comments relative to the claim:
> *"Climate change and global warming is a serious concern."*

- **Institution:** Bennett University (CSET 346: Natural Language Processing)
- **Group ID:** J03
- **Base Model:** `ai4bharat/IndicBERTv2-MLM-only`
- **Languages:** Hindi (हिंदी), Bengali (বাংলা), Hinglish, Banglish, English
- **Macro-F1 Score:** **0.7172** | **Accuracy:** **74.25%**

## Classes
- **`Favour`**: Supports climate action; validates the reality and urgency of global warming.
- **`Against`**: Climate change skepticism, denialism, or minimization.
- **`None`**: Neutral observation, weather reports, or off-topic commentary.

## Usage via Python (`transformers`)

```python
from transformers import pipeline

classifier = pipeline("text-classification", model="{repo_id}")
result = classifier("जलवायु परिवर्तन और ग्लोबल वार्मिंग हमारी धरती के लिए बहुत गंभीर खतरा है 🌍")
print(result)
```
"""


def upload_model(
    repo_id: str,
    token: str,
    checkpoint_dir: Path = DEFAULT_CKPT,
    private: bool = False,
) -> str:
    """Upload checkpoint directory to Hugging Face Model Hub."""
    if not checkpoint_dir.exists():
        raise FileNotFoundError(f"Checkpoint directory {checkpoint_dir} does not exist.")

    api = HfApi(token=token)

    print(f"Creating repository '{repo_id}' on Hugging Face (exist_ok=True)...")
    create_repo(repo_id=repo_id, token=token, repo_type="model", private=private, exist_ok=True)

    # Prepare README.md / Model Card with widget config
    readme_content = MODEL_CARD_TEMPLATE.format(repo_id=repo_id)
    readme_path = checkpoint_dir / "README.md"
    readme_path.write_text(readme_content, encoding="utf-8")

    print(f"Uploading files from {checkpoint_dir} to https://huggingface.co/{repo_id}...")
    api.upload_folder(
        folder_path=str(checkpoint_dir),
        repo_id=repo_id,
        repo_type="model",
        token=token,
    )

    url = f"https://huggingface.co/{repo_id}"
    print(f"\nSuccessfully published model to Hugging Face Model Hub!")
    print(f"URL: {url}")
    return url


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload fine-tuned IndicBERTv2 to Hugging Face Model Hub.")
    parser.add_argument("--repo-id", type=str, required=True, help="Repo ID (e.g., username/indic-climate-stance).")
    parser.add_argument("--token", type=str, required=True, help="Hugging Face Access Token (with write permission).")
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CKPT, help="Path to checkpoint directory.")
    parser.add_argument("--private", action="store_true", help="Make model private.")
    args = parser.parse_args()

    upload_model(
        repo_id=args.repo_id,
        token=args.token,
        checkpoint_dir=args.checkpoint_dir,
        private=args.private,
    )


if __name__ == "__main__":
    main()
