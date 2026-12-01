"""Test support for the single codebook aspect proposed by each retained topic.

The fixed hypotheses and equal-odds threshold are independent of review and
sentence polarity. Non-entailment abstains; it does not assign a new aspect.
"""
import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from refined_models import fetch

REPOSITORY = "MoritzLaurer/deberta-v3-base-zeroshot-v2.0"
REVISION = "8e7e5af5983a0ddb1a5b45a38b129ab69e2258e8"
MODEL_DIR = Path(".models") / f"aspect-entailment-{REVISION}"
THRESHOLD = 0.5
FILES = ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
         "special_tokens_map.json", "added_tokens.json", "spm.model")
# Each hypothesis describes a judgment about a craft dimension. Support can be
# expressed through praise, criticism, or an explicitly mixed judgment.
HYPOTHESES = {
    "Acting and casting": "The reviewer evaluates an acting performance or how well someone was cast.",
    "Plot and resolution": "The reviewer evaluates how well the story, its twists, or its ending works.",
    "Characterization": "The reviewer evaluates how well the film develops or portrays its fictional characters.",
    "Screenwriting and dialogue": "The reviewer evaluates the quality of the script or the dialogue.",
    "Direction": "The reviewer evaluates the director's choices or skill in directing this film.",
    "Pacing and runtime": "The reviewer evaluates the film's pace, duration, or ability to sustain momentum.",
    "Cinematography and design": "The reviewer evaluates the cinematography, visual style, settings, or costume design.",
    "Music and sound": "The reviewer evaluates the music, songs, soundtrack, or sound design.",
    "Humor": "The reviewer evaluates how well the movie's comedy, jokes, or comic timing works.",
    "Effects and animation": "The reviewer evaluates the quality of the animation or special effects.",
    "Action set pieces": "The reviewer evaluates how well the fight scenes, stunts, chases, or action sequences work.",
    "Originality and adaptation": "The reviewer evaluates the movie's originality or how well it compares with the work it adapts or follows.",
    "Horror and scare appeal": "The reviewer evaluates how well the movie works as horror or how scary it is.",
    "Relationships and chemistry": "The reviewer evaluates the chemistry or credibility of a relationship on screen.",
    "Family audience fit": "The reviewer evaluates whether the movie suits children, families, or particular ages.",
}


def model_assets():
    base = f"https://huggingface.co/{REPOSITORY}/resolve/{REVISION}"
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch, [(MODEL_DIR / name, f"{base}/{name}") for name in FILES]))


def proposed(refined):
    keys = ["review_id", "sentence_id"]
    sentences = pd.read_csv(refined / "sentences.csv.gz", usecols=keys+["topic_id","masked_text"])
    crosswalk = pd.read_csv(refined / "topic_crosswalk.csv", usecols=["topic_id","aspect"])
    sentences = sentences.merge(crosswalk, on="topic_id", how="left", validate="many_to_one")
    frame = sentences.dropna(subset=["aspect"]).copy().reset_index(drop=True)
    if set(frame.aspect) - set(HYPOTHESES):
        raise ValueError("The proposed codebook contains a label without a confirmation hypothesis.")
    assert not frame.duplicated(keys).any() and frame.masked_text.notna().all()
    return frame


def score(frame, device, batch_size):
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR, local_files_only=True)
    model.to(device).eval()
    if device in ("mps", "cuda"):
        model.half()
    label = model.config.label2id["entailment"]
    assert model.config.num_labels == 2
    out = np.empty(len(frame), dtype=np.float32)
    # Keep every token up to the model's 512-token limit; truncate only the
    # premise if the paired input exceeds that limit. Count such cases.
    encoded = tokenizer(frame.masked_text.tolist(), frame.aspect.map(HYPOTHESES).tolist(),
                        padding=False, truncation=False, verbose=False)
    lengths = np.fromiter((len(row) for row in encoded["input_ids"]), dtype=np.int32)
    order = np.argsort(lengths, kind="stable")
    truncated = np.flatnonzero(lengths > 512)
    if truncated.size:
        shorter = tokenizer(frame.masked_text.iloc[truncated].tolist(),
                            frame.aspect.iloc[truncated].map(HYPOTHESES).tolist(),
                            truncation="only_first", max_length=512, padding=False)
        for i, index in enumerate(truncated):
            for field in encoded:
                encoded[field][index] = shorter[field][i]
    with torch.inference_mode():
        for start in range(0, len(frame), batch_size):
            ix = order[start:start + batch_size]
            batch = {field:[items[i] for i in ix] for field,items in encoded.items()}
            tensors = tokenizer.pad(batch, return_tensors="pt").to(device)
            # DeBERTa's model config specifies type_vocab_size=0.
            logits = model(input_ids=tensors.input_ids, attention_mask=tensors.attention_mask).logits
            out[ix] = logits.float().softmax(dim=-1)[:,label].cpu().numpy()
            if start % (batch_size * 100) == 0:
                print(f"Scored {min(start+batch_size,len(frame)):,}/{len(frame):,}", flush=True)
    if not np.isfinite(out).all() or out.min() < 0 or out.max() > 1:
        raise ValueError("Invalid entailment scores")
    return out, len(truncated)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refined", type=Path, default=Path("outputs/refined"))
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--device", choices=["cpu","mps","cuda"],
                        default="cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    args = parser.parse_args()
    model_assets()
    frame = proposed(args.refined)
    print(f"Evaluating {len(frame):,} proposed assignments on {args.device}", flush=True)
    values, truncated = score(frame, args.device, args.batch_size)
    result = frame[["review_id","sentence_id","aspect"]].assign(
        entailment_score=values, confirmed=values>=THRESHOLD)
    result.to_csv(args.refined / "aspect_evidence.csv.gz", index=False)
    counts = result.groupby("aspect").confirmed.agg(["sum","count"])
    details = {"model": REPOSITORY, "revision": REVISION, "threshold": THRESHOLD, "device": args.device,
               "n_scored":len(frame), "n_confirmed":int(result.confirmed.sum()),
               "n_truncated":truncated, "per_aspect":counts.to_dict("index"), "hypotheses":HYPOTHESES}
    (args.refined / "aspect_evidence_summary.json").write_text(json.dumps(details, indent=2) + "\n")
    print(f"Confirmed {result.confirmed.sum():,}/{len(frame):,}; truncated {truncated:,} premises", flush=True)


if __name__ == "__main__":
    main()
