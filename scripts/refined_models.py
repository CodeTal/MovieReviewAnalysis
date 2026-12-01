"""Fetch pinned public model artifacts (no movie or review data downloads)."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import subprocess
import zipfile

MODELS = Path(".models")
SST = MODELS / "sst2"
MINILM = MODELS / "minilm"
NER = MODELS / "spacy" / "en_core_web_sm" / "en_core_web_sm-3.8.0"
SST_REV = "714eb0fa89d2f80546fda750413ed43d93601a13"
MINILM_REV = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


def fetch(job):
    dest, url = job
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    subprocess.run(["curl", "-fsSL", "--retry", "3", "--connect-timeout", "20",
                    "-o", str(tmp), url], check=True)
    tmp.replace(dest)


def prepare():
    resources = [(SST, "distilbert/distilbert-base-uncased-finetuned-sst-2-english",
                  SST_REV, "config.json model.safetensors tokenizer_config.json vocab.txt"),
                 (MINILM, "sentence-transformers/all-MiniLM-L6-v2", MINILM_REV,
                  "config.json model.safetensors tokenizer.json tokenizer_config.json vocab.txt special_tokens_map.json modules.json sentence_bert_config.json config_sentence_transformers.json 1_Pooling/config.json")]
    jobs = [(root / name, f"https://huggingface.co/{repo}/resolve/{rev}/{name}")
            for root, repo, rev, files in resources for name in files.split()]
    wheel = MODELS / "spacy" / "en_core_web_sm-3.8.0-py3-none-any.whl"
    jobs.append((wheel, "https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/" + wheel.name))
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(fetch, jobs))
    expected = {SST / "model.safetensors": "7c3919835e442510166d267fe7cbe847e0c51cd26d9ba07b89a57b952b49b8aa",
                MINILM / "model.safetensors": "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db",
                wheel: "1932429db727d4bff3deed6b34cfc05df17794f4a52eeb26cf8928f7c1a0fb85"}
    for artifact, checksum in expected.items():
        with artifact.open("rb") as fh:
            if hashlib.file_digest(fh, "sha256").hexdigest() != checksum:
                raise ValueError(f"Model checksum mismatch for {artifact}")
    if not (NER / "config.cfg").exists():
        with zipfile.ZipFile(wheel) as z:
            z.extractall(wheel.parent)


if __name__ == "__main__":
    prepare()
