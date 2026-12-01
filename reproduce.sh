#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
py=.venv/bin/python
if [[ ! -x "$py" ]]; then
  uv venv --python 3.11 .venv
  uv pip sync --python "$py" requirements.lock
fi
export TOKENIZERS_PARALLELISM=false
export PYTHONHASHSEED=0
export OMP_NUM_THREADS=4
export VECLIB_MAXIMUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
mkdir -p outputs/{audit,baseline,refined,segments,main}
"$py" scripts/provenance.py --check
case "${1:-analysis}" in
  full)
    "$py" scripts/refined_models.py
    "$py" scripts/baseline.py
    "$py" scripts/refined_sample.py
    "$py" scripts/refined_sentiment.py
    "$py" scripts/baseline_matched.py
    "$py" scripts/refined_check_scores.py
    "$py" scripts/refined_sentences.py
    "$py" scripts/mask_check.py
    "$py" scripts/refined_topics.py
    "$py" scripts/refined_code.py
    "$py" scripts/refined_explicit.py
    "$py" scripts/confirm_aspects.py
    "$py" scripts/segments_sample.py
    "$py" scripts/segments_fit.py
    ;;
  analysis) ;;
  *) echo 'Usage: ./reproduce.sh [analysis|full]' >&2; exit 2 ;;
esac
"$py" scripts/final_aspects.py
"$py" scripts/review_checks.py
"$py" scripts/sentence_audit.py draw
"$py" scripts/sentence_audit.py score
"$py" scripts/sentence_audit.py draw --final
"$py" scripts/sentence_audit.py score --final
"$py" scripts/main_analysis.py
"$py" scripts/main_analysis.py --compare-baseline
"$py" scripts/segments_aspects.py
"$py" scripts/figures.py
"$py" scripts/verify.py
"$py" scripts/report.py
