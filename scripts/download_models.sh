#!/usr/bin/env bash
# One-time, ONLINE model download step. Run this once with internet access
# (e.g. on the build host or inside the app container before disconnecting
# it from the network) -- nothing in the runtime path calls out afterwards.
#
# IMPORTANT: this script downloads model *weights* for packages that must
# already be installed. It does not install the Python packages themselves.
# Run this first, in the same environment you'll run the app in:
#   pip install -e ".[ocr,lang,dev]"
#
# Usage: ./scripts/download_models.sh [models_dir]
# (On native Windows, run this via Git Bash: `bash scripts/download_models.sh`
#  -- a bare PowerShell/cmd session won't execute a .sh file directly.)
#
# If you're deploying with docker-compose.yml, run this INSIDE the app
# container instead of on the host, so the Hugging Face / PaddleOCR / Stanza
# caches land in the same paths (/root/.cache/huggingface, /root/.paddleocr,
# /root/stanza_resources) that docker-compose.yml bind-mounts to
# ./hf_cache, ./paddleocr_cache, ./stanza_cache on the host:
#   docker compose run --rm --no-deps app bash scripts/download_models.sh ./models
# Running it directly on the host (no Docker) is fine too -- it just uses
# your normal user cache directories, which is what a non-Docker run of the
# app expects.

set -uo pipefail  # no -e: one missing optional package must not silently kill every later step

MODELS_DIR="${1:-./models}"
mkdir -p "$MODELS_DIR"

SKIPPED=()

require_module() {
  # Usage: require_module <import-name>
  python -c "import $1" >/dev/null 2>&1
}

VLLM_MODEL_REPO="${VLLM_MODEL_REPO:-google/gemma-4-31B-it}"

if [ "${SKIP_VLLM_WEIGHTS:-0}" = "1" ]; then
  echo "== vLLM/Hugging Face weights: skipped (SKIP_VLLM_WEIGHTS=1) =="
  echo "   (Ollama backend selected -- the Gemma models were already pulled via 'ollama pull'.)"
  echo
else
echo "== Gemma weights: $VLLM_MODEL_REPO (~62GB for Gemma 4 31B; gated: accept its license, then 'hf auth login') =="
echo "Verify this is still the repo you want (see scripts/verify_vllm_launch.py"
echo "to check it against the current Hugging Face listing) before this runs."
# `huggingface-cli` was renamed to `hf` in newer huggingface_hub releases;
# prefer `hf` and fall back to the old name for older installs.
if command -v hf >/dev/null 2>&1; then
  HF_DOWNLOAD_CMD=(hf download)
elif command -v huggingface-cli >/dev/null 2>&1; then
  HF_DOWNLOAD_CMD=(huggingface-cli download)
else
  HF_DOWNLOAD_CMD=()
fi

if [ "${#HF_DOWNLOAD_CMD[@]}" -gt 0 ]; then
  # Deliberately NOT --local-dir: this downloads into the standard HF hub
  # cache layout (respecting $HF_HOME if set), which is what lets vLLM
  # resolve the model BY REPO ID while offline (HF_HUB_OFFLINE=1) -- both
  # locally and via the ./hf_cache bind mount in docker-compose.yml.
  "${HF_DOWNLOAD_CMD[@]}" "$VLLM_MODEL_REPO" || SKIPPED+=("Gemma weights: $VLLM_MODEL_REPO")
else
  echo "[skip] Neither 'hf' nor 'huggingface-cli' found. Install with:"
  echo "       pip install -U \"huggingface_hub[cli]\""
  echo "       then re-run, or run directly:"
  echo "       hf download $VLLM_MODEL_REPO"
  SKIPPED+=("Gemma weights: $VLLM_MODEL_REPO")
fi
echo
fi

echo "== fastText language-id model (lid.176, ~125MB) =="
if [ -f "$MODELS_DIR/lid.176.bin" ]; then
  echo "already present: $MODELS_DIR/lid.176.bin"
else
  echo "Downloading -- this is ~125MB and may take a few minutes depending on"
  echo "your connection. curl's progress meter updates in place (carriage"
  echo "returns), so it can look frozen in some terminals/log viewers even"
  echo "while it's actively transferring; check the file size growing in"
  echo "another terminal if you're unsure (ls -la \"$MODELS_DIR\")."
  if curl -fL -o "$MODELS_DIR/lid.176.bin.part" \
      "https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin"; then
    mv "$MODELS_DIR/lid.176.bin.part" "$MODELS_DIR/lid.176.bin"
    echo "done: $MODELS_DIR/lid.176.bin"
  else
    echo "[skip] fastText download failed -- check connectivity and retry."
    rm -f "$MODELS_DIR/lid.176.bin.part"
    SKIPPED+=("fastText lid.176")
  fi
fi
echo

echo "== spaCy small pipelines (en, fr, es, it, de) =="
if require_module spacy; then
  for model in en_core_web_sm fr_core_news_sm es_core_news_sm it_core_news_sm de_core_news_sm; do
    python -m spacy download "$model" || SKIPPED+=("spacy:$model")
  done
else
  echo "[skip] spacy is not installed in this Python environment."
  echo "       Run: pip install -e \".[lang]\"  (then re-run this script)"
  SKIPPED+=("spacy (all models)")
fi
echo

echo "== Stanza pipelines (ar, he) =="
if require_module stanza; then
  python -c "import stanza; stanza.download('ar'); stanza.download('he')" || SKIPPED+=("stanza:ar/he")
else
  echo "[skip] stanza is not installed in this Python environment."
  echo "       Run: pip install -e \".[lang]\"  (then re-run this script)"
  SKIPPED+=("stanza (ar/he)")
fi
echo

echo "== Legal retrieval models (Hugging Face cache): embedder + reranker =="
# config.yaml legal.retrieval.embedding_model / reranker_model (BAAI/bge-m3, BAAI/bge-reranker-v2-m3);
# without this they download on the first Legal question.
if require_module docslides && require_module huggingface_hub; then
  python - <<'EOF' || SKIPPED+=("Legal retrieval models (bge-m3 / bge-reranker-v2-m3)")
from huggingface_hub import list_repo_files, snapshot_download
from docslides.config import get_config
r = get_config().legal.retrieval
for repo in [m for m in (r.embedding_model, r.reranker_model) if m]:
    files = list_repo_files(repo)
    ignore = ["onnx/*", "*.onnx", "*.onnx_data", "imgs/*", "*.png", "*.jpg"]
    if any(f.endswith(".safetensors") and "/" not in f for f in files):
        ignore += ["*.bin", "*.pt", "*.h5", "*.msgpack", "*.ot"]
    print("downloading", repo, flush=True)
    snapshot_download(repo, ignore_patterns=ignore)
EOF
else
  echo "[skip] docslides / huggingface_hub not installed in this Python environment."
  SKIPPED+=("Legal retrieval models")
fi
echo

echo "== PaddleOCR PP-OCRv6 / PaddleOCR-VL model weights =="
if require_module paddleocr; then
  echo "Triggering first-use download for each language (writes to ~/.paddleocr)..."
  # paddleocr 3.x removed use_angle_cls/show_log/use_gpu (now
  # use_textline_orientation/device, or just rely on defaults) -- kwargs it
  # doesn't recognize raise ValueError rather than being ignored, so keep
  # this call minimal and version-tolerant.
  python - <<'EOF' || true
from paddleocr import PaddleOCR, PaddleOCRVL
for lang in ["en", "fr", "es", "it", "de", "german"]:
    try:
        PaddleOCR(lang=lang)
    except Exception as exc:
        print(f"[warn] PaddleOCR(lang={lang!r}) failed: {exc}")
try:
    PaddleOCRVL()
except Exception as exc:
    print(f"[warn] PaddleOCRVL() failed: {exc}")
EOF
else
  echo "[skip] paddleocr is not installed in this Python environment."
  echo "       Run: pip install -e \".[ocr]\"  (then re-run this script)"
  SKIPPED+=("paddleocr/paddleocr-vl weights")
fi
echo

echo "== Surya OCR (Hebrew primary, Arabic GPU fallback) =="
if require_module surya; then
  echo "Triggering first-use download from Hugging Face..."
  # surya-ocr's API was rewritten around its "Predictor" classes
  # (surya.detection.DetectionPredictor / surya.recognition.
  # RecognitionPredictor); the old surya.model.* module path is gone.
  # Since 0.16 RecognitionPredictor wraps a shared FoundationPredictor
  # (same construction as src/docslides/ocr/engines.py's SuryaEngine).
  # Predictor.__init__ loads (and thus downloads) weights eagerly.
  python - <<'EOF' || true
from surya.detection import DetectionPredictor
from surya.foundation import FoundationPredictor
from surya.recognition import RecognitionPredictor
DetectionPredictor()
RecognitionPredictor(FoundationPredictor())
EOF
else
  echo "[skip] surya (surya-ocr) is not installed in this Python environment."
  echo "       Run: pip install -e \".[ocr]\"  (then re-run this script)"
  SKIPPED+=("surya weights")
fi
echo

echo "== Tesseract language packs =="
echo "Installed via apt in docker/Dockerfile.app (tesseract-ocr-{eng,fra,spa,ita,deu,ara,heb})."
echo "Outside Docker, install tesseract-ocr plus those language packs via your"
echo "OS package manager (or the UB-Mannheim installer on Windows, selecting"
echo "the same language packs during setup)."
echo

echo "== MinerU (magic-pdf) layout/table/formula model weights =="
if require_module magic_pdf; then
  MINERU_DIR="$MODELS_DIR/mineru"
  mkdir -p "$MINERU_DIR"
  python - <<EOF || SKIPPED+=("MinerU model weights (see warning above)")
import json
from pathlib import Path
from huggingface_hub import snapshot_download

models_dir = Path("$MINERU_DIR")
try:
    snapshot_download(repo_id="opendatalab/PDF-Extract-Kit-1.0", local_dir=str(models_dir / "pek"))
    snapshot_download(repo_id="hantian/layoutreader", local_dir=str(models_dir / "lr"))
except Exception as exc:
    print(f"[warn] MinerU model download failed: {exc}")
    print("       Repo IDs drift across magic-pdf releases -- check the current")
    print("       instructions at https://github.com/opendatalab/MinerU for the")
    print("       installed version and download manually.")
    raise SystemExit(1)

config_path = Path.home() / "magic-pdf.json"
config = {}
if config_path.exists():
    try:
        config = json.loads(config_path.read_text())
    except Exception:
        config = {}
# "models-dir" must point at the "models" subfolder INSIDE the
# PDF-Extract-Kit-1.0 download (it expects Layout/, MFD/, MFR/, TabRec/
# directly inside it -- see resources/model_config/model_configs.yaml --
# and the repo itself nests those one level under its own "models/" dir,
# not at its root). layoutreader is a separate, optional key: magic_pdf
# falls back to downloading hantian/layoutreader from Hugging Face at
# runtime if this path doesn't exist, so it's a soft dependency.
config["models-dir"] = str(models_dir / "pek" / "models")
config["layoutreader-model-dir"] = str(models_dir / "lr")
config.setdefault("device-mode", "cpu")
# magic_pdf's default layout model (layoutlmv3) needs detectron2, which has
# no prebuilt wheel on most platforms and is painful to build from source.
# doclayout_yolo is bundled in the [full] extra and needs no detectron2 --
# use it instead.
config.setdefault("layout-config", {"model": "doclayout_yolo"})
config_path.write_text(json.dumps(config, indent=2))
print(f"wrote {config_path}")
EOF
  echo "Patching known magic-pdf/fasttext upstream bugs (see scripts/patch_mineru.py)..."
  python scripts/patch_mineru.py
else
  echo "[skip] magic_pdf is not installed in this Python environment."
  echo "       Run: pip install -e \".[ingestion-mineru]\"  (then re-run this script)"
  SKIPPED+=("MinerU model weights [magic_pdf not installed]")
fi
echo

if [ "${#SKIPPED[@]}" -eq 0 ]; then
  echo "Done. Everything downloaded successfully."
else
  echo "Finished with ${#SKIPPED[@]} step(s) skipped:"
  for item in "${SKIPPED[@]}"; do
    echo "  - $item"
  done
  echo "Install the missing extras (see messages above) and re-run this script"
  echo "-- it's safe to re-run; already-downloaded files are left in place."
fi
echo "Nothing in the runtime path (src/docslides/**) makes network calls at inference time."
