#!/usr/bin/env bash
# One-shot setup for macOS/Linux: creates the venv, installs every Python
# dependency (core + OCR + language + MinerU ingestion extras), sets up the
# LLM backend appropriate for THIS machine's hardware (vLLM on an NVIDIA GPU,
# Ollama everywhere else -- CPU, AMD, Apple Silicon), and downloads every
# model weight the app needs (the chat model, fastText, spaCy, Stanza,
# PaddleOCR, Surya, MinerU).
#
# This is the ONLY online step. Nothing under src/docslides/** calls out to
# the internet at request time -- see README.md.
#
# Usage:
#   ./scripts/setup.sh [models_dir]
#
# Env overrides:
#   VLLM_MODEL_REPO      vLLM path model repo (general chat + Legal tab).
#                        default: google/gemma-4-31B-it (gated: accept its
#                        license on huggingface.co and `hf auth login` first)
#   OLLAMA_MODEL         Ollama path Gemma tag for both the Legal tab and the
#                        general chat (chat, rewrite, slides, the glossary work
#                        around translation). default: gemma4:31b (Gemma 4 31B
#                        dense, 4-bit, ~20GB; ~25GB resident with the 16k
#                        context). Under 32GB of RAM, or on a CPU-only Linux
#                        host, it falls back to gemma4:12b (Gemma 4 12B), under
#                        12GB to gemma3:4b-it-qat. Gemma runs with thinking
#                        off (Gemma 3 has no thinking mode; Gemma 4's stays
#                        off): *_SUPPORTS_THINKING=false.
#   OLLAMA_TRANSLATE_MODEL  TranslateGemma tag that translates documents.
#                        default: the size matching OLLAMA_MODEL --
#                        translategemma:27b with gemma4:31b, :12b with
#                        gemma4:12b, :4b with gemma3:4b-it-qat.
#   LEGAL_CONTEXT_LENGTH Legal tab context window (Ollama num_ctx). default:
#                        16384 -- the evidence budget plus the thinking pass
#                        (config/config.yaml legal.orchestrator.max_model_len).
#   FORCE_BACKEND        "vllm" or "ollama" -- skip GPU auto-detection
#   SKIP_MINERU=1     skip the magic-pdf (MinerU) extra -- it has a known
#                     dependency conflict with gradio's huggingface-hub pin
#                     (see the warning this script prints). PDF ingestion
#                     still works without it via the PyMuPDF fallback;
#                     DOCX/PPTX/XLSX/image ingestion will not.
#   SKIP_HEAVY_OCR=1  skip paddleocr/paddlepaddle/surya-ocr (large, slow to
#                     build on some platforms); the Tesseract bindings are
#                     still installed
#
# macOS: Homebrew (https://brew.sh) installs the system tools -- Python 3.11
# when no 3.10-3.12 is found (with Tk, for the gui/*.command launcher),
# Ollama, Tesseract and its language data, LibreOffice. Run this script in Terminal the first time: if
# Homebrew is missing it is installed, which asks for your Mac password once.
#   LPJ_RAG_DIR       the Agentic RAG tab's LPJ pipeline (package lpj_rag).
#                     default: RAG_LPJ/pipeline inside this repo. Setup creates
#                     its .venv, installs requirements-agentic-rag.txt into it and
#                     downloads its models; skipped if the folder is missing.
#   SKIP_AGENTIC_RAG=1  skip that step
#   SKIP_EVAL_JUDGE=1   don't pull the eval judge model (legal.judge_model, gpt-oss:20b)

set -uo pipefail  # no -e: one missing optional package must not kill every later step

cd "$(dirname "${BASH_SOURCE[0]}")/.."
REPO_ROOT="$(pwd)"
MODELS_DIR="${1:-./models}"
mkdir -p "$MODELS_DIR"

SKIPPED=()
OS_NAME="$(uname -s)"

# Homebrew's own environment, from where it installs (Apple Silicon, then Intel). A shell opened
# from Finder (gui/*.command) or a fresh install may not have it on PATH yet.
brew_shellenv() {
  local b
  for b in /opt/homebrew/bin/brew /usr/local/bin/brew; do
    if [ -x "$b" ]; then eval "$("$b" shellenv)"; return 0; fi
  done
  return 1
}

if [ "$OS_NAME" = "Darwin" ]; then
  echo "== [0/7] macOS: Homebrew and the Command Line Tools =="
  command -v brew >/dev/null 2>&1 || brew_shellenv || true
  if ! command -v brew >/dev/null 2>&1; then
    if [ -t 0 ]; then
      echo "Installing Homebrew (https://brew.sh) -- it asks for your Mac password once and"
      echo "installs Apple's Command Line Tools with it..."
      /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)" || true
      brew_shellenv || true
    fi
    if ! command -v brew >/dev/null 2>&1; then
      echo "[skip] Homebrew is not installed, so Ollama, Tesseract and LibreOffice can't be either."
      echo "       Open Terminal, run this script there (it installs Homebrew), or install it from https://brew.sh."
      SKIPPED+=("Homebrew: run ./scripts/setup.sh in Terminal (or install from https://brew.sh), then re-run")
    fi
  fi
  if command -v brew >/dev/null 2>&1; then
    echo "homebrew: $(brew --prefix)"
    # Every new Terminal -- and so gui/*.command and the app it starts -- finds the tools Homebrew installs.
    if ! grep -qs "brew shellenv" "$HOME/.zprofile"; then
      echo "eval \"\$($(brew --prefix)/bin/brew shellenv)\"" >> "$HOME/.zprofile"
      echo "added Homebrew to ~/.zprofile"
    fi
  fi
  if ! xcode-select -p >/dev/null 2>&1; then
    echo "[note] Apple's Command Line Tools are missing (compilers for Python packages without a wheel)."
    echo "       A dialog asks to install them: accept, let it finish, then re-run this script."
    xcode-select --install >/dev/null 2>&1 || true
    SKIPPED+=("Xcode Command Line Tools: accept the install dialog (or run: xcode-select --install), then re-run")
  fi
  echo
fi

echo "== [1/7] Locating Python (3.10-3.12) =="
PYTHON_BIN=""
# PATH first, then where Homebrew and the python.org installer put them on macOS (a shell opened
# from Finder may not have those on PATH).
PY_CANDIDATES=(python3.12 python3.11 python3.10 python3 python)
if [ "$OS_NAME" = "Darwin" ]; then
  for v in 3.12 3.11 3.10; do
    PY_CANDIDATES+=("/opt/homebrew/bin/python$v" "/usr/local/bin/python$v"
                    "/Library/Frameworks/Python.framework/Versions/$v/bin/python$v")
  done
fi
find_python() {
  local cand ver
  for cand in "${PY_CANDIDATES[@]}"; do
    if command -v "$cand" >/dev/null 2>&1; then
      ver="$("$cand" -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")' 2>/dev/null)"
      case "$ver" in
        3.10|3.11|3.12) PYTHON_BIN="$cand"; return 0 ;;
      esac
    fi
  done
  return 1
}
find_python
if [ -z "$PYTHON_BIN" ] && [ "$OS_NAME" = "Darwin" ] && command -v brew >/dev/null 2>&1; then
  echo "No Python 3.10-3.12 found -- installing Python 3.11 (and Tk, for the launcher) with Homebrew..."
  brew install python@3.11 python-tk@3.11 && find_python
fi
if [ -z "$PYTHON_BIN" ]; then
  echo "[fatal] No Python 3.10-3.12 found on PATH. Install one (e.g. 'brew install python@3.11' on macOS) and re-run."
  exit 1
fi
echo "using $("$PYTHON_BIN" --version) at $(command -v "$PYTHON_BIN")"
echo

echo "== [2/7] Creating virtual environment (.venv) =="
if [ ! -d .venv ]; then
  "$PYTHON_BIN" -m venv .venv
fi
source .venv/bin/activate
python -m ensurepip --upgrade >/dev/null 2>&1 || true
echo "venv ready: $(python --version)"
# gui/*.command runs gui/launcher.py, a Tk window, with this venv's Python. Homebrew's Python
# ships without Tk: it comes as python-tk@<version>.
if ! python -c "import tkinter" >/dev/null 2>&1; then
  PY_VER="$(python -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")')"
  if [ "$OS_NAME" = "Darwin" ] && command -v brew >/dev/null 2>&1; then
    echo "Installing Tk for Python $PY_VER (the launcher's window) with Homebrew..."
    brew install "python-tk@$PY_VER" || true
  fi
  if ! python -c "import tkinter" >/dev/null 2>&1; then
    if [ "$OS_NAME" = "Darwin" ]; then
      SKIPPED+=("Tk for the launcher (gui/*.command): brew install python-tk@$PY_VER")
    else
      SKIPPED+=("Tk for the launcher (gui/launcher.py): e.g. sudo apt-get install python3-tk")
    fi
  fi
fi
echo

echo "== [3/7] Installing Python dependencies =="
echo "-- core + lang + dev extras --"
pip install -e ".[lang,dev]" || { echo "[fatal] core dependency install failed"; exit 1; }
if [ "${SKIP_HEAVY_OCR:-0}" != "1" ]; then
  echo "-- ocr extra (PaddleOCR, Surya, Tesseract bindings) --"
  pip install -e ".[ocr]" || SKIPPED+=("ocr extra: pip install -e .[ocr]")
else
  echo "-- skipping PaddleOCR/Surya (SKIP_HEAVY_OCR=1): Tesseract bindings only --"
  pip install "pytesseract>=0.3.10" || SKIPPED+=("pytesseract")
  SKIPPED+=("paddleocr/surya [skipped by request]")
fi
pip install -U "huggingface_hub[cli]" -q || true
echo "-- legal extras (Legal tab: chromadb, sentence-transformers, reranker; bulk corpus tools) --"
pip install -e ".[legal,legal-data]" || SKIPPED+=("legal extras: pip install -e .[legal,legal-data]")

if [ "${SKIP_MINERU:-0}" != "1" ]; then
  echo "-- ingestion-mineru extra (magic-pdf) --"
  echo "NOTE: magic-pdf's own deps pin huggingface-hub<1.0, which conflicts with"
  echo "      gradio's huggingface-hub>=1.16 requirement. pip will install both"
  echo "      packages but print a dependency-conflict warning -- this is"
  echo "      expected (see src/docslides/ingestion/parser.py adapter notes)."
  echo "      Set SKIP_MINERU=1 to skip this extra entirely (PDF still works"
  echo "      via the PyMuPDF fallback; DOCX/PPTX/XLSX/image ingestion needs it)."
  pip install -e ".[ingestion-mineru]" || SKIPPED+=("magic-pdf (MinerU) package")
  # Conflicts pip's resolver left behind across the separate installs above (see the version caps
  # in pyproject.toml). huggingface-hub (magic-pdf vs gradio) and PyYAML (paddlex's exact pin)
  # are known and harmless.
  UNEXPECTED="$(pip check 2>&1 | grep -v -e huggingface-hub -e PyYAML -e '^No broken requirements' || true)"
  if [ -n "$UNEXPECTED" ]; then
    echo "-- pip check found dependency conflicts --"
    echo "$UNEXPECTED" | sed 's/^/   /'
    SKIPPED+=("pip check found conflicts -- see above")
  fi
else
  echo "-- skipping ingestion-mineru extra (SKIP_MINERU=1) --"
  SKIPPED+=("magic-pdf (MinerU) package [skipped by request]")
fi
echo

echo "== [4/7] Detecting LLM backend for this machine =="
BACKEND="${FORCE_BACKEND:-}"
if [ -z "$BACKEND" ]; then
  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
    BACKEND="vllm"
  else
    BACKEND="ollama"
  fi
fi
echo "selected backend: $BACKEND"
if [ "$BACKEND" = "ollama" ] && [ "$OS_NAME" = "Darwin" ]; then
  echo "[note] Apple Silicon/Intel Macs have no NVIDIA GPU -- using Ollama, which"
  echo "       runs natively on the host and uses Metal acceleration automatically"
  echo "       (Docker on macOS cannot pass Metal through to a container)."
fi
echo

if [ "$BACKEND" = "vllm" ]; then
  echo "== [5/7] vLLM path: pulling serving image + downloading the model =="
  if command -v docker >/dev/null 2>&1; then
    docker pull vllm/vllm-openai:latest || SKIPPED+=("docker pull vllm/vllm-openai:latest")
  else
    echo "[skip] docker not found on PATH -- install Docker Desktop, then run:"
    echo "       docker pull vllm/vllm-openai:latest"
    SKIPPED+=("docker pull vllm/vllm-openai:latest")
  fi
  python scripts/verify_vllm_launch.py || true
  # config/config.yaml already defaults to backend: vllm -- no override file needed.
  rm -f .env.local
else
  echo "== [5/7] Ollama path: installing Ollama + pulling the model =="
  LEGAL_CONTEXT_LENGTH="${LEGAL_CONTEXT_LENGTH:-16384}"
  # Linux without an NVIDIA or AMD (ROCm, /dev/kfd) GPU runs the model on the CPU, where
  # gemma4:31b writes ~1 token/s and a Legal answer's longer calls outrun any sensible
  # timeout: default to gemma4:12b there. Macs use Metal and keep the 31B.
  CPU_ONLY=false
  if [ "$OS_NAME" != "Darwin" ] && [ ! -e /dev/kfd ]; then
    CPU_ONLY=true
  fi
  REQUEST_TIMEOUT_S=900
  [ "$CPU_ONLY" = true ] && REQUEST_TIMEOUT_S=3600
  TOTAL_RAM_GB=0
  if [ "$OS_NAME" = "Darwin" ]; then
    TOTAL_RAM_GB=$(( $(sysctl -n hw.memsize 2>/dev/null || echo 0) / 1073741824 ))
  elif command -v free >/dev/null 2>&1; then
    TOTAL_RAM_GB=$(( $(free -b | awk '/^Mem:/{print $2}') / 1073741824 ))
  fi
  if [ -z "${OLLAMA_MODEL:-}" ]; then
    OLLAMA_MODEL="gemma4:31b"
    if [ "$TOTAL_RAM_GB" -gt 0 ] && [ "$TOTAL_RAM_GB" -lt 12 ]; then
      OLLAMA_MODEL="gemma3:4b-it-qat"
    elif { [ "$TOTAL_RAM_GB" -gt 0 ] && [ "$TOTAL_RAM_GB" -lt 32 ]; } || [ "$CPU_ONLY" = true ]; then
      OLLAMA_MODEL="gemma4:12b"
    fi
    if [ "$OLLAMA_MODEL" != "gemma4:31b" ]; then
      if [ "$CPU_ONLY" = true ]; then WHY="no NVIDIA/AMD GPU detected (CPU only)"; else WHY="${TOTAL_RAM_GB}GB RAM detected"; fi
      echo "[note] $WHY -- gemma4:31b is too slow or too large here,"
      echo "       so the Ollama model defaults to $OLLAMA_MODEL. Set OLLAMA_MODEL=gemma4:31b to override."
    fi
  fi
  # Gemma runs with thinking off (Gemma 3 has no thinking mode; Gemma 4 matches it).
  SUPPORTS_THINKING=false
  # General chat: the same Gemma as the Legal tab, with the same context window.
  CHAT_CONTEXT_LENGTH=16384
  # Translation: TranslateGemma, sized to match that Gemma (Gemma 4 builds the glossary around it).
  if [ -z "${OLLAMA_TRANSLATE_MODEL:-}" ]; then
    case "$OLLAMA_MODEL" in
      gemma4:31b*) OLLAMA_TRANSLATE_MODEL="translategemma:27b" ;;
      gemma4:12b*) OLLAMA_TRANSLATE_MODEL="translategemma:12b" ;;
      *4b*) OLLAMA_TRANSLATE_MODEL="translategemma:4b" ;;
      *) OLLAMA_TRANSLATE_MODEL="translategemma:12b" ;;
    esac
  fi
  # The Ollama app (downloaded from ollama.com) keeps its command inside the bundle until it is
  # opened once and links it: use that one rather than installing a second Ollama.
  for app_cli in /Applications/Ollama.app/Contents/Resources/ollama "$HOME/Applications/Ollama.app/Contents/Resources/ollama"; do
    if ! command -v ollama >/dev/null 2>&1 && [ -x "$app_cli" ]; then
      app_dir="$(dirname "$app_cli")"
      export PATH="$app_dir:$PATH"
    fi
  done
  if ! command -v ollama >/dev/null 2>&1; then
    if [ "$OS_NAME" = "Darwin" ] && command -v brew >/dev/null 2>&1; then
      brew install ollama || SKIPPED+=("ollama (brew)")
    elif [ "$OS_NAME" = "Linux" ]; then
      echo "Installing Ollama via its official install script..."
      curl -fsSL https://ollama.com/install.sh | sh || SKIPPED+=("ollama (install.sh)")
    elif [ "$OS_NAME" = "Darwin" ]; then
      echo "[skip] Ollama needs Homebrew here (see step 0), or the app from https://ollama.com/download"
      SKIPPED+=("ollama: brew install ollama, or the app from https://ollama.com/download")
    else
      echo "[skip] Could not auto-install Ollama. Get it from https://ollama.com/download"
      SKIPPED+=("ollama (manual install)")
    fi
  else
    echo "ollama already installed: $(ollama --version 2>&1 | head -1)"
  fi

  if command -v ollama >/dev/null 2>&1; then
    # The app can call more than one Ollama model back to back (the general
    # model, the Legal orchestrator if it's set to a different tag, and the
    # judge model in evaluations). Left at Ollama's default of "as many as
    # fit", two can end up loaded at once and the second load fails with the
    # same allocation error as an oversized single model on a modest host.
    # Pin it to one resident model at a time so the second call evicts the
    # first instead of fighting it for RAM.
    #
    # Flash attention + an 8-bit KV cache halve the context's memory, so the
    # Legal tab's 16k window costs a 12B model ~1.3GB instead of ~2.6GB.
    export OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0
    # zsh is macOS's shell, and a new Mac has no ~/.zshrc: create it so the settings land somewhere.
    [ "$OS_NAME" = "Darwin" ] && touch "$HOME/.zshrc"
    for setting in OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0; do
      for rc in "$HOME/.bashrc" "$HOME/.zshrc"; do
        if [ -f "$rc" ] && ! grep -q "^export ${setting%%=*}=" "$rc" 2>/dev/null; then
          echo "export $setting" >> "$rc"
        fi
      done
    done
    if [ "$OS_NAME" = "Darwin" ]; then
      # The Ollama menu-bar app doesn't read shell rc files; launchctl makes
      # the settings visible to it until the next reboot, and this LaunchAgent
      # sets them again at every login.
      mkdir -p "$HOME/Library/LaunchAgents"
      cat > "$HOME/Library/LaunchAgents/local.ollama-env.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>local.ollama-env</string>
  <key>ProgramArguments</key>
  <array>
    <string>/bin/sh</string><string>-c</string>
    <string>launchctl setenv OLLAMA_MAX_LOADED_MODELS 1; launchctl setenv OLLAMA_FLASH_ATTENTION 1; launchctl setenv OLLAMA_KV_CACHE_TYPE q8_0</string>
  </array>
  <key>RunAtLoad</key><true/>
</dict>
</plist>
PLIST
      launchctl setenv OLLAMA_MAX_LOADED_MODELS 1 2>/dev/null || true
      launchctl setenv OLLAMA_FLASH_ATTENTION 1 2>/dev/null || true
      launchctl setenv OLLAMA_KV_CACHE_TYPE q8_0 2>/dev/null || true
    fi
    if ! curl -sf http://localhost:11434/api/tags >/dev/null 2>&1; then
      echo "Starting 'ollama serve' in the background..."
      nohup ollama serve >/tmp/ollama-serve.log 2>&1 &
      for _ in $(seq 1 15); do
        curl -sf http://localhost:11434/api/tags >/dev/null 2>&1 && break
        sleep 1
      done
    else
      echo "[note] ollama is already running -- if it wasn't just started by this"
      echo "       script, restart it (e.g. 'brew services restart ollama', or quit"
      echo "       and reopen the app) so OLLAMA_MAX_LOADED_MODELS=1, OLLAMA_FLASH_ATTENTION=1"
      echo "       and OLLAMA_KV_CACHE_TYPE=q8_0 take effect."
    fi
    # The model-size selector above the tabs (config.yaml model_sizes): the 12B tags wherever they
    # fit, the 31B ones with 32GB+ of RAM (both when the RAM couldn't be read).
    SIZE_TAGS=()
    if [ "$TOTAL_RAM_GB" -eq 0 ] || [ "$TOTAL_RAM_GB" -ge 12 ]; then SIZE_TAGS+=("gemma4:12b" "translategemma:12b"); fi
    if [ "$TOTAL_RAM_GB" -eq 0 ] || [ "$TOTAL_RAM_GB" -ge 32 ]; then SIZE_TAGS+=("gemma4:31b" "translategemma:27b"); fi
    # The eval judge (config.yaml legal.judge_model, gpt-oss:20b, ~13GB): only the eval scripts
    # use it, but the status page lists it. SKIP_EVAL_JUDGE=1 skips it.
    if [ "${SKIP_EVAL_JUDGE:-0}" != "1" ] && { [ "$TOTAL_RAM_GB" -eq 0 ] || [ "$TOTAL_RAM_GB" -ge 16 ]; }; then
      JUDGE_TAG="${DOCSLIDES_LEGAL_JUDGE_MODEL:-$(python -c "from docslides.config import get_config; print(get_config().legal.judge_model or '')" 2>/dev/null | tail -1)}"
      [ -n "$JUDGE_TAG" ] && SIZE_TAGS+=("$JUDGE_TAG")
    fi
    for tag in $(printf '%s\n' "$OLLAMA_MODEL" "$OLLAMA_TRANSLATE_MODEL" ${SIZE_TAGS[@]+"${SIZE_TAGS[@]}"} | awk '!seen[$0]++'); do
      echo "Pulling $tag (this is a large download, comparable to the vLLM weights)..."
      ollama pull "$tag" || {
        echo "[warn] 'ollama pull $tag' failed. Check the exact tag at"
        echo "       https://ollama.com/library/${tag%%:*} and retry: ollama pull <tag>"
        SKIPPED+=("ollama pull $tag")
      }
    done
  fi

  # Read by the GUI launcher / any local (non-Docker) run of the app so
  # config/config.yaml's vLLM defaults (general llm: + Legal orchestrator)
  # are overridden without editing it. docker-compose.
  # portable.yml sets the same vars itself, so it does not read this file.
  # Paths an earlier run or the user put in .env.local (a pipeline or case-law index kept outside
  # this repo): the file is rewritten below, so carry them over.
  KEEP_ENV="$(grep -E '^(LPJ_RAG_DIR|DOCSLIDES_LEGAL_CASELAW_DIR)=' .env.local 2>/dev/null || true)"
  cat > .env.local <<EOF
DOCSLIDES_LLM_BACKEND=ollama
DOCSLIDES_LLM_BASE_URL=http://localhost:11434
DOCSLIDES_LLM_MODEL=$OLLAMA_MODEL
DOCSLIDES_LLM_SUPPORTS_THINKING=$SUPPORTS_THINKING
DOCSLIDES_LLM_MAX_MODEL_LEN=$CHAT_CONTEXT_LENGTH
DOCSLIDES_LLM_REQUEST_TIMEOUT_S=$REQUEST_TIMEOUT_S
DOCSLIDES_LEGAL_ORCHESTRATOR_BACKEND=ollama
DOCSLIDES_LEGAL_ORCHESTRATOR_BASE_URL=http://localhost:11434
DOCSLIDES_LEGAL_ORCHESTRATOR_MODEL=$OLLAMA_MODEL
DOCSLIDES_LEGAL_ORCHESTRATOR_SUPPORTS_THINKING=$SUPPORTS_THINKING
DOCSLIDES_LEGAL_ORCHESTRATOR_MAX_MODEL_LEN=$LEGAL_CONTEXT_LENGTH
DOCSLIDES_LEGAL_ORCHESTRATOR_REQUEST_TIMEOUT_S=$REQUEST_TIMEOUT_S
DOCSLIDES_TRANSLATOR_BACKEND=ollama
DOCSLIDES_TRANSLATOR_BASE_URL=http://localhost:11434
DOCSLIDES_TRANSLATOR_MODEL=$OLLAMA_TRANSLATE_MODEL
DOCSLIDES_TRANSLATOR_MAX_MODEL_LEN=8192
DOCSLIDES_TRANSLATOR_REQUEST_TIMEOUT_S=$REQUEST_TIMEOUT_S
EOF
  [ -n "$KEEP_ENV" ] && printf '%s\n' "$KEEP_ENV" >> .env.local
  echo "wrote $REPO_ROOT/.env.local (backend=ollama, chat + legal model=$OLLAMA_MODEL, translation model=$OLLAMA_TRANSLATE_MODEL, chat context=$CHAT_CONTEXT_LENGTH, legal context=$LEGAL_CONTEXT_LENGTH)"
fi
echo

echo "== [6/7] Downloading language/OCR model weights =="
if [ "$BACKEND" = "ollama" ]; then
  SKIP_VLLM_WEIGHTS=1 bash scripts/download_models.sh "$MODELS_DIR"
else
  bash scripts/download_models.sh "$MODELS_DIR"
fi
echo

echo "== [7/7] Tesseract OCR language packs (OS-level, not pip) =="
# The languages config.yaml's ocr.tesseract.lang_codes OCRs with, plus English.
TESS_LANGS="$(python -c "from docslides.config import get_config; print(' '.join(sorted(set(get_config().ocr.tesseract.lang_codes.values()) | {'eng'})))" 2>/dev/null | tail -1)"
[ -n "$TESS_LANGS" ] || TESS_LANGS="eng fra spa ita deu ara heb"
missing_tess_langs() {
  local have lang
  have="$(tesseract --list-langs 2>/dev/null | tail -n +2)"
  for lang in $TESS_LANGS; do
    printf '%s\n' "$have" | grep -qx "$lang" || printf '%s ' "$lang"
  done
}
if command -v tesseract >/dev/null 2>&1; then
  echo "tesseract already installed: $(tesseract --version 2>&1 | head -1)"
  MISSING_LANGS="$(missing_tess_langs)"
  if [ -n "$MISSING_LANGS" ] && [ "$OS_NAME" = "Darwin" ] && command -v brew >/dev/null 2>&1; then
    echo "Tesseract has no data for: $MISSING_LANGS-- installing tesseract-lang..."
    brew install tesseract-lang || true
    MISSING_LANGS="$(missing_tess_langs)"
  fi
  if [ -n "$MISSING_LANGS" ]; then
    echo "[warn] Tesseract language data missing: $MISSING_LANGS"
    if [ "$OS_NAME" = "Darwin" ]; then
      SKIPPED+=("Tesseract language data missing: $MISSING_LANGS(brew install tesseract-lang)")
    else
      SKIPPED+=("Tesseract language data missing: $MISSING_LANGS(e.g. sudo apt-get install tesseract-ocr-<lang>)")
    fi
  else
    echo "languages: $TESS_LANGS"
  fi
else
  if [ "$OS_NAME" = "Darwin" ]; then
    if command -v brew >/dev/null 2>&1; then
      brew install tesseract tesseract-lang || SKIPPED+=("tesseract (brew)")
    else
      echo "[skip] Homebrew not found. Install from https://brew.sh, then:"
      echo "       brew install tesseract tesseract-lang"
      SKIPPED+=("tesseract (brew)")
    fi
  else
    echo "[skip] Install via your distro's package manager, e.g.:"
    echo "       sudo apt-get install tesseract-ocr tesseract-ocr-{eng,fra,spa,ita,deu,ara,heb}"
    SKIPPED+=("tesseract (apt)")
  fi
fi
echo

echo "== LibreOffice (needed by MinerU for DOCX/PPTX/XLSX -> PDF conversion) =="
SOFFICE="$(command -v soffice 2>/dev/null)"
[ -z "$SOFFICE" ] && [ -x /Applications/LibreOffice.app/Contents/MacOS/soffice ] && SOFFICE=/Applications/LibreOffice.app/Contents/MacOS/soffice
if [ -n "$SOFFICE" ]; then
  echo "soffice already installed: $SOFFICE"
elif [ "${SKIP_MINERU:-0}" = "1" ]; then
  echo "[skip] MinerU extra was skipped (SKIP_MINERU=1) -- not needed."
else
  if [ "$OS_NAME" = "Darwin" ]; then
    if command -v brew >/dev/null 2>&1; then
      brew install --cask libreoffice || SKIPPED+=("libreoffice (brew)")
    else
      echo "[skip] Homebrew not found. Install from https://brew.sh, then:"
      echo "       brew install --cask libreoffice"
      SKIPPED+=("libreoffice (brew)")
    fi
  else
    echo "[skip] Install via your distro's package manager, e.g.:"
    echo "       sudo apt-get install libreoffice"
    SKIPPED+=("libreoffice (apt)")
  fi
fi
echo

# ---------------------------------------------------------------------------
# Agentic RAG tab: the LPJ pipeline (package lpj_rag) is a separate project with its own venv,
# served by `python -m lpj_rag serve` (gui/launcher.py starts it). Its frameworks come from
# requirements-agentic-rag.txt; its models must already be in the Hugging Face cache because
# lpj_rag runs with HF_HUB_OFFLINE=1. Vector store: LanceDB, under RAG_LPJ/work.
echo "== [extra] Agentic RAG (LPJ pipeline: venv, frameworks, models) =="
LPJ_DIR="${LPJ_RAG_DIR:-$REPO_ROOT/RAG_LPJ/pipeline}"
if [ "${SKIP_AGENTIC_RAG:-0}" = "1" ]; then
  echo "[skip] SKIP_AGENTIC_RAG=1"
  SKIPPED+=("Agentic RAG pipeline [skipped by request]")
elif [ ! -d "$LPJ_DIR/lpj_rag" ]; then
  echo "[skip] No LPJ pipeline at $LPJ_DIR (set LPJ_RAG_DIR)."
  SKIPPED+=("Agentic RAG pipeline (not found at $LPJ_DIR)")
else
  echo "pipeline: $LPJ_DIR"
  # The launcher finds a pipeline kept outside this repo through LPJ_RAG_DIR in .env.local.
  if [ -n "${LPJ_RAG_DIR:-}" ] && [ -f .env.local ] && ! grep -q '^LPJ_RAG_DIR=' .env.local; then
    echo "LPJ_RAG_DIR=$LPJ_DIR" >> .env.local
    echo "wrote LPJ_RAG_DIR=$LPJ_DIR to .env.local"
  fi
  LPJ_PY="$LPJ_DIR/.venv/bin/python"
  # A venv copied from another machine still has bin/python, pointing at a base interpreter
  # that isn't here: rebuild it.
  if [ -x "$LPJ_PY" ] && ! "$LPJ_PY" -c "import sys" >/dev/null 2>&1; then
    echo "[fix] $LPJ_DIR/.venv doesn't run on this machine -- recreating it."
    rm -rf "$LPJ_DIR/.venv"
  fi
  [ -x "$LPJ_PY" ] || "$PYTHON_BIN" -m venv "$LPJ_DIR/.venv"
  "$LPJ_PY" -m ensurepip --upgrade >/dev/null 2>&1
  LPJ_OK=1
  # Linux without an NVIDIA GPU: the CPU torch wheel instead of the CUDA build (macOS wheels are CPU/MPS already).
  if ! "$LPJ_PY" -c "import torch" 2>/dev/null && [ "$OS_NAME" = "Linux" ] && ! command -v nvidia-smi >/dev/null 2>&1; then
    "$LPJ_PY" -m pip install torch --index-url https://download.pytorch.org/whl/cpu || LPJ_OK=0
  fi
  "$LPJ_PY" -m pip install -r "$REPO_ROOT/requirements-agentic-rag.txt" || LPJ_OK=0
  if [ "$LPJ_OK" != "1" ]; then
    SKIPPED+=("Agentic RAG frameworks: $LPJ_PY -m pip install -r requirements-agentic-rag.txt")
  else
    echo "-- Agentic RAG models (Hugging Face cache): bge-m3, bge-reranker-v2-m3 --"
    if LPJ_LLM="$("$LPJ_PY" - "$LPJ_DIR" <<'EOF'
import os, sys
os.environ.pop("HF_HUB_OFFLINE", None)
import yaml
from huggingface_hub import list_repo_files, snapshot_download
cfg = yaml.safe_load(open(os.path.join(sys.argv[1], "config.yaml"), encoding="utf-8"))
repos = {cfg["embed"]["model"], cfg["search"]["reranker"], cfg["chunk"]["tokenizer"]} - {"regex"}
for repo in sorted(repos):
    print("downloading", repo, file=sys.stderr, flush=True)
    # bge-m3 ships only pytorch_model.bin, the reranker only model.safetensors: take the .bin when a
    # repo has no safetensors, or the embedder has no weights once lpj_rag runs offline.
    weights = "*.safetensors" if any(f.endswith(".safetensors") for f in list_repo_files(repo)) else "*.bin"
    snapshot_download(repo, allow_patterns=["*.json", weights, "*.model", "*.txt", "sentencepiece*", "1_Pooling/*"])
print(cfg["llm"]["model"])
EOF
)"; then
      if command -v ollama >/dev/null 2>&1; then
        echo "-- Agentic RAG answer model (Ollama): $LPJ_LLM --"
        ollama pull "$LPJ_LLM" || SKIPPED+=("ollama pull $LPJ_LLM (Agentic RAG)")
      else
        echo "[skip] ollama not on PATH -- the Agentic RAG tab needs it (https://ollama.com, then: ollama pull $LPJ_LLM)"
        SKIPPED+=("ollama + $LPJ_LLM (Agentic RAG)")
      fi
    else
      SKIPPED+=("Agentic RAG models (bge-m3 / bge-reranker-v2-m3)")
    fi
  fi
  # The index build OCRs with its own tessdata folder (config.yaml paths.tessdata, git-ignored):
  # fill it from the system's Tesseract data, else from github.com/tesseract-ocr/tessdata.
  LPJ_TESSDATA="$LPJ_DIR/tessdata"
  mkdir -p "$LPJ_TESSDATA"
  SYS_TESSDATA=""
  for d in "${TESSDATA_PREFIX:-}" "$(command -v brew >/dev/null 2>&1 && brew --prefix)/share/tessdata" \
           /usr/share/tesseract-ocr/*/tessdata /usr/share/tessdata /usr/local/share/tessdata; do
    if [ -n "$d" ] && [ -f "$d/eng.traineddata" ]; then SYS_TESSDATA="$d"; break; fi
  done
  for lang in eng ara heb osd; do
    [ -s "$LPJ_TESSDATA/$lang.traineddata" ] && continue
    if [ -n "$SYS_TESSDATA" ] && [ -f "$SYS_TESSDATA/$lang.traineddata" ]; then
      cp "$SYS_TESSDATA/$lang.traineddata" "$LPJ_TESSDATA/"
    elif ! curl -fsSL -o "$LPJ_TESSDATA/$lang.traineddata" \
        "https://github.com/tesseract-ocr/tessdata/raw/main/$lang.traineddata"; then
      rm -f "$LPJ_TESSDATA/$lang.traineddata"
      SKIPPED+=("Agentic RAG tessdata: $lang.traineddata into $LPJ_TESSDATA")
    fi
  done
  echo "tessdata: $LPJ_TESSDATA ($(ls "$LPJ_TESSDATA" | tr '\n' ' '))"
  if [ ! -d "$(dirname "$LPJ_DIR")/work/lancedb" ]; then
    echo "[note] No index yet -- build it once: cd $LPJ_DIR && .venv/bin/python -m lpj_rag all"
  fi
fi
echo

if [ "${#SKIPPED[@]}" -eq 0 ]; then
  echo "Done. Everything installed and downloaded successfully."
else
  echo "Finished with ${#SKIPPED[@]} step(s) skipped/failed:"
  for item in "${SKIPPED[@]}"; do
    echo "  - $item"
  done
  echo "Re-run this script after addressing them -- it's safe to re-run."
fi
echo
echo "Next steps ($BACKEND backend selected):"
if [ "$BACKEND" = "vllm" ]; then
  echo "  1. GPU host: docker compose up -d          # starts vllm + app"
  echo "  2. Or dev-run the app only:  uvicorn docslides.api.main:run --factory"
else
  echo "  1. Docker:      docker compose -f docker-compose.portable.yml up -d"
  echo "  2. Or locally:  set -a; source .env.local; set +a; .venv/bin/python -m uvicorn docslides.api.main:app --host 0.0.0.0 --port 8456"
  echo "  3. Or just use gui/DocSlides.command -- it reads .env.local automatically."
fi
