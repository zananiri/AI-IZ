#!/usr/bin/env bash
# Double-click entry point for the docslides launcher GUI on macOS.
# Prefers the project venv's python; falls back to python3 on PATH.
#
# First run: macOS may refuse to execute this until you right-click it and
# choose "Open" once (Gatekeeper).

set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
# What scripts/setup.sh installed with Homebrew (Ollama, Tesseract, LibreOffice...) and the Ollama
# app's own command, on PATH even when this window's shell didn't load them.
for brew in /opt/homebrew/bin/brew /usr/local/bin/brew; do
  if [ -x "$brew" ]; then eval "$("$brew" shellenv)"; break; fi
done
if ! command -v ollama >/dev/null 2>&1 && [ -x /Applications/Ollama.app/Contents/Resources/ollama ]; then
  export PATH="/Applications/Ollama.app/Contents/Resources:$PATH"
fi
REPO_ROOT="$(cd .. && pwd)"
VENV_PY="$REPO_ROOT/.venv/bin/python"

if [ -x "$VENV_PY" ]; then
  "$VENV_PY" launcher.py
else
  python3 launcher.py
fi
status=$?

if [ $status -ne 0 ]; then
  echo
  echo "Launcher exited with an error (code $status). If this is the first run, try:"
  echo "  ./scripts/setup.sh"
  echo "to create the virtual environment first."
  read -n 1 -s -r -p "Press any key to close..."
fi
