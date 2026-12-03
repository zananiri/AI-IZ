<#
.SYNOPSIS
    One-shot setup for Windows: creates the venv, installs every Python
    dependency (core + OCR + language + MinerU ingestion extras), sets up the
    LLM backend appropriate for THIS machine's hardware (vLLM on an NVIDIA
    GPU, Ollama everywhere else -- CPU or AMD), and downloads every model
    weight the app needs (the chat model, fastText, spaCy, Stanza, PaddleOCR,
    Surya, MinerU).

    This is the ONLY online step. Nothing under src/docslides/** calls out to
    the internet at request time -- see README.md.

.PARAMETER ModelsDir
    Where to put non-Hugging-Face model files (fastText, MinerU). Default: ./models

.PARAMETER SkipMineru
    Skip the ingestion-mineru extra (magic-pdf). It has a known dependency
    conflict with gradio's huggingface-hub pin (see the warning this script
    prints). PDF ingestion still works without it via the PyMuPDF fallback;
    DOCX/PPTX/XLSX/image ingestion will not.

.PARAMETER SkipHeavyOcr
    Skip paddleocr/paddlepaddle/surya-ocr (large, slow to build).

.PARAMETER ForceBackend
    "vllm" or "ollama" -- skip NVIDIA GPU auto-detection and use this backend.

.PARAMETER VllmModelRepo
    Hugging Face repo vLLM serves (general chat + Legal tab) on the vLLM path.
    Default: google/gemma-4-31B-it (a gated repo: accept its license on
    huggingface.co and run `hf auth login` first).

.PARAMETER OllamaModel
    Gemma tag for both the Legal tab and the general chat (chat, rewrite,
    slides, the glossary work around translation) when the Ollama backend is
    selected. Default: gemma4:31b (Gemma 4 31B dense, 4-bit, ~20GB; ~25GB
    resident with the 16k context). Under 32GB of RAM, or without an
    NVIDIA/AMD GPU, it falls back to gemma4:12b (Gemma 4 12B), under 12GB to
    gemma3:4b-it-qat. Gemma runs with thinking off (Gemma 3 has no thinking
    mode; Gemma 4's stays off): *_SUPPORTS_THINKING=false.

.PARAMETER OllamaTranslateModel
    TranslateGemma tag that translates documents, next to the Gemma above.
    Default: the size matching -OllamaModel -- translategemma:27b with
    gemma4:31b, translategemma:12b with gemma4:12b, translategemma:4b with
    gemma3:4b-it-qat.

.PARAMETER LegalContextLength
    Legal tab context window (Ollama num_ctx), written to .env.local.
    Default: 16384 -- the evidence budget plus the thinking pass
    (config/config.yaml legal.orchestrator.max_model_len).

.EXAMPLE
    .\scripts\setup.ps1
.PARAMETER LpjPipelineDir
    The Agentic RAG tab's LPJ pipeline (package lpj_rag). Default: $env:LPJ_RAG_DIR, else
    RAG_LPJ\pipeline inside this repo. Setup creates its .venv, installs
    requirements-agentic-rag.txt into it and downloads its models; skipped if the folder is missing.
.PARAMETER SkipAgenticRag
    Skip the Agentic RAG pipeline step.
.PARAMETER CaseLawDir
    A built Israeli case-law index (the folder holding lancedb/ and state/, from
    caselaw/ -- see caselaw/README.md). Default: ./data/israeli_caselaw if built, else the first
    israeli_caselaw folder found in the usual places (sibling CaseDatabase folders, other drives).
    Written to .env.local as DOCSLIDES_LEGAL_CASELAW_DIR.
.PARAMETER SkipEvalJudge
    Don't pull the evaluation judge model (config.yaml legal.judge_model, gpt-oss:20b, ~13GB).
    It is only used by the eval scripts, never by the tabs.
.PARAMETER SkipSystemTools
    Don't install LibreOffice / Tesseract (they need administrator rights; see
    scripts/install_system_tools.ps1).
.EXAMPLE
    .\scripts\setup.ps1 -ModelsDir D:\models -SkipMineru
.EXAMPLE
    .\scripts\setup.ps1 -ForceBackend ollama -OllamaModel gemma4:12b
#>
param(
    [string]$ModelsDir = "./models",
    [switch]$SkipMineru,
    [switch]$SkipHeavyOcr,
    [string]$VllmModelRepo = "google/gemma-4-31B-it",
    [ValidateSet("", "vllm", "ollama")]
    [string]$ForceBackend = "",
    [string]$OllamaModel = "gemma4:31b",
    [string]$OllamaTranslateModel = "",
    [int]$LegalContextLength = 16384,
    [string]$LpjPipelineDir = "",
    [switch]$SkipAgenticRag,
    [string]$CaseLawDir = "",
    [switch]$SkipEvalJudge,
    [switch]$SkipSystemTools
)

$ErrorActionPreference = "Continue"
Set-Location (Join-Path $PSScriptRoot "..")
$RepoRoot = Get-Location
$Skipped = New-Object System.Collections.Generic.List[string]
$Notes = New-Object System.Collections.Generic.List[string]

# Paths an earlier run (or the user) put in .env.local: step 5 rewrites the file, so keep them.
$PrevEnvLocal = @{}
if (Test-Path ".env.local") {
    foreach ($line in [System.IO.File]::ReadAllLines((Join-Path $RepoRoot ".env.local"))) {
        if ($line -match '^\s*([^#=][^=]*)=(.*)$') { $PrevEnvLocal[$Matches[1].Trim().TrimStart([char]0xFEFF)] = $Matches[2].Trim() }
    }
}
# Extra .env.local keys (paths found on this machine), written after step 5 for either backend.
$ExtraEnv = [ordered]@{}

# Folders a project checkout may live in on this machine: next to this repo, ~/Projects, and
# <drive>:\Users\*\Projects / <drive>:\Projects on every fixed drive (a copy brought from another PC).
function Get-ProjectRoots {
    $roots = @((Split-Path $RepoRoot -Parent), (Join-Path $HOME "Projects"))
    foreach ($drive in (Get-PSDrive -PSProvider FileSystem -ErrorAction SilentlyContinue | Where-Object { $_.Root -match '^[A-Z]:\\$' })) {
        $roots += Join-Path $drive.Root "Projects"
        $roots += @(Get-ChildItem (Join-Path $drive.Root "Users") -Directory -ErrorAction SilentlyContinue |
            ForEach-Object { Join-Path $_.FullName "Projects" })
    }
    $roots | Where-Object { Test-Path $_ } | Select-Object -Unique
}

New-Item -ItemType Directory -Force -Path $ModelsDir | Out-Null

# ---------------------------------------------------------------------------
Write-Host "== [1/7] Locating Python (3.10-3.12) ==" -ForegroundColor Cyan
$PythonExe = $null    # executable (name on PATH or full path)
$PythonArgs = @()     # leading args, e.g. "-3.11" for the py launcher
# PATH first, then the standard python.org install folders: an install made
# without "Add to PATH" (or a terminal opened before installing) has no
# python/py on PATH, only the Microsoft Store stub.
$candidates = [System.Collections.Generic.List[object[]]]::new()
foreach ($v in @("3.11", "3.10", "3.12")) { $candidates.Add(@("py", "-$v")) }
$candidates.Add(@("python")); $candidates.Add(@("python3"))
$installRoots = @("$env:LOCALAPPDATA\Programs\Python", "$env:ProgramFiles", "${env:ProgramFiles(x86)}", "C:\")
foreach ($v in @("311", "310", "312")) {
    foreach ($root in $installRoots) {
        if ($root) { $candidates.Add(@((Join-Path $root "Python$v\python.exe"))) }
    }
}
$launcher = "$env:LOCALAPPDATA\Programs\Python\Launcher\py.exe"
foreach ($v in @("3.11", "3.10", "3.12")) { $candidates.Add(@($launcher, "-$v")) }
foreach ($cand in $candidates) {
    $exe = $cand[0]
    $exeArgs = @($cand | Select-Object -Skip 1)
    if (-not (Get-Command $exe -ErrorAction SilentlyContinue)) { continue }
    try {
        $ver = & $exe @exeArgs -c "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}')" 2>$null
        if ($ver -in @("3.10", "3.11", "3.12")) {
            $PythonExe = $exe
            $PythonArgs = $exeArgs
            break
        }
    } catch {}
}
if (-not $PythonExe) {
    Write-Host "[fatal] No Python 3.10-3.12 found. Install from https://python.org and re-run." -ForegroundColor Red
    exit 1
}
Write-Host "using $PythonExe $($PythonArgs -join ' ')"
Write-Host ""

# ---------------------------------------------------------------------------
Write-Host "== [2/7] Creating virtual environment (.venv) ==" -ForegroundColor Cyan
if (-not (Test-Path ".venv")) {
    & $PythonExe @PythonArgs -m venv .venv
}
$VenvPy = Join-Path $RepoRoot ".venv\Scripts\python.exe"
# Repair pip via ensurepip rather than "pip install --upgrade pip": upgrading
# pip in-place while pip.exe itself is running can hit a Windows file-lock
# (WinError 32) that corrupts the install. ensurepip is idempotent and safe.
& $VenvPy -m ensurepip --upgrade *>$null
Write-Host "venv ready: $(& $VenvPy --version)"
Write-Host ""

function Invoke-Pip {
    # Deliberately NOT an advanced function (no [Parameter()]/[CmdletBinding()]):
    # those make PowerShell bind common parameters like -ErrorAction/-ErrorVariable,
    # and pip's own "-e" (editable install) is then rejected as an ambiguous
    # abbreviation of those two -- silently no-op'ing this whole call instead of
    # raising. Using the plain $args automatic variable skips parameter binding
    # entirely, so "-e" reaches pip untouched.
    & $VenvPy -m pip @args
    return $LASTEXITCODE -eq 0
}

# ---------------------------------------------------------------------------
Write-Host "== [3/7] Installing Python dependencies ==" -ForegroundColor Cyan
Write-Host "-- core + dev extras --"
$extras = "dev"
if (-not $SkipHeavyOcr) { $extras = "ocr,lang,dev" } else { $extras = "lang,dev" }
if (-not (Invoke-Pip install -e ".[$extras]")) {
    Write-Host "[fatal] core dependency install failed" -ForegroundColor Red
    exit 1
}
Invoke-Pip install -U "huggingface_hub[cli]" -q | Out-Null
Write-Host "-- legal extras (Legal tab: chromadb, sentence-transformers, reranker; bulk corpus tools) --"
if (-not (Invoke-Pip install -e ".[legal,legal-data]")) {
    $Skipped.Add("legal extras: pip install -e .[legal,legal-data]")
}

if (-not $SkipMineru) {
    Write-Host "-- ingestion-mineru extra (magic-pdf) --"
    Write-Host "NOTE: magic-pdf's own deps pin huggingface-hub<1.0, which conflicts" -ForegroundColor Yellow
    Write-Host "      with gradio's huggingface-hub>=1.16 requirement. pip will" -ForegroundColor Yellow
    Write-Host "      install both packages but print a dependency-conflict" -ForegroundColor Yellow
    Write-Host "      warning -- this is expected (see" -ForegroundColor Yellow
    Write-Host "      src/docslides/ingestion/parser.py adapter notes). Pass" -ForegroundColor Yellow
    Write-Host "      -SkipMineru to skip it (PDF still works via the PyMuPDF" -ForegroundColor Yellow
    Write-Host "      fallback; DOCX/PPTX/XLSX/image ingestion needs it)." -ForegroundColor Yellow
    if (-not (Invoke-Pip install -e ".[ingestion-mineru]")) {
        $Skipped.Add("magic-pdf (MinerU) package")
    } else {
        # Clean up any stray *.dist-info left behind by a Windows file-lock
        # during the huggingface-hub downgrade pip just performed.
        Get-ChildItem ".venv\Lib\site-packages" -Filter "~*" -Directory -ErrorAction SilentlyContinue |
            Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
    }
} else {
    Write-Host "-- skipping ingestion-mineru extra (-SkipMineru) --"
    $Skipped.Add("magic-pdf (MinerU) package [skipped by request]")
}
Write-Host ""

# ---------------------------------------------------------------------------
# Surface any version conflict pip's resolver left behind. This is the class
# of bug that bit us once already: `pip install -e ".[legal]"` (README.md's
# Legal-tab step, run separately from this script) silently pulled in
# transformers 5.x for sentence-transformers, which broke magic-pdf's
# transformers<5.0 pin -- not an install-time error, just a quiet OCR/
# formula-recognition failure the next time MinerU ran. pyproject.toml now
# caps sentence-transformers/surya-ocr to stay out of transformers 5.x, but
# `pip check` here is the safety net for whatever the next such conflict is
# (a future extra, a future pip release picking differently, etc). The two
# conflicts below are already known and harmless, so they're filtered out
# instead of alarming on every run: huggingface-hub (magic-pdf wants <1.0,
# gradio wants >=1.16 -- both packages tolerate the mismatch in practice) and
# PyYAML (paddlex wants an exact patch version pip usually can't satisfy
# alongside everything else -- functionally identical patch releases).
if (-not $SkipMineru) {
    $PipCheck = & $VenvPy -m pip check 2>&1
    $Unexpected = $PipCheck | Where-Object {
        $_ -notmatch "huggingface-hub" -and $_ -notmatch "PyYAML"
    }
    if ($Unexpected) {
        Write-Host "-- pip check found dependency conflicts (see pyproject.toml's" -ForegroundColor Yellow
        Write-Host "   version caps near surya-ocr/sentence-transformers for the pattern" -ForegroundColor Yellow
        Write-Host "   this usually is) --" -ForegroundColor Yellow
        $Unexpected | ForEach-Object { Write-Host "   $_" -ForegroundColor Yellow }
        $Skipped.Add("pip check found conflicts -- see above")
    }
}
Write-Host ""

# ---------------------------------------------------------------------------
Write-Host "== [4/7] Detecting LLM backend for this machine ==" -ForegroundColor Cyan
$Backend = $ForceBackend
if (-not $Backend) {
    $HasNvidia = $false
    try {
        $gpus = Get-CimInstance Win32_VideoController -ErrorAction Stop | Select-Object -ExpandProperty Name
        $HasNvidia = ($gpus -join " ") -match "NVIDIA"
    } catch {}
    $Backend = if ($HasNvidia) { "vllm" } else { "ollama" }
}
Write-Host "selected backend: $Backend"

# On the Ollama (CPU/no-NVIDIA) path, gemma4:31b (~20GB + the 16k
# context) stays the model unless the host has under 32GB of RAM (then
# gemma4:12b) or under 12GB (gemma3:4b-it-qat), unless -OllamaModel was
# passed explicitly -- see the header comment.
# Without a GPU Ollama can use (an NVIDIA or AMD Radeon card), everything runs on the CPU:
# gemma4:31b then writes ~1 token/s on a laptop CPU and a Legal answer's longer calls
# (6k-token prompts) run past any sensible timeout, so the CPU-only default is gemma4:12b.
$CpuOnly = $false
if ($Backend -eq "ollama") {
    try {
        $gpuNames = (Get-CimInstance Win32_VideoController -ErrorAction Stop | Select-Object -ExpandProperty Name) -join " "
        $CpuOnly = -not ($gpuNames -match "NVIDIA|Radeon")
    } catch {}
}
$TotalRamGB = 0
try {
    $TotalRamGB = [math]::Round((Get-CimInstance Win32_ComputerSystem -ErrorAction Stop).TotalPhysicalMemory / 1GB)
} catch {}
if ($Backend -eq "ollama" -and -not $PSBoundParameters.ContainsKey("OllamaModel")) {
    if ($TotalRamGB -gt 0 -and $TotalRamGB -lt 12) {
        $OllamaModel = "gemma3:4b-it-qat"
    } elseif (($TotalRamGB -gt 0 -and $TotalRamGB -lt 32) -or $CpuOnly) {
        $OllamaModel = "gemma4:12b"
    }
    if ($OllamaModel -ne "gemma4:31b") {
        $why = if ($CpuOnly) { "no NVIDIA/AMD GPU detected (CPU only)" } else { "$TotalRamGB GB RAM detected" }
        Write-Host "[note] $why -- gemma4:31b is too slow or too large here," -ForegroundColor Yellow
        Write-Host "       so the model defaults to $OllamaModel. Pass -OllamaModel gemma4:31b to override." -ForegroundColor Yellow
    }
}
# One model call may take this long (seconds). config.yaml's limits (600/900) are sized for a GPU.
$RequestTimeoutS = if ($CpuOnly) { 3600 } else { 900 }
# Gemma runs with thinking off (Gemma 3 has no thinking mode; Gemma 4 matches it).
$SupportsThinking = if ($OllamaModel -like "gemma*") { "false" } else { "true" }
# General chat: the same Gemma as the Legal tab, with the same context window.
$ChatContextLength = 16384
# Translation: TranslateGemma, sized to match that Gemma (Gemma 4 builds the glossary around it).
if (-not $OllamaTranslateModel) {
    $OllamaTranslateModel = if ($OllamaModel -like "gemma4:31b*") { "translategemma:27b" }
        elseif ($OllamaModel -like "gemma4:12b*") { "translategemma:12b" }
        elseif ($OllamaModel -like "*4b*") { "translategemma:4b" }
        else { "translategemma:12b" }
}
Write-Host ""

# ---------------------------------------------------------------------------
if ($Backend -eq "vllm") {
    Write-Host "== [5/7] vLLM path: pulling serving image + downloading the model ==" -ForegroundColor Cyan
    if (Get-Command docker -ErrorAction SilentlyContinue) {
        docker pull vllm/vllm-openai:latest
        if ($LASTEXITCODE -ne 0) { $Skipped.Add("docker pull vllm/vllm-openai:latest") }
    } else {
        Write-Host "[skip] docker not found on PATH -- install Docker Desktop, then run:"
        Write-Host "       docker pull vllm/vllm-openai:latest"
        $Skipped.Add("docker pull vllm/vllm-openai:latest")
    }
    Write-Host "[note] vLLM needs an NVIDIA GPU with CUDA support (via Docker Desktop's" -ForegroundColor Yellow
    Write-Host "       WSL2 GPU passthrough on Windows). Confirm 'docker run --gpus all" -ForegroundColor Yellow
    Write-Host "       nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi' works before" -ForegroundColor Yellow
    Write-Host "       relying on 'docker compose up'." -ForegroundColor Yellow
    Write-Host ""

    & $VenvPy scripts/verify_vllm_launch.py
    Write-Host ""

    $HfCmd = Get-Command hf -ErrorAction SilentlyContinue
    if (-not $HfCmd) { $HfCmd = Get-Command huggingface-cli -ErrorAction SilentlyContinue }
    if ($HfCmd) {
        & $HfCmd.Source download $VllmModelRepo
        if ($LASTEXITCODE -ne 0) { $Skipped.Add("Gemma weights: $VllmModelRepo (gated: accept the license, then hf auth login)") }
    } else {
        Write-Host "[skip] Neither 'hf' nor 'huggingface-cli' found on PATH." -ForegroundColor Yellow
        $Skipped.Add("Gemma weights: $VllmModelRepo")
    }
    # config/config.yaml already defaults to backend: vllm -- no override file needed.
    Remove-Item ".env.local" -ErrorAction SilentlyContinue
} else {
    Write-Host "== [5/7] Ollama path: installing Ollama + pulling the model ==" -ForegroundColor Cyan
    if (-not (Get-Command ollama -ErrorAction SilentlyContinue)) {
        if (Get-Command winget -ErrorAction SilentlyContinue) {
            winget install --id Ollama.Ollama -e --accept-source-agreements --accept-package-agreements
            if ($LASTEXITCODE -ne 0) { $Skipped.Add("ollama (winget)") }
            # winget installs land ollama.exe under LocalAppData; refresh PATH for this session.
            $env:Path = "$env:LOCALAPPDATA\Programs\Ollama;$env:Path"
        } else {
            Write-Host "[skip] winget not found. Install manually from https://ollama.com/download" -ForegroundColor Yellow
            $Skipped.Add("ollama (manual install)")
        }
    } else {
        Write-Host "ollama already installed: $(ollama --version 2>&1 | Select-Object -First 1)"
    }

    if (Get-Command ollama -ErrorAction SilentlyContinue) {
        # The app can call more than one Ollama model back to back (the
        # general model, the Legal orchestrator if it's set to a different
        # tag, and the judge model in evaluations). Left at Ollama's default
        # of "as many as fit", two can end up loaded at once and the second
        # load fails with the same allocation error as an oversized single
        # model on a modest host. Pin it to one resident model at a time so
        # the second call evicts the first instead of fighting it for RAM.
        # Flash attention + an 8-bit KV cache halve the context's memory, so
        # the Legal tab's 16k window costs a 12B model ~1.3GB instead of ~2.6GB.
        $NeedsRestart = $false
        $OllamaSettings = [ordered]@{ OLLAMA_MAX_LOADED_MODELS = "1"; OLLAMA_FLASH_ATTENTION = "1"; OLLAMA_KV_CACHE_TYPE = "q8_0" }
        foreach ($name in $OllamaSettings.Keys) {
            if ([System.Environment]::GetEnvironmentVariable($name, "User") -ne $OllamaSettings[$name]) {
                [System.Environment]::SetEnvironmentVariable($name, $OllamaSettings[$name], "User")
                $NeedsRestart = $true
            }
            Set-Item -Path "Env:$name" -Value $OllamaSettings[$name]
        }

        $ollamaUp = $false
        try { Invoke-WebRequest -Uri "http://localhost:11434/api/tags" -UseBasicParsing -TimeoutSec 2 | Out-Null; $ollamaUp = $true } catch {}
        if ($ollamaUp -and $NeedsRestart) {
            Write-Host "Restarting Ollama so its new settings (one loaded model, flash attention, q8_0 KV cache) take effect..."
            Get-Process -Name "ollama", "ollama app" -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
            Start-Sleep -Seconds 2
            $ollamaUp = $false
        }
        if (-not $ollamaUp) {
            $OllamaAppExe = Join-Path $env:LOCALAPPDATA "Programs\Ollama\ollama app.exe"
            if (Test-Path $OllamaAppExe) {
                Write-Host "Starting the Ollama app in the background..."
                Start-Process -FilePath $OllamaAppExe
            } else {
                Write-Host "Starting 'ollama serve' in the background..."
                Start-Process -FilePath "ollama" -ArgumentList "serve" -WindowStyle Hidden
            }
            for ($i = 0; $i -lt 15 -and -not $ollamaUp; $i++) {
                Start-Sleep -Seconds 1
                try { Invoke-WebRequest -Uri "http://localhost:11434/api/tags" -UseBasicParsing -TimeoutSec 2 | Out-Null; $ollamaUp = $true } catch {}
            }
        }
        # The model-size selector above the tabs (config.yaml model_sizes): the 12B tags wherever
        # they fit, the 31B ones with 32GB+ of RAM (both when the RAM couldn't be read).
        $sizeTags = @()
        if ($TotalRamGB -eq 0 -or $TotalRamGB -ge 12) { $sizeTags += @("gemma4:12b", "translategemma:12b") }
        if ($TotalRamGB -eq 0 -or $TotalRamGB -ge 32) { $sizeTags += @("gemma4:31b", "translategemma:27b") }
        # The eval judge (config.yaml legal.judge_model, gpt-oss:20b): only the eval scripts use it,
        # but the status page lists it. ~13GB on disk, ~14GB resident.
        if (-not $SkipEvalJudge) {
            $judgeTag = $env:DOCSLIDES_LEGAL_JUDGE_MODEL
            if (-not $judgeTag) { $judgeTag = (& $VenvPy -c "from docslides.config import get_config; print(get_config().legal.judge_model or '')" 2>$null | Select-Object -Last 1) }
            if ($judgeTag) {
                if ($TotalRamGB -eq 0 -or $TotalRamGB -ge 16) { $sizeTags += $judgeTag.Trim() }
                else { $Notes.Add("eval judge $judgeTag not pulled: needs 16GB+ RAM ($TotalRamGB GB here)") }
            }
        }
        foreach ($tag in (@($OllamaModel, $OllamaTranslateModel) + $sizeTags | Select-Object -Unique)) {
            Write-Host "Pulling $tag (this is a large download, comparable to the vLLM weights)..."
            ollama pull $tag
            if ($LASTEXITCODE -ne 0) {
                Write-Host "[warn] 'ollama pull $tag' failed. Check the exact tag at" -ForegroundColor Yellow
                Write-Host "       https://ollama.com/library/$(($tag -split ':')[0]) and retry: ollama pull <tag>" -ForegroundColor Yellow
                $Skipped.Add("ollama pull $tag")
            }
        }
    }

    # Read by the GUI launcher / any local (non-Docker) run of the app so
    # config/config.yaml's vLLM defaults (general llm: + Legal orchestrator)
    # are overridden without editing it. docker-compose.
    # portable.yml sets the same vars itself, so it does not read this file.
    # Written without a BOM: Windows PowerShell 5.1's `Set-Content -Encoding
    # utf8` prepends one, which glues onto the first key
    # ("﻿DOCSLIDES_LLM_BACKEND") so the backend silently falls back to
    # vllm while the Ollama base URL still applies -> 404 on /chat/completions.
    $EnvLocal = @"
DOCSLIDES_LLM_BACKEND=ollama
DOCSLIDES_LLM_BASE_URL=http://localhost:11434
DOCSLIDES_LLM_MODEL=$OllamaModel
DOCSLIDES_LLM_SUPPORTS_THINKING=$SupportsThinking
DOCSLIDES_LLM_MAX_MODEL_LEN=$ChatContextLength
DOCSLIDES_LLM_REQUEST_TIMEOUT_S=$RequestTimeoutS
DOCSLIDES_LEGAL_ORCHESTRATOR_BACKEND=ollama
DOCSLIDES_LEGAL_ORCHESTRATOR_BASE_URL=http://localhost:11434
DOCSLIDES_LEGAL_ORCHESTRATOR_MODEL=$OllamaModel
DOCSLIDES_LEGAL_ORCHESTRATOR_SUPPORTS_THINKING=$SupportsThinking
DOCSLIDES_LEGAL_ORCHESTRATOR_MAX_MODEL_LEN=$LegalContextLength
DOCSLIDES_LEGAL_ORCHESTRATOR_REQUEST_TIMEOUT_S=$RequestTimeoutS
DOCSLIDES_TRANSLATOR_BACKEND=ollama
DOCSLIDES_TRANSLATOR_BASE_URL=http://localhost:11434
DOCSLIDES_TRANSLATOR_MODEL=$OllamaTranslateModel
DOCSLIDES_TRANSLATOR_MAX_MODEL_LEN=8192
DOCSLIDES_TRANSLATOR_REQUEST_TIMEOUT_S=$RequestTimeoutS

"@
    [System.IO.File]::WriteAllText((Join-Path $RepoRoot ".env.local"), $EnvLocal, (New-Object System.Text.UTF8Encoding $false))
    Write-Host "wrote $RepoRoot\.env.local (backend=ollama, chat + legal model=$OllamaModel, translation model=$OllamaTranslateModel, chat context=$ChatContextLength, legal context=$LegalContextLength)"
}
Write-Host ""

# ---------------------------------------------------------------------------
Write-Host "== [6/7] Downloading language/OCR model weights ==" -ForegroundColor Cyan

Write-Host "-- fastText language-id model (lid.176, ~125MB) --"
$LidPath = Join-Path $ModelsDir "lid.176.bin"
if (Test-Path $LidPath) {
    Write-Host "already present: $LidPath"
} else {
    try {
        Invoke-WebRequest -Uri "https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin" `
            -OutFile "$LidPath.part" -UseBasicParsing
        Move-Item "$LidPath.part" $LidPath -Force
        Write-Host "done: $LidPath"
    } catch {
        Write-Host "[skip] fastText download failed: $_" -ForegroundColor Yellow
        Remove-Item "$LidPath.part" -ErrorAction SilentlyContinue
        $Skipped.Add("fastText lid.176")
    }
}
Write-Host ""

Write-Host "-- spaCy small pipelines (en, fr, es, it, de) --"
$spacyOk = & $VenvPy -c "import spacy" 2>$null; $spacyAvailable = $LASTEXITCODE -eq 0
if ($spacyAvailable) {
    foreach ($model in @("en_core_web_sm", "fr_core_news_sm", "es_core_news_sm", "it_core_news_sm", "de_core_news_sm")) {
        & $VenvPy -m spacy download $model
        if ($LASTEXITCODE -ne 0) { $Skipped.Add("spacy:$model") }
    }
} else {
    Write-Host "[skip] spacy not installed in this environment." -ForegroundColor Yellow
    $Skipped.Add("spacy (all models)")
}
Write-Host ""

Write-Host "-- Legal retrieval models (Hugging Face cache): embedder + reranker --"
# config.yaml legal.retrieval.embedding_model / reranker_model (BAAI/bge-m3, BAAI/bge-reranker-v2-m3).
# Without this they download on the first Legal question; the Agentic RAG step below also needs
# them (it shares the cache) but only runs when its pipeline is present.
$hfScript = @"
from huggingface_hub import list_repo_files, snapshot_download
from docslides.config import get_config
r = get_config().legal.retrieval
for repo in [m for m in (r.embedding_model, r.reranker_model) if m]:
    files = list_repo_files(repo)
    ignore = ["onnx/*", "*.onnx", "*.onnx_data", "imgs/*", "*.png", "*.jpg"]
    # Both weight formats in the repo: take safetensors only.
    if any(f.endswith(".safetensors") and "/" not in f for f in files):
        ignore += ["*.bin", "*.pt", "*.h5", "*.msgpack", "*.ot"]
    print("downloading", repo, flush=True)
    snapshot_download(repo, ignore_patterns=ignore)
"@
$hfScript | & $VenvPy -
if ($LASTEXITCODE -ne 0) { $Skipped.Add("Legal retrieval models (bge-m3 / bge-reranker-v2-m3)") }
Write-Host ""

Write-Host "-- Stanza pipelines (ar, he) --"
& $VenvPy -c "import stanza" 2>$null
if ($LASTEXITCODE -eq 0) {
    & $VenvPy -c "import stanza; stanza.download('ar'); stanza.download('he')"
    if ($LASTEXITCODE -ne 0) { $Skipped.Add("stanza:ar/he") }
} else {
    Write-Host "[skip] stanza not installed in this environment." -ForegroundColor Yellow
    $Skipped.Add("stanza (ar/he)")
}
Write-Host ""

if (-not $SkipHeavyOcr) {
    Write-Host "-- PaddleOCR PP-OCRv6 / PaddleOCR-VL model weights --"
    & $VenvPy -c "import paddleocr" 2>$null
    if ($LASTEXITCODE -eq 0) {
        # paddleocr 3.x removed use_angle_cls/show_log/use_gpu (now
        # use_textline_orientation/device, or just rely on defaults) --
        # kwargs it doesn't recognize raise ValueError rather than being
        # ignored, so keep this call minimal and version-tolerant.
        $paddleScript = @"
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
"@
        $paddleScript | & $VenvPy -
        if ($LASTEXITCODE -ne 0) { $Skipped.Add("paddleocr/paddleocr-vl weights") }
    } else {
        Write-Host "[skip] paddleocr not installed in this environment." -ForegroundColor Yellow
        $Skipped.Add("paddleocr/paddleocr-vl weights")
    }
    Write-Host ""

    Write-Host "-- Surya OCR (Hebrew primary, Arabic GPU fallback) --"
    & $VenvPy -c "import surya" 2>$null
    if ($LASTEXITCODE -eq 0) {
        # surya-ocr's API was rewritten around its "Predictor" classes
        # (surya.detection.DetectionPredictor / surya.recognition.
        # RecognitionPredictor); the old surya.model.* module path is gone.
        # Since 0.16 RecognitionPredictor wraps a shared FoundationPredictor
        # (same construction as src/docslides/ocr/engines.py's SuryaEngine).
        # Predictor.__init__ loads (and thus downloads) weights eagerly.
        $suryaScript = @"
from surya.detection import DetectionPredictor
from surya.foundation import FoundationPredictor
from surya.recognition import RecognitionPredictor
DetectionPredictor()
RecognitionPredictor(FoundationPredictor())
"@
        $suryaScript | & $VenvPy -
        if ($LASTEXITCODE -ne 0) { $Skipped.Add("surya weights") }
    } else {
        Write-Host "[skip] surya (surya-ocr) not installed in this environment." -ForegroundColor Yellow
        $Skipped.Add("surya weights")
    }
    Write-Host ""
} else {
    Write-Host "-- skipping PaddleOCR/Surya weights (-SkipHeavyOcr) --"
    $Skipped.Add("paddleocr/surya weights [skipped by request]")
    Write-Host ""
}

Write-Host "-- System tools: LibreOffice (DOCX/PPTX/XLSX -> PDF) + Tesseract OCR and its language data --"
# Both are machine-wide installers that need administrator rights. From a normal shell winget
# raised one UAC prompt per installer, and a missed/cancelled/timed-out prompt failed the install
# (1602 / "canceled by the user") -- so they now run together in ONE elevated step.
$TessDir = Join-Path $env:ProgramFiles "Tesseract-OCR"
$TessExe = Join-Path $TessDir "tesseract.exe"
$SofficeExe = @("$env:ProgramFiles\LibreOffice\program\soffice.exe", "${env:ProgramFiles(x86)}\LibreOffice\program\soffice.exe") |
    Where-Object { $_ -and (Test-Path $_) } | Select-Object -First 1
$TessLangs = (& $VenvPy -c "from docslides.config import get_config; print(','.join(sorted(set(get_config().ocr.tesseract.lang_codes.values()) | {'eng'})))" 2>$null | Select-Object -Last 1)
if (-not $TessLangs) { $TessLangs = "eng,fra,spa,ita,deu,ara,heb" }
function Get-MissingTessLangs {
    if (-not (Test-Path $TessExe)) { return @($TessLangs -split ",") }
    $have = (& $TessExe --list-langs 2>$null | Select-Object -Skip 1 | ForEach-Object { $_.Trim() })
    @($TessLangs -split "," | Where-Object { $have -notcontains $_ })
}
$needLibre = -not $SofficeExe
$missingLangs = Get-MissingTessLangs
$needTess = $missingLangs.Count -gt 0
if ($SkipSystemTools) {
    Write-Host "[skip] -SkipSystemTools" -ForegroundColor Yellow
    if ($needLibre) { $Skipped.Add("LibreOffice [skipped by request]") }
    if ($needTess) { $Skipped.Add("Tesseract [skipped by request]") }
} elseif (-not $needLibre -and -not $needTess) {
    Write-Host "LibreOffice: $SofficeExe"
    Write-Host "Tesseract:   $TessExe (languages $TessLangs)"
} else {
    $toolArgs = @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "`"$(Join-Path $RepoRoot 'scripts\install_system_tools.ps1')`"",
                  "-Languages", $TessLangs)
    if (-not $needLibre) { $toolArgs += "-SkipLibreOffice" }
    if (-not $needTess) { $toolArgs += "-SkipTesseract" }
    $isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole(
        [Security.Principal.WindowsBuiltInRole]::Administrator)
    if ($isAdmin) {
        & powershell.exe @toolArgs
    } else {
        $toolLog = Join-Path $env:TEMP "docslides-system-tools.log"
        Remove-Item $toolLog -ErrorAction SilentlyContinue
        Write-Host ">> Windows will ask for administrator approval (UAC) ONCE, to install" -ForegroundColor Yellow
        Write-Host ">> $(@(if ($needLibre) {'LibreOffice'}; if ($needTess) {'Tesseract + languages ' + ($missingLangs -join ',')}) -join ' and ')." -ForegroundColor Yellow
        Write-Host ">> Click Yes -- the prompt may be blinking in the taskbar. This takes a few minutes." -ForegroundColor Yellow
        try {
            Start-Process powershell.exe -Verb RunAs -Wait -ArgumentList (@($toolArgs) + @("-Log", "`"$toolLog`""))
        } catch {
            Write-Host "[warn] Administrator approval was declined: $_" -ForegroundColor Yellow
        }
        if (Test-Path $toolLog) { Get-Content $toolLog | Where-Object { $_ -notmatch '^\*{10,}|^(Windows PowerShell transcript|Start time|End time|Username|RunAs User|Configuration Name|Machine|Host Application|Process ID|PSVersion|PSEdition|PSCompatibleVersions|BuildVersion|CLRVersion|WSManStackVersion|PSRemotingProtocolVersion|SerializationVersion)' } | ForEach-Object { Write-Host "   $_" } }
    }
    # Judge by what's on disk now, not by exit codes.
    $SofficeExe = @("$env:ProgramFiles\LibreOffice\program\soffice.exe", "${env:ProgramFiles(x86)}\LibreOffice\program\soffice.exe") |
        Where-Object { $_ -and (Test-Path $_) } | Select-Object -First 1
    if (-not $SofficeExe) { $Skipped.Add("LibreOffice: run scripts\install_system_tools.ps1 from an Administrator PowerShell") }
    $missingLangs = Get-MissingTessLangs
    if (-not (Test-Path $TessExe)) { $Skipped.Add("Tesseract: run scripts\install_system_tools.ps1 from an Administrator PowerShell") }
    elseif ($missingLangs.Count -gt 0) { $Skipped.Add("Tesseract language data missing: $($missingLangs -join ', ') (run scripts\install_system_tools.ps1 as Administrator)") }
}
# This session (and the processes it starts) sees Tesseract without a new terminal.
if ((Test-Path $TessExe) -and (($env:Path -split ";") -notcontains $TessDir)) { $env:Path = "$env:Path;$TessDir" }
Write-Host ""

# ---------------------------------------------------------------------------
Write-Host "== [7/7] MinerU (magic-pdf) layout/table/formula model weights ==" -ForegroundColor Cyan
& $VenvPy -c "import magic_pdf" 2>$null
if ($LASTEXITCODE -eq 0) {
    # PDF-Extract-Kit bundles many nested OCR/table/formula model files;
    # combined with a long repo path this can exceed Windows' 260-char
    # MAX_PATH and fail with "[Errno 2] No such file or directory" on the
    # deepest files. Best-effort fix it at the source (needs admin; silently
    # no-ops otherwise) and shorten our own path prefix as a second line of
    # defense either way.
    try {
        $lp = Get-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" -Name LongPathsEnabled -ErrorAction Stop
        if ($lp.LongPathsEnabled -ne 1) {
            Set-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" -Name LongPathsEnabled -Value 1 -ErrorAction Stop
            Write-Host "[info] Enabled Windows long-path support (HKLM LongPathsEnabled=1)." -ForegroundColor Yellow
        }
    } catch {
        Write-Host "[note] Could not verify/enable Windows long-path support (needs admin)." -ForegroundColor Yellow
        Write-Host "       If the download below fails with 'No such file or directory' on a" -ForegroundColor Yellow
        Write-Host "       long path, re-run this script as Administrator, or enable it manually:" -ForegroundColor Yellow
        Write-Host "       https://learn.microsoft.com/windows/win32/fileio/maximum-file-path-limitation" -ForegroundColor Yellow
    }

    $mineruDir = Join-Path (Resolve-Path $ModelsDir) "mineru"
    New-Item -ItemType Directory -Force -Path $mineruDir | Out-Null
    $mineruScript = @"
import json, os
from pathlib import Path
from huggingface_hub import snapshot_download

models_dir = Path(r"$mineruDir")
try:
    # Shortened folder names (not the upstream repo names) to leave more of
    # the 260-char Windows path budget for the repos' own deep subfolders.
    snapshot_download(repo_id="opendatalab/PDF-Extract-Kit-1.0", local_dir=str(models_dir / "pek"))
    snapshot_download(repo_id="hantian/layoutreader", local_dir=str(models_dir / "lr"))
except OSError as exc:
    if os.name == "nt" and getattr(exc, "errno", None) == 2:
        print(f"[warn] MinerU model download hit a Windows path-length limit: {exc}")
        print("       Re-run this script as Administrator so it can enable long-path")
        print("       support (HKLM...FileSystem LongPathsEnabled), or move this repo")
        print("       to a shorter path (e.g. C:\\docslides) and re-run.")
    else:
        print(f"[warn] MinerU model download failed: {exc}")
        print("       Repo IDs drift across magic-pdf releases -- check the current")
        print("       instructions at https://github.com/opendatalab/MinerU for the")
        print("       installed version and download manually.")
    raise SystemExit(1)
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
# no Windows wheel and is painful to build from source there. doclayout_yolo
# is bundled in the [full] extra and needs no detectron2 -- use it instead.
config.setdefault("layout-config", {"model": "doclayout_yolo"})
config_path.write_text(json.dumps(config, indent=2))
print(f"wrote {config_path}")
"@
    $mineruScript | & $VenvPy -
    if ($LASTEXITCODE -ne 0) { $Skipped.Add("MinerU model weights (see warning above)") }

    Write-Host "-- Patching known magic-pdf/fasttext upstream bugs (see scripts/patch_mineru.py) --"
    & $VenvPy scripts/patch_mineru.py
} else {
    Write-Host "[skip] magic_pdf not installed -- skipped MinerU extra above." -ForegroundColor Yellow
    $Skipped.Add("MinerU model weights [magic_pdf not installed]")
}
Write-Host ""

# ---------------------------------------------------------------------------
# Agentic RAG tab: the LPJ pipeline (package lpj_rag) is a separate project with its own venv,
# served by `python -m lpj_rag serve` (gui/launcher.py starts it). Its frameworks come from
# requirements-agentic-rag.txt; its models must already be in the Hugging Face cache because
# lpj_rag runs with HF_HUB_OFFLINE=1. Vector store: LanceDB, under RAG_LPJ/work.
Write-Host "== [extra] Agentic RAG (LPJ pipeline: venv, frameworks, models) ==" -ForegroundColor Cyan
$InRepoLpjDir = Join-Path $RepoRoot "RAG_LPJ\pipeline"
if (-not $LpjPipelineDir) {
    # -LpjPipelineDir, else LPJ_RAG_DIR (environment), else RAG_LPJ\pipeline inside this repo (its
    # home: archive, pipeline and index live there, git-ignored but for the code), else an earlier
    # .env.local's LPJ_RAG_DIR (a pipeline kept elsewhere).
    $LpjPipelineDir = if ($env:LPJ_RAG_DIR) { $env:LPJ_RAG_DIR } elseif (Test-Path (Join-Path $InRepoLpjDir "lpj_rag")) { $InRepoLpjDir } elseif ($PrevEnvLocal["LPJ_RAG_DIR"]) { $PrevEnvLocal["LPJ_RAG_DIR"] } else { $InRepoLpjDir }
}
if (Test-Path $LpjPipelineDir) { $LpjPipelineDir = (Resolve-Path $LpjPipelineDir).Path }
if ($SkipAgenticRag) {
    Write-Host "[skip] -SkipAgenticRag" -ForegroundColor Yellow
    $Skipped.Add("Agentic RAG pipeline [skipped by request]")
} elseif (-not (Test-Path (Join-Path $LpjPipelineDir "lpj_rag"))) {
    Write-Host "[skip] No LPJ pipeline at $LpjPipelineDir (pass -LpjPipelineDir or set LPJ_RAG_DIR)." -ForegroundColor Yellow
    $Skipped.Add("Agentic RAG pipeline (not found at $LpjPipelineDir)")
} else {
    Write-Host "pipeline: $LpjPipelineDir"
    # The launcher finds the pipeline through LPJ_RAG_DIR in .env.local when it isn't inside this repo.
    if ($LpjPipelineDir -ne [System.IO.Path]::GetFullPath($InRepoLpjDir)) {
        $ExtraEnv["LPJ_RAG_DIR"] = $LpjPipelineDir
    }
    $LpjVenv = Join-Path $LpjPipelineDir ".venv"
    $LpjPy = Join-Path $LpjVenv "Scripts\python.exe"
    $LpjRoot = Split-Path $LpjPipelineDir -Parent    # RAG_LPJ: pipeline\ plus work\ (index, reports)
    $lpjOk = $true

    # A RAG_LPJ folder brought from another PC or an earlier Windows install is still owned by
    # that account: this one can only read it, so the venv can't be rebuilt nor work\ written.
    # Take ownership of it (one UAC prompt), as the system tools step does for its installs.
    function Test-Writable([string]$Dir) {
        $probe = Join-Path $Dir ".setup_write_test"
        try { [System.IO.File]::WriteAllText($probe, ""); Remove-Item $probe -Force; return $true } catch { return $false }
    }
    if (-not (Test-Writable $LpjPipelineDir) -or ((Test-Path $LpjVenv) -and -not (Test-Writable $LpjVenv))) {
        $me = "$env:USERDOMAIN\$env:USERNAME"
        Write-Host "[fix] $LpjRoot belongs to another Windows account (copied from another PC or an old" -ForegroundColor Yellow
        Write-Host "      install) -- $me can only read it. Taking ownership; this can take a few minutes." -ForegroundColor Yellow
        $grant = "takeown /f `"$LpjRoot`" /r /d y >nul 2>&1 & icacls `"$LpjRoot`" /grant `"${me}:(OI)(CI)F`" /t /c /q >nul 2>&1"
        $isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole(
            [Security.Principal.WindowsBuiltInRole]::Administrator)
        if ($isAdmin) {
            cmd.exe /c $grant
        } else {
            Write-Host ">> Windows will ask for administrator approval (UAC) to take ownership of $LpjRoot -- click Yes." -ForegroundColor Yellow
            try { Start-Process cmd.exe -Verb RunAs -Wait -WindowStyle Hidden -ArgumentList "/c $grant" }
            catch { Write-Host "[warn] Administrator approval was declined: $_" -ForegroundColor Yellow }
        }
        if (-not (Test-Writable $LpjPipelineDir) -or ((Test-Path $LpjVenv) -and -not (Test-Writable $LpjVenv))) {
            Write-Host "[fail] $LpjRoot is still read-only for $me." -ForegroundColor Red
            $Skipped.Add("Agentic RAG: $LpjRoot is owned by another account -- from an Administrator prompt run: takeown /f `"$LpjRoot`" /r /d y; icacls `"$LpjRoot`" /grant `"${me}:(OI)(CI)F`" /t /c /q -- then re-run setup")
            $lpjOk = $false
        }
    }

    # A venv copied from another PC (or made by a Python since uninstalled) still has python.exe,
    # but it points at a base interpreter that isn't here ("No Python at ..."): rebuild it.
    if ($lpjOk -and (Test-Path $LpjPy)) {
        & $LpjPy -c "import sys" *>$null
        if ($LASTEXITCODE -ne 0) {
            $venvHome = (Get-Content (Join-Path $LpjVenv "pyvenv.cfg") -ErrorAction SilentlyContinue | Select-String '^home\s*=' | Select-Object -First 1)
            Write-Host "[fix] $LpjVenv doesn't run on this machine ($venvHome) -- recreating it." -ForegroundColor Yellow
            Remove-Item $LpjVenv -Recurse -Force -ErrorAction SilentlyContinue
            if (Test-Path $LpjPy) {
                Write-Host "[fail] couldn't delete $LpjVenv (a file in use? close the app and re-run)." -ForegroundColor Red
                $Skipped.Add("Agentic RAG: delete $LpjVenv by hand (close the app first), then re-run setup")
                $lpjOk = $false
            }
        }
    }
    if ($lpjOk -and -not (Test-Path $LpjPy)) {
        & $PythonExe @PythonArgs -m venv $LpjVenv
        if (-not (Test-Path $LpjPy)) { $lpjOk = $false; $Skipped.Add("Agentic RAG: couldn't create $LpjVenv") }
    }
    if ($lpjOk) {
        & $LpjPy -m ensurepip --upgrade *>$null
        # No NVIDIA GPU: the CPU torch wheel (~200MB instead of ~2.5GB of CUDA libraries).
        & $LpjPy -c "import torch" 2>$null
        if ($LASTEXITCODE -ne 0 -and -not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) {
            & $LpjPy -m pip install torch --index-url https://download.pytorch.org/whl/cpu
            if ($LASTEXITCODE -ne 0) { $lpjOk = $false }
        }
        & $LpjPy -m pip install -r (Join-Path $RepoRoot "requirements-agentic-rag.txt")
        if ($LASTEXITCODE -ne 0) { $lpjOk = $false }
        if (-not $lpjOk) { $Skipped.Add("Agentic RAG frameworks: $LpjPy -m pip install -r requirements-agentic-rag.txt") }
    }
    if (-not $lpjOk) {
        Write-Host "[skip] Agentic RAG models and answer model -- the pipeline's venv isn't ready (see above)." -ForegroundColor Yellow
    } else {
        Write-Host "-- Agentic RAG models (Hugging Face cache): bge-m3, bge-reranker-v2-m3 --"
        $lpjModels = @"
import os, sys
os.environ.pop("HF_HUB_OFFLINE", None)
import yaml
from huggingface_hub import list_repo_files, snapshot_download
cfg = yaml.safe_load(open(os.path.join(sys.argv[1], "config.yaml"), encoding="utf-8"))
repos = {cfg["embed"]["model"], cfg["search"]["reranker"], cfg["chunk"]["tokenizer"]} - {"regex"}
for repo in sorted(repos):
    print("downloading", repo, flush=True)
    # bge-m3 ships only pytorch_model.bin, the reranker only model.safetensors: take the .bin when a
    # repo has no safetensors, or the embedder has no weights once lpj_rag runs offline.
    weights = "*.safetensors" if any(f.endswith(".safetensors") for f in list_repo_files(repo)) else "*.bin"
    snapshot_download(repo, allow_patterns=["*.json", weights, "*.model", "*.txt", "sentencepiece*", "1_Pooling/*"])
print(cfg["llm"]["model"])
"@
        $lpjOut = $lpjModels | & $LpjPy - $LpjPipelineDir
        if ($LASTEXITCODE -ne 0) {
            $Skipped.Add("Agentic RAG models (bge-m3 / bge-reranker-v2-m3)")
        } else {
            $lpjOut | Select-Object -SkipLast 1 | ForEach-Object { Write-Host $_ }
            $lpjLlm = ($lpjOut | Select-Object -Last 1).Trim()
            if (Get-Command ollama -ErrorAction SilentlyContinue) {
                Write-Host "-- Agentic RAG answer model (Ollama): $lpjLlm --"
                ollama pull $lpjLlm
                if ($LASTEXITCODE -ne 0) { $Skipped.Add("ollama pull $lpjLlm (Agentic RAG)") }
            } else {
                Write-Host "[skip] ollama not on PATH -- the Agentic RAG tab needs it (install from https://ollama.com, then: ollama pull $lpjLlm)" -ForegroundColor Yellow
                $Skipped.Add("ollama + $lpjLlm (Agentic RAG)")
            }
        }
    }
    if (-not (Test-Path $TessExe)) {
        Write-Host "[note] the LPJ index build OCRs with Tesseract (paths.tesseract in its config.yaml)." -ForegroundColor Yellow
    }
    $lpjIndex = Join-Path (Split-Path $LpjPipelineDir -Parent) "work\lancedb"
    if (-not (Test-Path $lpjIndex)) {
        Write-Host "[note] No index yet -- build it once: cd $LpjPipelineDir; .venv\Scripts\python -m lpj_rag all" -ForegroundColor Yellow
    }
}
Write-Host ""

# ---------------------------------------------------------------------------
# Legal tab case law: config.yaml legal.corpus.caselaw_dir (./data/israeli_caselaw). The index is
# built on Kaggle/Colab (caselaw/README.md), not here -- setup only finds an existing one.
Write-Host "== [extra] Case-law index ==" -ForegroundColor Cyan
function Test-CaseLawIndex([string]$Dir) { $Dir -and (Test-Path (Join-Path $Dir "lancedb")) -and (Test-Path (Join-Path $Dir "state\chunk.done.json")) }
$DefaultCaseLaw = Join-Path $RepoRoot "data\israeli_caselaw"
if (-not $CaseLawDir) {
    $CaseLawDir = @($env:DOCSLIDES_LEGAL_CASELAW_DIR, $PrevEnvLocal["DOCSLIDES_LEGAL_CASELAW_DIR"], $DefaultCaseLaw) |
        Where-Object { Test-CaseLawIndex $_ } | Select-Object -First 1
}
if (-not $CaseLawDir) {
    $CaseLawDir = Get-ProjectRoots | ForEach-Object { (Join-Path $_ "CaseDatabase\israeli_caselaw"), (Join-Path $_ "israeli_caselaw") } |
        Where-Object { Test-CaseLawIndex $_ } | Select-Object -First 1
}
if (Test-CaseLawIndex $CaseLawDir) {
    $CaseLawDir = (Resolve-Path $CaseLawDir).Path
    Write-Host "case-law index: $CaseLawDir"
    if ($CaseLawDir -ne (Resolve-Path $DefaultCaseLaw -ErrorAction SilentlyContinue).Path) { $ExtraEnv["DOCSLIDES_LEGAL_CASELAW_DIR"] = $CaseLawDir }
} else {
    Write-Host "[skip] No built case-law index found (pass -CaseLawDir, or unzip the ingest's output to data\israeli_caselaw)." -ForegroundColor Yellow
    $Skipped.Add("Case-law index: build it on Kaggle (caselaw/README.md) and unzip to data\israeli_caselaw, or pass -CaseLawDir")
}
Write-Host ""

# Paths found on this machine go into .env.local for either backend (gui\launcher.py applies every key).
if ($ExtraEnv.Count -gt 0) {
    $envPath = Join-Path $RepoRoot ".env.local"
    $lines = if (Test-Path $envPath) { @([System.IO.File]::ReadAllLines($envPath) | Where-Object { $_ -notmatch "^($(@($ExtraEnv.Keys) -join '|'))=" -and $_.Trim() }) } else { @() }
    $lines += @($ExtraEnv.Keys | ForEach-Object { "$_=$($ExtraEnv[$_])" })
    [System.IO.File]::WriteAllText($envPath, (($lines -join "`r`n") + "`r`n"), (New-Object System.Text.UTF8Encoding $false))
    foreach ($k in $ExtraEnv.Keys) { Write-Host "wrote $k=$($ExtraEnv[$k]) to .env.local" }
    Write-Host ""
}

if (-not (Test-Path (Join-Path $RepoRoot "assets\templates\default.potx"))) {
    $Notes.Add("No slide template at assets\templates\default.potx -- decks use python-pptx's blank default (copy your .potx there)")
}

# ---------------------------------------------------------------------------
foreach ($note in $Notes) { Write-Host "[note] $note" -ForegroundColor Yellow }
if ($Skipped.Count -eq 0) {
    Write-Host "Done. Everything installed and downloaded successfully." -ForegroundColor Green
} else {
    Write-Host "Finished with $($Skipped.Count) step(s) skipped/failed:" -ForegroundColor Yellow
    foreach ($item in $Skipped) { Write-Host "  - $item" }
    Write-Host "Re-run this script after addressing them -- it's safe to re-run."
}
Write-Host ""
Write-Host "Next steps ($Backend backend selected):"
if ($Backend -eq "vllm") {
    Write-Host "  1. GPU host: docker compose up -d          # starts vllm + app"
    Write-Host "  2. Or dev-run the app only:  .venv\Scripts\python.exe -m uvicorn docslides.api.main:run --factory"
} else {
    Write-Host "  1. Docker:   docker compose -f docker-compose.portable.yml up -d"
    Write-Host "  2. Or locally: Get-Content .env.local | ForEach-Object { if (`$_ -match '^([^=]+)=(.*)$') { Set-Item -Path Env:`$(`$Matches[1]) -Value `$Matches[2] } }; .venv\Scripts\python.exe -m uvicorn docslides.api.main:app --host 0.0.0.0 --port 8456"
    Write-Host "  3. Or just use gui\DocSlides.bat -- it reads .env.local automatically."
}
