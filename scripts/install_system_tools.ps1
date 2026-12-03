<#
.SYNOPSIS
    The machine-wide installs the app needs, which require administrator rights:
    LibreOffice (DOCX/PPTX/XLSX -> PDF for MinerU) and Tesseract OCR with its
    language data. scripts/setup.ps1 runs this once, elevated (one UAC prompt),
    when they are missing; you can also run it yourself from an Administrator
    PowerShell:  .\scripts\install_system_tools.ps1

    Why a separate elevated step: both installers are machine-wide (MSI / NSIS)
    and need admin. Run from a normal shell, winget raises a UAC prompt per
    installer; if that prompt is missed, cancelled or times out, the install
    fails with 1602 / 0x800704C7 ("canceled by the user") and setup carried on
    without them.

    Tesseract's silent install (/S) ships only eng + osd, so the other language
    packs (fra, spa, ita, deu, ara, heb by default) are downloaded from
    github.com/tesseract-ocr/tessdata into its tessdata folder.

.PARAMETER Languages
    Comma-separated Tesseract language codes to make sure are installed.
.PARAMETER Log
    Transcript file (setup.ps1 reads it back, since an elevated window closes).
.PARAMETER SkipLibreOffice
.PARAMETER SkipTesseract
#>
param(
    [string]$Languages = "eng,fra,spa,ita,deu,ara,heb",
    [string]$Log = "",
    [switch]$SkipLibreOffice,
    [switch]$SkipTesseract
)

$ErrorActionPreference = "Continue"
$ProgressPreference = "SilentlyContinue"   # Invoke-WebRequest is many times slower with the progress bar
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
if ($Log) { Start-Transcript -Path $Log -Force | Out-Null }

$isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole(
    [Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $isAdmin) {
    Write-Host "[warn] Not running as Administrator -- the installers below will each ask for UAC approval." -ForegroundColor Yellow
}

$wingetArgs = @("--exact", "--source", "winget", "--silent", "--accept-source-agreements",
                "--accept-package-agreements", "--disable-interactivity")
# winget's "already installed" / "no newer version" codes are success here.
$okCodes = @(0, -1978335189, -1978335135)

function Install-WingetPackage([string]$Id) {
    if (-not (Get-Command winget -ErrorAction SilentlyContinue)) {
        Write-Host "[fail] winget not found -- install $Id by hand." -ForegroundColor Red
        return $false
    }
    Write-Host "winget install $Id ..."
    winget install --id $Id @wingetArgs
    $code = $LASTEXITCODE
    if ($okCodes -contains $code) { return $true }
    $hint = switch ($code) {
        1602        { "the installer was cancelled (UAC prompt declined or timed out)" }
        -2147023673 { "the installer was cancelled (UAC prompt declined or timed out)" }
        1618        { "another installation is in progress -- retry when it finishes" }
        default     { "see winget's log under %LOCALAPPDATA%\Packages\Microsoft.DesktopAppInstaller_8wekyb3d8bbwe\LocalState\DiagOutputDir" }
    }
    Write-Host "[fail] winget install $Id exited with $code -- $hint" -ForegroundColor Red
    return $false
}

$failed = 0

# --- LibreOffice ------------------------------------------------------------
if (-not $SkipLibreOffice) {
    $soffice = @("$env:ProgramFiles\LibreOffice\program\soffice.exe", "${env:ProgramFiles(x86)}\LibreOffice\program\soffice.exe") |
        Where-Object { $_ -and (Test-Path $_) } | Select-Object -First 1
    if ($soffice) {
        Write-Host "LibreOffice already installed: $soffice"
    } elseif (-not (Install-WingetPackage "TheDocumentFoundation.LibreOffice")) {
        $failed++
    }
}

# --- Tesseract + language data ----------------------------------------------
if (-not $SkipTesseract) {
    $tessDir = Join-Path $env:ProgramFiles "Tesseract-OCR"
    $tessExe = Join-Path $tessDir "tesseract.exe"
    if (Test-Path $tessExe) {
        Write-Host "Tesseract already installed: $tessExe"
    } elseif (-not (Install-WingetPackage "UB-Mannheim.TesseractOCR")) {
        $failed++
    }
    if (Test-Path $tessExe) {
        $tessdata = Join-Path $tessDir "tessdata"
        foreach ($lang in ($Languages -split "," | ForEach-Object { $_.Trim() } | Where-Object { $_ })) {
            $target = Join-Path $tessdata "$lang.traineddata"
            if (Test-Path $target) { continue }
            Write-Host "downloading Tesseract language data: $lang"
            try {
                Invoke-WebRequest -Uri "https://github.com/tesseract-ocr/tessdata/raw/main/$lang.traineddata" `
                    -OutFile "$target.part" -UseBasicParsing
                Move-Item "$target.part" $target -Force
            } catch {
                Write-Host "[fail] $lang.traineddata: $_" -ForegroundColor Red
                Remove-Item "$target.part" -ErrorAction SilentlyContinue
                $failed++
            }
        }
        # pytesseract calls plain `tesseract`: put it on the machine PATH.
        $machinePath = [Environment]::GetEnvironmentVariable("Path", "Machine")
        if (($machinePath -split ";") -notcontains $tessDir) {
            if ($isAdmin) {
                [Environment]::SetEnvironmentVariable("Path", "$machinePath;$tessDir", "Machine")
                Write-Host "added $tessDir to the machine PATH"
            } else {
                $userPath = [Environment]::GetEnvironmentVariable("Path", "User")
                if (($userPath -split ";") -notcontains $tessDir) {
                    [Environment]::SetEnvironmentVariable("Path", "$userPath;$tessDir", "User")
                    Write-Host "added $tessDir to the user PATH"
                }
            }
        }
    }
}

if ($failed -eq 0) { Write-Host "System tools: OK" -ForegroundColor Green } else { Write-Host "System tools: $failed step(s) failed" -ForegroundColor Yellow }
if ($Log) { Stop-Transcript | Out-Null }
exit $failed
