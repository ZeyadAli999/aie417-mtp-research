@echo off
setlocal
cd /d "%~dp0.."
set "CUDA_VISIBLE_DEVICES=-1"
set "HF_HUB_OFFLINE=1"
set "TRANSFORMERS_OFFLINE=1"
set "HF_HUB_DISABLE_TELEMETRY=1"

if /i "%~1"=="offline" (
    echo Evidence-only fallback: http://127.0.0.1:8185/#demo
    python -m tools.review_server --port 8185
    exit /b
)

set "review_python=%CD%\.venv\Scripts\python.exe"
if not exist "%review_python%" set "review_python=%CD%\..\mtp-research\.venv-dev\Scripts\python.exe"
if not exist "%review_python%" set "review_python=python"
set "review_tokenizer=%USERPROFILE%\.cache\huggingface\hub\models--distilbert--distilgpt2\snapshots\2290a62682d06624634c1f46a6ad5be0f47f38aa"
if defined HF_HUB_CACHE set "review_tokenizer=%HF_HUB_CACHE%\models--distilbert--distilgpt2\snapshots\2290a62682d06624634c1f46a6ad5be0f47f38aa"
echo Live CPU dashboard: http://127.0.0.1:8184/
if exist "%review_tokenizer%\tokenizer.json" (
    "%review_python%" -m tools.review_server --live --port 8184 --tokenizer "%review_tokenizer%"
) else (
    "%review_python%" -m tools.review_server --live --port 8184
)
if errorlevel 1 pause
