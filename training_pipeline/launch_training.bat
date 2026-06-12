@echo off
SETLOCAL EnableDelayedExpansion

REM ============================================
REM  Lyra GM - QLoRA Training Launcher
REM  Auto-resumes from latest checkpoint
REM  GPU: RX 7900 XTX (24GB VRAM)
REM  Model: Gemma 4 31B (4-bit QLoRA)
REM ============================================

SET PYTHONUTF8=1
SET BITSANDBYTES_NOWELCOME=1
SET HSA_ENABLE_SDMA=0
SET TORCH_BLAS_PREFER_HIPBLASLT=1
SET TORCHINDUCTOR_CACHE_DIR=%TEMP%\torchinductor_cache

REM === PATHS ===
SET VENV_PYTHON=D:\AI_Bundle\Gemma4 Deckard Original 31b\training_pipeline\venv_rocm\Scripts\python.exe
SET SCRIPT=%~dp0rocm_qlora_train.py
SET LOG_FILE=%TEMP%\lyra_gm_training_log.txt

IF NOT EXIST "%VENV_PYTHON%" (
    ECHO ERROR: ROCm venv Python not found at:
    ECHO   %VENV_PYTHON%
    ECHO Please edit this batch file and set VENV_PYTHON path
    PAUSE
    EXIT /B 1
)

IF NOT EXIST "%SCRIPT%" (
    ECHO ERROR: Training script not found at:
    ECHO   %SCRIPT%
    PAUSE
    EXIT /B 1
)

ECHO ============================================
ECHO  Lyra GM - QLoRA Training
ECHO ============================================
ECHO.
ECHO  Model:  Gemma 4 31B (4-bit QLoRA)
ECHO  GPU:    RX 7900 XTX (24GB)
ECHO  Config: grad_accum=1 + sdpa
ECHO  Epochs: 3
ECHO  Steps:  ~51474
ECHO  Speed:  ~17-20s per step
ECHO.
ECHO  The script auto-resumes from checkpoints.
ECHO  You can safely close this window and re-run
ECHO  this batch file to continue training.
ECHO.
ECHO  Log file: %LOG_FILE%
ECHO ============================================
ECHO.

REM === RUN TRAINING (output to log file) ===
"%VENV_PYTHON%" -u "%SCRIPT%" > "%LOG_FILE%" 2>&1

ECHO.
ECHO ============================================
ECHO  Training exited with code: %ERRORLEVEL%
ECHO ============================================
ECHO.
ECHO  Check log: %LOG_FILE%
PAUSE
