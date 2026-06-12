@echo off
SETLOCAL
SET LOG_FILE=%TEMP%\lyra_gm_training_log.txt

ECHO ============================================
ECHO  Lyra GM - Training Status
ECHO ============================================
ECHO.

IF NOT EXIST "%LOG_FILE%" (
    ECHO No log file found. Training has not been started yet.
    ECHO Run launch_training.bat to start training.
    PAUSE
    EXIT /B 0
)

REM === Show last 5 training steps ===
ECHO Recent training progress:
ECHO --------------------------------------------
FindStr /C:"/" "%LOG_FILE%" | FindStr /C:"51474" | More +0

ECHO.
ECHO ============================================
ECHO.
PAUSE
