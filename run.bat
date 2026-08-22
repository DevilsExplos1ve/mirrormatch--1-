@echo off
REM Mirror Match - Windows launcher.
REM Creates a virtual environment on first run, installs the dependencies
REM and starts the game.  Double-click this file or run it from cmd.

cd /d "%~dp0"

if not exist ".venv" (
    echo Creating virtual environment...
    python -m venv .venv
    call .venv\Scripts\activate
    echo Installing dependencies...
    python -m pip install --upgrade pip
    python -m pip install -r requirements.txt
) else (
    call .venv\Scripts\activate
)

python main.py %*
pause
