@echo off
rem Double-click to start the presentation demo. It opens in your browser.
cd /d "%~dp0.."
demo\.venv\Scripts\python.exe demo\app.py
pause
