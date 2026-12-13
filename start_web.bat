@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo Starting PatchTST Anomaly Lab ...
python -m patchtst_anomaly web
pause
