@echo off
cd /d "%~dp0"
set PYTHONUTF8=1
rem hits / blocks / faceoffs review app
start "" /b powershell -NoProfile -Command "Start-Sleep 6; Start-Process 'http://localhost:8690'"
".venv\Scripts\python.exe" -m streamlit run review_hbf.py --server.port 8690 --server.headless true
