@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\activate.bat" (
    echo [ERROR] Khong tim thay .venv. Vui long tao moi truong ao truoc.
    pause
    exit /b 1
)
call ".venv\Scripts\activate.bat"
echo ============================================================
echo  Intelligent Recruitment CV-JD Matching Web App
echo  Mo trinh duyet tai: http://localhost:8000
echo ============================================================
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
