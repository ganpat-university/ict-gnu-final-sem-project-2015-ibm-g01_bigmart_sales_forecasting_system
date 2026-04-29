@echo off
setlocal enabledelayedexpansion
title BigMart Analytics - Full Setup

echo.
echo ================================================================
echo   BigMart Sales Intelligence Platform - Full Setup
echo ================================================================
echo.

set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"

set "ML_DIR=%ROOT%\ml"
set "BACKEND_DIR=%ROOT%\backend"

echo Root    : %ROOT%
echo ML dir  : %ML_DIR%
echo Backend : %BACKEND_DIR%
echo.

python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python not found. Install from https://www.python.org/downloads/
    pause & exit /b 1
)
echo [OK] Python found:
python --version
echo.

echo ================================================================
echo  STEP 1 of 5  Install Python packages
echo ================================================================
pip install django==4.2.9 djangorestframework==3.14.0 django-cors-headers==4.3.1 pandas scikit-learn numpy matplotlib seaborn pillow
echo.

echo ================================================================
echo  STEP 2 of 5  Train ML Models  (takes 2-5 minutes)
echo ================================================================
if not exist "%ML_DIR%\DataSet.csv" (
    echo [ERROR] DataSet.csv not found in ml\ folder.
    pause & exit /b 1
)
if exist "%ML_DIR%\saved_models\metadata.json" (
    echo [SKIP] Models already trained. Delete ml\saved_models to retrain.
) else (
    python "%ML_DIR%\train_models.py"
    if errorlevel 1 (
        echo [ERROR] Training failed.
        pause & exit /b 1
    )
    echo [OK] Models trained successfully.
)
echo.

echo ================================================================
echo  STEP 3 of 5  Setup Django database
echo ================================================================
if not exist "%BACKEND_DIR%\static" mkdir "%BACKEND_DIR%\static"
cd /d "%BACKEND_DIR%"
python manage.py migrate
if errorlevel 1 (
    echo [ERROR] Migration failed.
    pause & exit /b 1
)
echo [OK] Database tables created.
echo.

echo ================================================================
echo  STEP 4 of 5  Create admin account
echo ================================================================
python create_admin.py
echo.

echo ================================================================
echo  STEP 5 of 5  Load BigMart dataset into SQLite
echo ================================================================
python load_data.py "%ML_DIR%"
echo.

echo ================================================================
echo   SETUP COMPLETE - Starting server now...
echo ================================================================
echo.
echo   Open browser: http://127.0.0.1:8000
echo   Admin login : admin / admin123
echo   Or register : http://127.0.0.1:8000/register/
echo.
echo   Press CTRL+C to stop the server
echo ================================================================
echo.
python manage.py runserver
pause