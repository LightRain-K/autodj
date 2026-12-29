@echo off
chcp 65001 >nul
cd /d "%~dp0"

set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" (
  echo Не найден Python из .venv. Сначала установи зависимости.
  pause
  exit /b 1
)

set "DB=%~dp0library.db"
if not exist "%DB%" if exist "D:\library.db" set "DB=D:\library.db"

echo База: %DB%
"%PY%" -X utf8 -m autodj app --db "%DB%"
if errorlevel 1 pause
