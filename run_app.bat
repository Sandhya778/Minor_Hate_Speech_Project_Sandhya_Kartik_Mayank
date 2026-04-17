@echo off
cd /d "c:/Users/Hp/OneDrive/Desktop/hate_speech_v2"
call tf311_env\Scripts\activate.bat
if %errorlevel% neq 0 (
  echo Venv activation failed. Using global Python.
)
set "PATH=%PATH%;C:\Program Files\Tesseract-OCR"
python app.py
pause
