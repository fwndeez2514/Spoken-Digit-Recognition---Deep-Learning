@echo off
cd /d "%~dp0"
echo Menjalankan Live Demo Spoken Digit Recognition...
echo Browser akan terbuka otomatis di http://localhost:8501
python -m streamlit run app.py
pause
