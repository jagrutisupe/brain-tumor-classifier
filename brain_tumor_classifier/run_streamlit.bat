@echo off
cd /d "%~dp0"
echo Starting Streamlit server...
python -m streamlit run src/ui.py --server.port 8501
pause
