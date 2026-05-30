@echo off
cd /d "%~dp0"
echo Starting Streamlit Brain Tumor Classifier...
echo.
echo The app will open in your browser at http://localhost:8501
echo Press Ctrl+C to stop the server
echo.
python -m streamlit run src/ui.py --server.port 8501
