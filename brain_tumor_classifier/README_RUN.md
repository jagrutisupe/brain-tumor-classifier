# How to Run the Brain Tumor Classifier

## Quick Start

### Option 1: Using Batch File (Windows)
Double-click `run_app.bat` or run in terminal:
```bash
run_app.bat
```

### Option 2: Using Command Line
Open terminal in VS Code (Ctrl+`) and run:

```bash
cd "c:\Users\Admin\OneDrive\Desktop\Third Year\EDAI5\brain_tumor_classifier\brain_tumor_classifier"
python -m streamlit run src/ui.py --server.port 8501
```

### Option 3: Using PowerShell
```powershell
cd "c:\Users\Admin\OneDrive\Desktop\Third Year\EDAI5\brain_tumor_classifier\brain_tumor_classifier"
python -m streamlit run src/ui.py --server.port 8501
```

## What Happens Next

1. The Streamlit server will start
2. Your browser will automatically open to `http://localhost:8501`
3. If it doesn't open automatically, manually navigate to: `http://localhost:8501`
4. Upload an MRI image to get predictions and SHAP explanations

## To Stop the Server

Press `Ctrl+C` in the terminal where Streamlit is running.

## Troubleshooting

- **Port already in use**: Change the port number:
  ```bash
  python -m streamlit run src/ui.py --server.port 8502
  ```

- **Module not found**: Install dependencies:
  ```bash
  pip install -r requirements.txt
  ```

- **Model not found**: Make sure you've trained the model first:
  ```bash
  python main.py
  ```
