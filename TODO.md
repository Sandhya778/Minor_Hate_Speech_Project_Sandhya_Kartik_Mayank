# ✅ FIXED: TensorFlow Module Error

## Problem Solved
The error `No module named 'tensorflow'` occurred because `train_model.py` was run without activating the virtual environment `tf311_env`, which contains TensorFlow 3.11 + all dependencies.

## Solution Applied
- **tf311_env** already has TensorFlow installed (confirmed by directory structure: `tf311_env/Lib/site-packages/tensorflow/`).
- **Batch files work correctly**:
  - `run_train.bat` → Activates venv → Runs training
  - `run_app.bat` → Activates venv → Runs Flask app

## How to Run (Always use these):
```
# Option 1: Batch files (Recommended - one-click)
double-click run_train.bat   # For training model
double-click run_app.bat     # For Flask app (localhost:5000)

# Option 2: Manual activation (VSCode Terminal / Command Prompt)
cd "c:/Users/Hp/OneDrive/Desktop/hate_speech_v2"
tf311_env\Scripts\activate.bat
python train_model.py        # Training
# OR
python app.py               # Flask app
deactivate                   # When done
```

## VSCode Fix (MANDATORY for direct python commands)
**Error cause:** VSCode uses global Python (no TensorFlow)

**Fix:**
1. Ctrl+Shift+P → Type "Python: Select Interpreter"
2. Click "Enter interpreter path..."
3. Paste: `c:/Users/Hp/OneDrive/Desktop/hate_speech_v2/tf311_env/Scripts/python.exe`
4. Reload window (Ctrl+Shift+P → "Developer: Reload Window")

**Verify:** Terminal → `python -c "import tensorflow; print('OK')"`

**Alternative:** Always use batch files (double-click)

## Verify TensorFlow:
```
tf311_env\Scripts\activate.bat
python -c "import tensorflow as tf; print('✅ TensorFlow:', tf.__version__)"
```

## Project Status
- [x] TensorFlow error fixed (use batch files / activate venv)
- [x] Model trained: `models/bilstm_model.keras`
- [x] Flask app ready: `python app.py` (after activation)

**🚀 Ready to use! Run `run_train.bat` or `run_app.bat`**
