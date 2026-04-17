# 🛡️ Hate Speech Detection — 6 Categories
**BiLSTM + Adam Optimizer | VS Code Ready**

## 📋 6 Categories
| # | Category | Description |
|---|----------|-------------|
| 1 | 👴 Age | Age-based cyberbullying |
| 2 | 🌍 Ethnicity | Race/ethnicity hate speech |
| 3 | ⚧ Gender | Gender-based harassment |
| 4 | ✅ Not Cyberbullying | Safe / harmless content |
| 5 | ⚠️ Other Cyberbullying | General bullying |
| 6 | 🕌 Religion | Religion-based hate speech |

---

## 🚀 VS Code Mein Chalane Ka Tarika

### Step 1 — Project Folder Open Karein
```
File → Open Folder → hate_speech_v2 select karein
```

### Step 2 — Terminal Open Karein
```
Ctrl + ` (backtick)
```

### Step 3 — Environment Setup (Auto)
```
Double-click run_app.bat  (installs TF 2.17 + deps)
```

### Step 4 — App Ready (Pre-trained Model)
```
Model already trained! Skip training.
```
> ⏱️ Training ~10-15 minutes lagti hai (CPU pe)
> GPU hai toh 3-4 minutes mein ho jaata hai

### Step 5 — App Chalao
```bash
python app.py
```

### Step 6 — Browser Mein Kholo
```
http://localhost:5000
```

---

## 📁 Project Structure
```
hate_speech_v2/
├── train_model.py          ← Model training script
├── app.py                  ← Flask web server
├── requirements.txt        ← All dependencies
├── cyberbullying_tweets__1_.csv  ← Dataset (47K tweets)
├── models/                 ← Saved models (after training)
│   ├── bilstm_model.keras
│   ├── bilstm_best.keras
│   ├── tokenizer.pkl
│   ├── label_encoder.pkl
│   ├── training_curves.png
│   └── confusion_matrix.png
├── utils/
│   └── predictor.py        ← Prediction logic
└── templates/
    ├── index.html
    ├── text_analysis.html
    └── media_analysis.html
```

---

## 🧠 Model Architecture
```
Input → Embedding(25000, 128)
      → SpatialDropout(0.3)
      → BiLSTM(128, return_seq=True)   ← Forward + Backward
      → BiLSTM(64, return_seq=True)
      → GlobalAvgPool + GlobalMaxPool  ← Concatenated (richer features)
      → BatchNorm → Dense(128) → Dropout(0.4)
      → Dense(64) → Dropout(0.3)
      → Softmax(6)                     ← 6-class output
```

**Optimizer:** Adam (lr=0.001, clipnorm=1.0)  
**Loss:** Sparse Categorical Crossentropy  
**Class Weights:** Balanced (handles imbalance)  
**Callbacks:** EarlyStopping + ReduceLROnPlateau  

---

## 📊 Expected Accuracy
- Overall: **~88-92%**
- Per category varies — see `models/confusion_matrix.png` after training

---

## ❓ Troubleshooting

**Model nahi mila error:**
```bash
python train_model.py   # Pehle training karo
```

**Port already in use:**
```bash
python app.py  # app.py mein port=5001 kar do
```

**Tesseract not found (image OCR):**
**Windows (Recommended - Winget):**
```cmd
winget install Tesseract-OCR.Tesseract
```
Then restart your terminal/VSCode. Verify:
```cmd
where tesseract
```
Expected: `C:\Program Files\Tesseract-OCR\tesseract.exe`

**Alternative - Chocolatey:**
```cmd
choco install tesseract
```

**Manual Download:**
1. Download from https://github.com/UB-Mannheim/tesseract/wiki
2. Install to `C:\Program Files\Tesseract-OCR\`
3. Add `C:\Program Files\Tesseract-OCR\` to system PATH
4. Restart terminal

**Linux:** `sudo apt install tesseract-ocr`
**Mac:** `brew install tesseract`

**Test OCR:**
```cmd
tesseract --version
echo "Test" | tesseract stdin test -l eng --psm 6 && type test.txt
```

