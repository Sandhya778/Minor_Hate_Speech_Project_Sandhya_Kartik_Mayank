"""
train_model.py — Improved BiLSTM + Adam Hate Speech Classifier
6 Categories: religion, age, gender, ethnicity, not_cyberbullying, other_cyberbullying

VS Code mein chalane ka tarika:
  1. pip install -r requirements.txt
  2. python train_model.py
  3. python app.py   →  http://localhost:5000
"""

import pandas as pd
import numpy as np
import pickle
import os
import re
import nltk
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Embedding, Bidirectional, LSTM, Dense,
    Dropout, SpatialDropout1D, GlobalAveragePooling1D,
    GlobalMaxPooling1D, Concatenate, BatchNormalization
)
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam

nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)
from nltk.corpus import stopwords

# ─── CONFIG ───────────────────────────────────────────────────────────────────
CSV_PATH   = "cyberbullying_tweets__1_.csv"
MAX_WORDS  = 25000       # vocab size (bada = better coverage)
MAX_LEN    = 120         # sequence length
EMBED_DIM  = 128
LSTM_UNITS = 128
BATCH_SIZE = 64
EPOCHS     = 5           # reduced for faster training
MODEL_DIR  = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

# 6 Category Labels (human-readable)
CATEGORY_INFO = {
    "age":                {"emoji": "👴", "color": "#FF6B6B", "desc": "Age-based bullying"},
    "ethnicity":          {"emoji": "🌍", "color": "#4ECDC4", "desc": "Ethnicity/race-based hate"},
    "gender":             {"emoji": "⚧",  "color": "#45B7D1", "desc": "Gender-based harassment"},
    "not_cyberbullying":  {"emoji": "✅", "color": "#96CEB4", "desc": "Safe / Not harmful"},
    "other_cyberbullying":{"emoji": "⚠️", "color": "#FFEAA7", "desc": "General cyberbullying"},
    "religion":           {"emoji": "🕌", "color": "#DDA0DD", "desc": "Religion-based hate speech"},
}

# ─── TEXT CLEANING ────────────────────────────────────────────────────────────
stop_words = set(stopwords.words('english'))
# Hateful words rakhein — stopwords se bahar
keep_words = {"not", "no", "never", "hate", "kill", "die", "stupid", "ugly", "dumb", "worst"}
stop_words -= keep_words

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)      # URLs
    text = re.sub(r'@\w+', '', text)                          # @mentions
    text = re.sub(r'#(\w+)', r'\1', text)                     # #hashtags → words
    text = re.sub(r'(.)\1{2,}', r'\1\1', text)               # looooong → loo
    text = re.sub(r'[^a-z\s!?]', ' ', text)                  # punctuation (! ? rakhein)
    text = re.sub(r'\s+', ' ', text).strip()
    tokens = text.split()
    tokens = [w for w in tokens if w not in stop_words and len(w) > 1]
    return ' '.join(tokens)

# ─── LOAD DATA ────────────────────────────────────────────────────────────────
def load_data():
    print("📂 Dataset load ho raha hai...")
    df = pd.read_csv(CSV_PATH)
    df.dropna(inplace=True)
    df = df[df['tweet_text'].str.strip() != '']
    df['clean_text'] = df['tweet_text'].apply(clean_text)
    df = df[df['clean_text'].str.len() > 0]

    le = LabelEncoder()
    df['label'] = le.fit_transform(df['cyberbullying_type'])

    print(f"\n✅ Total samples: {len(df)}")
    print(f"📊 6 Categories:")
    for cat, cnt in df['cyberbullying_type'].value_counts().items():
        info = CATEGORY_INFO.get(cat, {"emoji": "📌"})
        print(f"   {info['emoji']}  {cat:<25} → {cnt} samples")

    with open(f"{MODEL_DIR}/label_encoder.pkl", "wb") as f:
        pickle.dump(le, f)
    with open(f"{MODEL_DIR}/category_info.pkl", "wb") as f:
        pickle.dump(CATEGORY_INFO, f)

    return df, le

# ─── TOKENIZE ─────────────────────────────────────────────────────────────────
def tokenize_data(df):
    print("\n🔤 Tokenization ho rahi hai...")
    tokenizer = Tokenizer(num_words=MAX_WORDS, oov_token="<OOV>", char_level=False)
    tokenizer.fit_on_texts(df['clean_text'])

    sequences = tokenizer.texts_to_sequences(df['clean_text'])
    padded    = pad_sequences(sequences, maxlen=MAX_LEN, padding='post', truncating='post')

    with open(f"{MODEL_DIR}/tokenizer.pkl", "wb") as f:
        pickle.dump(tokenizer, f)

    print(f"✅ Vocabulary: {len(tokenizer.word_index)} unique words")
    return padded, tokenizer

# ─── IMPROVED BiLSTM MODEL ────────────────────────────────────────────────────
def build_bilstm_model(num_classes):
    """
    Architecture:
      Embedding → SpatialDropout
      → BiLSTM(128, return_seq=True)
      → BiLSTM(64, return_seq=True)
      → GlobalAvgPool + GlobalMaxPool  (concat = richer features)
      → BatchNorm → Dense(128) → Dropout → Dense(64) → Softmax
    Adam optimizer with learning rate scheduling
    """
    inp = Input(shape=(MAX_LEN,))
    x   = Embedding(MAX_WORDS, EMBED_DIM, input_length=MAX_LEN)(inp)
    x   = SpatialDropout1D(0.3)(x)

    # First BiLSTM
    x   = Bidirectional(LSTM(LSTM_UNITS, return_sequences=True,
                              dropout=0.25, recurrent_dropout=0.15))(x)
    # Second BiLSTM
    x   = Bidirectional(LSTM(64, return_sequences=True,
                              dropout=0.25, recurrent_dropout=0.15))(x)

    # Dual Pooling — average + max concatenated (better than single)
    avg_pool = GlobalAveragePooling1D()(x)
    max_pool = GlobalMaxPooling1D()(x)
    x        = Concatenate()([avg_pool, max_pool])

    # Dense head
    x = BatchNormalization()(x)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.4)(x)
    x = Dense(64, activation='relu')(x)
    x = Dropout(0.3)(x)
    out = Dense(num_classes, activation='softmax')(x)

    model = Model(inputs=inp, outputs=out)

    # Adam with tuned learning rate
    optimizer = Adam(learning_rate=1e-3, beta_1=0.9, beta_2=0.999, clipnorm=1.0)
    model.compile(
        optimizer=optimizer,
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    model.summary()
    return model

# ─── CLASS WEIGHTS (imbalance handle karo) ────────────────────────────────────
def compute_class_weights(y, num_classes):
    from sklearn.utils.class_weight import compute_class_weight
    weights = compute_class_weight('balanced', classes=np.arange(num_classes), y=y)
    return dict(enumerate(weights))

# ─── PLOT & REPORT ────────────────────────────────────────────────────────────
def save_plots(history, y_test, y_pred, le):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Accuracy curve
    axes[0].plot(history.history['accuracy'],    label='Train Acc',  color='#4ECDC4', linewidth=2)
    axes[0].plot(history.history['val_accuracy'], label='Val Acc',   color='#FF6B6B', linewidth=2)
    axes[0].set_title('Training vs Validation Accuracy', fontsize=13)
    axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Accuracy')
    axes[0].legend(); axes[0].grid(alpha=0.3)

    # Loss curve
    axes[1].plot(history.history['loss'],    label='Train Loss', color='#4ECDC4', linewidth=2)
    axes[1].plot(history.history['val_loss'], label='Val Loss',  color='#FF6B6B', linewidth=2)
    axes[1].set_title('Training vs Validation Loss', fontsize=13)
    axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('Loss')
    axes[1].legend(); axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{MODEL_DIR}/training_curves.png", dpi=150)
    plt.close()
    print("📊 Training curves saved: models/training_curves.png")

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(9, 7))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=le.classes_, yticklabels=le.classes_)
    plt.title('Confusion Matrix — 6 Categories', fontsize=13)
    plt.ylabel('Actual'); plt.xlabel('Predicted')
    plt.xticks(rotation=30, ha='right')
    plt.tight_layout()
    plt.savefig(f"{MODEL_DIR}/confusion_matrix.png", dpi=150)
    plt.close()
    print("📊 Confusion matrix saved: models/confusion_matrix.png")

# ─── MAIN TRAIN ───────────────────────────────────────────────────────────────
def train():
    df, le = load_data()
    X, tokenizer = tokenize_data(df)
    y = df['label'].values
    num_classes = len(le.classes_)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\n🚀 Train: {len(X_train)} | Test: {len(X_test)}")

    model = build_bilstm_model(num_classes)
    class_weights = compute_class_weights(y_train, num_classes)
    print(f"\n⚖️  Class weights: {class_weights}")

    callbacks = [
        EarlyStopping(monitor='val_accuracy', patience=4,
                      restore_best_weights=True, verbose=1),
        ModelCheckpoint(f"{MODEL_DIR}/bilstm_best.keras",
                        monitor='val_accuracy', save_best_only=True, verbose=0),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5,
                          patience=2, min_lr=1e-6, verbose=1)
    ]

    print("\n🧠 Training shuru...\n")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1
    )

    # Evaluate
    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)

    print(f"\n{'='*55}")
    print(f"✅ Test Accuracy : {acc*100:.2f}%")
    print(f"✅ Test Loss     : {loss:.4f}")
    print(f"{'='*55}")
    print("\n📋 Per-Category Report:")
    print(classification_report(y_test, y_pred, target_names=le.classes_))

    # Save model
    model.save(f"{MODEL_DIR}/bilstm_model.keras")
    print(f"\n💾 Model saved → {MODEL_DIR}/bilstm_model.keras")

    # Save plots
    try:
        save_plots(history, y_test, y_pred, le)
    except Exception as e:
        print(f"⚠️  Plot save nahi hua: {e}")

    return model, history

if __name__ == "__main__":
    print("=" * 55)
    print("  BiLSTM Hate Speech Classifier — 6 Categories")
    print("  Adam Optimizer | Dual Pooling | Class Weights")
    print("=" * 55 + "\n")
    train()
    print("\n✅ Training complete! Ab chalao: python app.py")
