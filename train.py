import os
import re
import pickle
import argparse
import numpy as np
import pandas as pd
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
)
nltk.download("stopwords", quiet=True)
STOP_WORDS = set(stopwords.words("english"))
def clean_text(text: str) -> str:
    text = str(text).lower()                                
    text = re.sub(r"http\S+|www\S+", "", text)             
    text = re.sub(r"[^a-z\s]", " ", text)                  
    text = re.sub(r"\s+", " ", text).strip()               
    tokens = text.split()
    tokens = [t for t in tokens if t not in STOP_WORDS]
    return " ".join(tokens)
def load_data(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    tox_cols = [c for c in df.columns if c not in ("id", "comment_text")]
    if not tox_cols:
        raise ValueError(
            "No toxicity label columns found. "
            "Expected columns like 'toxic', 'obscene', etc."
        )
    df["label"] = df[tox_cols].max(axis=1).astype(int)
    print(f"\n📂 Dataset loaded: {len(df):,} rows")
    print(f"   Toxic    : {df['label'].sum():,}  ({df['label'].mean()*100:.1f}%)")
    print(f"   Non-toxic: {(df['label'] == 0).sum():,}  ({(1-df['label'].mean())*100:.1f}%)")

    return df[["comment_text", "label"]]
def build_vectorizer(max_features: int = 20000) -> TfidfVectorizer:
    return TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 3),  
        sublinear_tf=True,    
    )
def evaluate(model, X_test, y_test) -> None:
    """Prints accuracy, confusion matrix, and classification report."""
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    cm  = confusion_matrix(y_test, y_pred)
    cr  = classification_report(y_test, y_pred, target_names=["Non-Toxic", "Toxic"])

    print("\n" + "=" * 55)
    print("📊  MODEL EVALUATION")
    print("=" * 55)
    print(f"\n✅  Accuracy : {acc * 100:.2f}%\n")

    print("🔢  Confusion Matrix:")
    print(f"         Pred Non-Toxic  Pred Toxic")
    print(f"  Non-Toxic    {cm[0][0]:>8}    {cm[0][1]:>8}")
    print(f"  Toxic        {cm[1][0]:>8}    {cm[1][1]:>8}")
    print("\n📋  Classification Report:")
    print(cr)
    print("=" * 55)
def predict_comment(
    text: str,
    model: MultinomialNB,
    vectorizer: TfidfVectorizer,
) -> dict:
    cleaned  = clean_text(text)
    features = vectorizer.transform([cleaned])
    pred     = model.predict(features)[0]
    proba    = model.predict_proba(features)[0]
    confidence = proba[pred] * 100  
    return {
        "label"     : "Toxic" if pred == 1 else "Not Toxic",
        "toxic"     : bool(pred),
        "confidence": round(confidence, 2),
    }
MODEL_PATH     = "model.pkl"
VECTORIZER_PATH = "vectorizer.pkl"
def save_artifacts(model, vectorizer) -> None:
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)
    with open(VECTORIZER_PATH, "wb") as f:
        pickle.dump(vectorizer, f)
    print(f"\n💾  Model saved     → {MODEL_PATH}")
    print(f"💾  Vectorizer saved → {VECTORIZER_PATH}")
def load_artifacts():
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    with open(VECTORIZER_PATH, "rb") as f:
        vectorizer = pickle.load(f)
    return model, vectorizer
def train(csv_path: str, max_features: int = 5000, test_size: float = 0.2) -> None:
    print("\n🚀  Starting Toxic Comment Detection Training Pipeline")
    print("=" * 55)
    df = load_data(csv_path)
    print("\n🧹  Cleaning text (this may take a moment)…")
    df["clean_text"] = df["comment_text"].apply(clean_text)
    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_text"],
        df["label"],
        test_size=test_size,
        random_state=42,
        stratify=df["label"],
    )
    print(f"\n✂️   Train size: {len(X_train):,} | Test size: {len(X_test):,}")
    print(f"\n🔤  Fitting TF-IDF vectorizer (max_features={max_features})…")
    vectorizer = build_vectorizer(max_features)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf  = vectorizer.transform(X_test)
    print("\n🤖  Training Multinomial Naive Bayes…")
    model = MultinomialNB(alpha=0.1)  
    model.fit(X_train_tfidf, y_train)
    print("    Training complete!")
    evaluate(model, X_test_tfidf, y_test)
    samples = [
        "You are an idiot and I hate you!",
        "Thank you for sharing this helpful article.",
    ]
    print("\n🔍  Quick Prediction Sanity Check:")
    for s in samples:
        result = predict_comment(s, model, vectorizer)
        print(f"   '{s[:55]}…'")
        print(f"   → {result['label']}  (confidence: {result['confidence']}%)\n")
    save_artifacts(model, vectorizer)
    print("\n🎉  Pipeline complete! Run `streamlit run app.py` to launch the app.\n")
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the Toxic Comment Detector")
    parser.add_argument(
        "--data",
        type=str,
        required=True,
        help="Path to the Jigsaw CSV file (e.g. data/train.csv)",
    )
    parser.add_argument(
        "--features",
        type=int,
        default=5000,
        help="Maximum TF-IDF features (default: 5000)",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction of data for testing (default: 0.2)",
    )
    args = parser.parse_args()
    train(
        csv_path    = args.data,
        max_features = args.features,
        test_size   = args.test_size,
    )
