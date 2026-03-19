# 🛡️ Toxic Comment Detector

> End-to-End NLP Project · Multinomial Naive Bayes · TF-IDF · Streamlit

A machine learning project that classifies any comment as **Toxic** or **Not Toxic** using TF-IDF features and a Multinomial Naive Bayes model trained on the Jigsaw Toxic Comment dataset — served through a clean Streamlit web app with real-time predictions and confidence scores.

---

## 📁 Project Structure

```
toxic_comment_detector/
├── train.py           # Full training pipeline
├── appn.py             # Streamlit web app
├── README.md          # This file
├── model.pkl          # ← generated after training
└── vectorizer.pkl     # ← generated after training
```

##  Tech Stack
- Python
- Streamlit
- Scikit-learn
- TF-IDF
- Naive Bayes

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.p

## 📦 Dataset

Download **`train.csv`** from the Jigsaw Toxic Comment Classification Challenge on Kaggle:

🔗 https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge/data



## 📜 License

Educational use only. The Jigsaw dataset is subject to [Kaggle's competition rules](https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge/rules).
