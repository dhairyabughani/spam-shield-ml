# SpamShield: Spam Message Detector (NLP + ML + Flask)

An end-to-end machine learning project: it cleans text, converts it to TF-IDF features, **compares three
classifiers with cross-validation**, saves the best one, and serves it through a **web UI and a REST API**.

## Features
- TF-IDF (unigrams and bigrams) text features with scikit-learn `Pipeline`
- Model comparison: Naive Bayes, Logistic Regression, calibrated Linear SVM (5-fold stratified CV, F1 score)
- Reports accuracy, precision, recall, F1 and confusion matrix (saved to `model/metrics.json`)
- Flask web page and `POST /api/predict` JSON endpoint returning label and spam probability
- Automated tests with pytest

## Tech Stack
Python, scikit-learn, Flask, joblib, pytest

## Project Structure
```
spam-shield-ml/
├── spamshield/        # data loading, pipeline, training, inference
├── app.py             # Flask app (web UI + API)
├── train.py           # CLI to train and compare models
├── templates/         # HTML template
├── data/              # demo dataset + UCI download script
├── tests/             # pytest tests
└── requirements.txt
```

## Setup
```bash
git clone https://github.com/dhairyabughani/spam-shield-ml.git
cd spam-shield-ml
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Train
Quick start with the bundled **synthetic demo data** (only to check that everything runs):
```bash
python train.py
```
For real results, download the UCI SMS Spam Collection and train on it:
```bash
python data/download_uci.py
python train.py --data data/SMSSpamCollection
```
Note: metrics on the synthetic demo data are not meaningful. Quote only metrics from the real dataset.

## Results
Trained on the UCI SMS Spam Collection (5,572 messages). 80/20 stratified train-test split;
model selection by 5-fold cross-validation F1 on the training part.

| Model | CV F1 | Accuracy | Precision | Recall | F1 |
|-------|-------|----------|-----------|--------|----|
| Naive Bayes | 0.8191 | 0.9623 | 1.0000 | 0.7181 | 0.8359 |
| Logistic Regression | 0.9251 | 0.9776 | 0.9026 | 0.9329 | 0.9175 |
| **Linear SVM (calibrated)** | **0.9327** | **0.9785** | **0.9032** | **0.9396** | **0.9211** |

The calibrated Linear SVM was selected as the best model. The final saved model is retrained on all data.
Naive Bayes never flags a normal message as spam (precision 1.0) but misses many spam messages (recall 0.72),
which is a useful trade-off to know about.

## Run the app
```bash
python app.py
```
Open http://127.0.0.1:5000, or call the API:
```bash
curl -X POST http://127.0.0.1:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "Congratulations! You won a free prize, call now"}'
# {"label": "spam", "spam_probability": 0.97}
```

## Tests
```bash
pytest
```

## Future Improvements
- Add a Hindi / Hinglish dataset
- Try word embeddings or a small transformer model
- Dockerize and deploy (Render / Railway)
