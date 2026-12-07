"""Download the real UCI SMS Spam Collection (about 5,500 labelled messages).

Usage (run from the project root):
    python data/download_uci.py
    python train.py --data data/SMSSpamCollection
"""
import io
import urllib.request
import zipfile

URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip"

if __name__ == "__main__":
    print("Downloading dataset...")
    with urllib.request.urlopen(URL, timeout=60) as resp:
        data = resp.read()
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        zf.extract("SMSSpamCollection", "data")
    print("Saved to data/SMSSpamCollection")
