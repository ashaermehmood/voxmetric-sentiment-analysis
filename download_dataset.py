"""
Download and prepare 3-Class Customer Feedback Sentiment Dataset (US Airline & Service Sentiment).
Classes: 0 = Negative, 1 = Neutral, 2 = Positive
"""
import os
import re
import csv
import random
import urllib.request
import zipfile

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
WEB_DOWNLOADS_DIR = os.path.join(BASE_DIR, "web", "public", "downloads")
os.makedirs(DATASET_DIR, exist_ok=True)
os.makedirs(WEB_DOWNLOADS_DIR, exist_ok=True)

DATA_URL = "https://huggingface.co/datasets/osanseviero/twitter-airline-sentiment/resolve/main/Tweets.csv"
HEADERS = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"}

LABEL_MAP = {"negative": 0, "neutral": 1, "positive": 2}
LABEL_NAMES = {0: "Negative", 1: "Neutral", 2: "Positive"}


def clean_text(text):
    text = text.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"@\w+", "@airline", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def save_csv(filepath, rows):
    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["text", "label", "label_name"])
        for text, lbl in rows:
            writer.writerow([text, lbl, LABEL_NAMES[lbl]])


def main():
    print("=" * 60)
    print("DOWNLOADING & PREPARING CUSTOMER SENTIMENT DATASET")
    print("=" * 60)

    raw_csv = os.path.join(DATASET_DIR, "raw_tweets.csv")
    req = urllib.request.Request(DATA_URL, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=30) as r, open(raw_csv, "wb") as f:
        f.write(r.read())
    print(f"Downloaded raw dataset to {raw_csv}")

    samples = []
    with open(raw_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            sent = row.get("airline_sentiment", "").strip().lower()
            text = clean_text(row.get("text", ""))
            if sent in LABEL_MAP and len(text) > 5:
                samples.append((text, LABEL_MAP[sent]))

    random.seed(42)
    random.shuffle(samples)

    n = len(samples)
    n_train = int(n * 0.80)
    n_val = int(n * 0.10)

    train_rows = samples[:n_train]
    val_rows = samples[n_train:n_train + n_val]
    test_rows = samples[n_train + n_val:]

    save_csv(os.path.join(DATASET_DIR, "train.csv"), train_rows)
    save_csv(os.path.join(DATASET_DIR, "val.csv"), val_rows)
    save_csv(os.path.join(DATASET_DIR, "test.csv"), test_rows)
    save_csv(os.path.join(DATASET_DIR, "sentiment_dataset.csv"), samples)

    dist = {0: 0, 1: 0, 2: 0}
    for _, l in samples:
        dist[l] += 1

    print(f"Total Curated Samples: {n:,}")
    print(f"  Negative (0): {dist[0]:,}")
    print(f"  Neutral  (1): {dist[1]:,}")
    print(f"  Positive (2): {dist[2]:,}")
    print(f"Splits -> Train: {len(train_rows):,} | Val: {len(val_rows):,} | Test: {len(test_rows):,}")

    zip_path = os.path.join(WEB_DOWNLOADS_DIR, "voxmetric_dataset.zip")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname in ["train.csv", "val.csv", "test.csv", "sentiment_dataset.csv"]:
            zf.write(os.path.join(DATASET_DIR, fname), arcname=fname)

    sz_mb = os.path.getsize(zip_path) / (1024 * 1024)
    print(f"Packaged dataset archive: {zip_path} ({sz_mb:.2f} MB)")


if __name__ == "__main__":
    main()
