"""
Train GRU (Baseline) and Attention-BiLSTM (Champion) on 3-Class Sentiment Dataset,
Evaluate 3-Class & Binary Polarity Metrics, and Export ONNX Models for In-Browser WASM.
"""
import os
import re
import csv
import json
import time
import copy
import shutil
from collections import Counter

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import numpy as np

from model_defs import GRUNetwork, AttentionBiLSTM

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
MODELS_DIR = os.path.join(BASE_DIR, "models")
WEB_MODELS_DIR = os.path.join(BASE_DIR, "web", "public", "models")
WEB_DOWNLOADS_DIR = os.path.join(BASE_DIR, "web", "public", "downloads")

for d in [MODELS_DIR, WEB_MODELS_DIR, WEB_DOWNLOADS_DIR]:
    os.makedirs(d, exist_ok=True)

MAX_VOCAB_SIZE = 12000
MAX_SEQ_LEN = 64
BATCH_SIZE = 64
NUM_CLASSES = 3
CLASSES = ["Negative", "Neutral", "Positive"]


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def tokenize(text):
    return re.findall(r"\b\w+\b|[!?.]", text.lower())


def build_vocab(csv_path, max_size=MAX_VOCAB_SIZE):
    word_counts = Counter()
    with open(csv_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            word_counts.update(tokenize(row["text"]))
    vocab = {"<PAD>": 0, "<UNK>": 1}
    for word, _ in word_counts.most_common(max_size - 2):
        vocab[word] = len(vocab)
    print(f"Vocabulary built: {len(vocab):,} tokens")
    return vocab


class SentimentDataset(Dataset):
    def __init__(self, csv_path, vocab, max_len=MAX_SEQ_LEN):
        self.samples = []
        with open(csv_path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                self.samples.append((row["text"], int(row["label"])))
        self.vocab = vocab
        self.max_len = max_len

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        text, label = self.samples[idx]
        tokens = tokenize(text)
        ids = [self.vocab.get(t, 1) for t in tokens][:self.max_len]
        if len(ids) < self.max_len:
            ids += [0] * (self.max_len - len(ids))
        return torch.tensor(ids, dtype=torch.long), torch.tensor(label, dtype=torch.long)


def train_model(model, train_loader, val_loader, criterion, optimizer, scheduler, num_epochs, device, name):
    print(f"\nTraining {name} on {device} for {num_epochs} epochs...")
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_acc = 0.0
    best_weights = copy.deepcopy(model.state_dict())

    for epoch in range(1, num_epochs + 1):
        t0 = time.time()
        model.train()
        tr_loss, tr_correct, tr_total = 0.0, 0, 0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            out = model(inputs)
            loss = criterion(out, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tr_loss += loss.item() * inputs.size(0)
            tr_correct += (out.argmax(1) == labels).sum().item()
            tr_total += inputs.size(0)

        if scheduler:
            scheduler.step()

        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                out = model(inputs)
                loss = criterion(out, labels)
                val_loss += loss.item() * inputs.size(0)
                val_correct += (out.argmax(1) == labels).sum().item()
                val_total += inputs.size(0)

        tr_acc = tr_correct / tr_total
        val_acc = val_correct / val_total
        history["train_loss"].append(tr_loss / tr_total)
        history["val_loss"].append(val_loss / val_total)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(val_acc)

        if val_acc >= best_acc:
            best_acc = val_acc
            best_weights = copy.deepcopy(model.state_dict())

        print(f"  Epoch {epoch:02d}/{num_epochs} | Train Acc: {tr_acc*100:.2f}% | Val Acc: {val_acc*100:.2f}% | Val Loss: {val_loss/val_total:.4f} ({time.time()-t0:.1f}s)")

    model.load_state_dict(best_weights)
    return model, history, best_acc


def evaluate_model(model, loader, device):
    model.eval()
    all_preds, all_labels, all_logits = [], [], []
    with torch.no_grad():
        for inputs, labels in loader:
            out = model(inputs.to(device)).cpu()
            all_logits.append(out)
            all_preds.extend(out.argmax(1).tolist())
            all_labels.extend(labels.tolist())

    report = classification_report(all_labels, all_preds, target_names=CLASSES, output_dict=True, zero_division=0)
    cm = confusion_matrix(all_labels, all_preds).tolist()

    # Polarity accuracy (Negative vs Positive among polar samples)
    logits_t = torch.cat(all_logits, dim=0)
    labels_np = np.array(all_labels)
    polar_mask = (labels_np == 0) | (labels_np == 2)
    polar_logits = logits_t[polar_mask]
    # Compare logit[0] (Negative) vs logit[2] (Positive)
    polar_preds = np.where(polar_logits[:, 2].numpy() >= polar_logits[:, 0].numpy(), 2, 0)
    polar_acc = float(accuracy_score(labels_np[polar_mask], polar_preds))

    return report, cm, polar_acc


def export_onnx(model, out_path):
    model_cpu = copy.deepcopy(model).cpu()
    model_cpu.eval()
    dummy = torch.randint(0, 100, (1, MAX_SEQ_LEN), dtype=torch.long)
    torch.onnx.export(
        model_cpu,
        dummy,
        out_path,
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
    )
    sz = os.path.getsize(out_path) / (1024 * 1024)
    print(f"Exported ONNX: {out_path} ({sz:.2f} MB)")


def main():
    device = get_device()
    train_csv = os.path.join(DATASET_DIR, "train.csv")
    val_csv = os.path.join(DATASET_DIR, "val.csv")
    test_csv = os.path.join(DATASET_DIR, "test.csv")

    vocab = build_vocab(train_csv)
    for p in [os.path.join(MODELS_DIR, "vocab.json"), os.path.join(WEB_MODELS_DIR, "vocab.json")]:
        with open(p, "w", encoding="utf-8") as f:
            json.dump(vocab, f)

    train_ds = SentimentDataset(train_csv, vocab)
    val_ds = SentimentDataset(val_csv, vocab)
    test_ds = SentimentDataset(test_csv, vocab)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    criterion = nn.CrossEntropyLoss()

    # 1. Custom GRU Baseline
    gru = GRUNetwork(len(vocab), embedding_dim=100, hidden_dim=128, num_classes=NUM_CLASSES).to(device)
    gru_opt = optim.AdamW(gru.parameters(), lr=1.5e-3, weight_decay=1e-4)
    gru_sched = optim.lr_scheduler.StepLR(gru_opt, step_size=3, gamma=0.5)
    gru, gru_hist, gru_best = train_model(gru, train_loader, val_loader, criterion, gru_opt, gru_sched, 7, device, "GRU Network (Baseline)")
    gru_report, gru_cm, gru_polar_acc = evaluate_model(gru, test_loader, device)

    gru_pth = os.path.join(MODELS_DIR, "gru_sentiment.pth")
    torch.save(gru.state_dict(), gru_pth)
    shutil.copyfile(gru_pth, os.path.join(WEB_DOWNLOADS_DIR, "gru_sentiment.pth"))
    export_onnx(gru, os.path.join(WEB_MODELS_DIR, "gru_sentiment.onnx"))

    # 2. Attention-Augmented BiLSTM Champion
    bilstm = AttentionBiLSTM(len(vocab), embedding_dim=128, hidden_dim=128, num_classes=NUM_CLASSES).to(device)
    bilstm_opt = optim.AdamW(bilstm.parameters(), lr=1.5e-3, weight_decay=1e-4)
    bilstm_sched = optim.lr_scheduler.StepLR(bilstm_opt, step_size=3, gamma=0.5)
    bilstm, bilstm_hist, bilstm_best = train_model(bilstm, train_loader, val_loader, criterion, bilstm_opt, bilstm_sched, 7, device, "Attention-BiLSTM (Champion)")
    bilstm_report, bilstm_cm, bilstm_polar_acc = evaluate_model(bilstm, test_loader, device)

    bilstm_pth = os.path.join(MODELS_DIR, "attention_bilstm_sentiment.pth")
    torch.save(bilstm.state_dict(), bilstm_pth)
    shutil.copyfile(bilstm_pth, os.path.join(WEB_DOWNLOADS_DIR, "attention_bilstm_sentiment.pth"))
    export_onnx(bilstm, os.path.join(WEB_MODELS_DIR, "attention_bilstm_sentiment.onnx"))

    results = {
        "classes": CLASSES,
        "vocab_size": len(vocab),
        "max_seq_len": MAX_SEQ_LEN,
        "dataset_size": {"train": len(train_ds), "val": len(val_ds), "test": len(test_ds)},
        "gru": {
            "model_architecture": "Gated Recurrent Unit (GRU Baseline)",
            "best_val_accuracy": gru_best,
            "test_accuracy": gru_report["accuracy"],
            "binary_polarity_accuracy": gru_polar_acc,
            "final_val_loss": gru_hist["val_loss"][-1],
            "classification_report": gru_report,
            "confusion_matrix": gru_cm,
        },
        "attention_bilstm": {
            "model_architecture": "Attention-Augmented Bidirectional LSTM (Champion)",
            "best_val_accuracy": bilstm_best,
            "test_accuracy": bilstm_report["accuracy"],
            "binary_polarity_accuracy": bilstm_polar_acc,
            "final_val_loss": bilstm_hist["val_loss"][-1],
            "classification_report": bilstm_report,
            "confusion_matrix": bilstm_cm,
        },
    }

    with open(os.path.join(MODELS_DIR, "experiment_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 60)
    print(f"GRU Test 3-Class Acc:            {gru_report['accuracy']*100:.2f}% | Binary Polarity: {gru_polar_acc*100:.2f}%")
    print(f"Attention-BiLSTM Test 3-Class:   {bilstm_report['accuracy']*100:.2f}% | Binary Polarity: {bilstm_polar_acc*100:.2f}%")
    print("=" * 60)

    # Generate Midnight-Indigo Styled Training Curves
    plt.style.use("dark_background")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), facecolor="#0b0f19")
    for ax in axes:
        ax.set_facecolor("#111827")
        ax.grid(True, alpha=0.2, color="#6366f1")

    epochs = range(1, len(gru_hist["val_acc"]) + 1)
    axes[0].plot(epochs, [x * 100 for x in gru_hist["val_acc"]], label="GRU Baseline Val Acc", marker="o", color="#a78bfa", linewidth=2)
    axes[0].plot(epochs, [x * 100 for x in bilstm_hist["val_acc"]], label="Attention-BiLSTM (Champion)", marker="s", color="#34d399", linewidth=2.8)
    axes[0].set_title("Validation Accuracy (%) Across Epochs", fontsize=13, fontweight="bold", color="#f8fafc", pad=12)
    axes[0].set_xlabel("Epoch", color="#cbd5e1")
    axes[0].set_ylabel("Accuracy (%)", color="#cbd5e1")
    axes[0].legend(facecolor="#0b0f19", edgecolor="#334155")

    axes[1].plot(epochs, gru_hist["val_loss"], label="GRU Baseline Val Loss", marker="o", color="#a78bfa", linewidth=2)
    axes[1].plot(epochs, bilstm_hist["val_loss"], label="Attention-BiLSTM Val Loss", marker="s", color="#34d399", linewidth=2.8)
    axes[1].set_title("Validation Cross-Entropy Loss", fontsize=13, fontweight="bold", color="#f8fafc", pad=12)
    axes[1].set_xlabel("Epoch", color="#cbd5e1")
    axes[1].set_ylabel("Loss", color="#cbd5e1")
    axes[1].legend(facecolor="#0b0f19", edgecolor="#334155")

    plt.tight_layout()
    plot_path = os.path.join(MODELS_DIR, "training_comparison.png")
    plt.savefig(plot_path, dpi=200, facecolor="#0b0f19")
    plt.close()
    shutil.copyfile(plot_path, os.path.join(BASE_DIR, "web", "public", "training_comparison.png"))
    print(f"Saved training comparison chart: {plot_path}")


if __name__ == "__main__":
    main()
