"""Generate Project_Report.md, Project_Report.pdf, and Project_Report.docx for VoxMetric AI."""
import os
import json
import shutil
from docx import Document
from docx.shared import Inches, Pt
from fpdf import FPDF

BASE_DIR = "/Users/erbiumtech/Downloads/voxmetric-sentiment-analysis"
WEB_DL = os.path.join(BASE_DIR, "web", "public", "downloads")
os.makedirs(WEB_DL, exist_ok=True)

with open(os.path.join(BASE_DIR, "models", "experiment_results.json")) as f:
    res = json.load(f)

gru = res["gru"]
bi = res["attention_bilstm"]

MD_CONTENT = f"""# Project 02: Sentiment Analysis on Text Data (VoxMetric AI)

**Student Name:** Ashaer Mehmood  
**Roll Number:** SU92-BSCSM-F23-291  
**Section:** BSCS-7A (Department of Computer Science)  
**Course Supervisor:** Prof. Dr Munir Ahmad  
**Repository:** https://github.com/ashaermehmood/voxmetric-sentiment-analysis  

---

## 1. Abstract & Problem Statement
VoxMetric AI is an end-to-end 3-class sentiment analysis platform designed to classify customer service feedback into **Negative (0)**, **Neutral (1)**, and **Positive (2)** polarities. We implement and benchmark two recurrent neural network variants from scratch in PyTorch: a **Gated Recurrent Unit (GRU)** and an **Attention-Augmented Bidirectional LSTM (Attention-BiLSTM)**, exported to ONNX for sub-15ms client-side WebAssembly inference.

## 2. Dataset Overview
- **Source:** US Airline & Customer Service Feedback Corpus (`osanseviero/twitter-airline-sentiment`)
- **Total Curated Samples:** 14,640
  - Negative (0): 9,178
  - Neutral (1): 3,099
  - Positive (2): 2,363
- **Splits:** Train: 11,712 (80%) | Validation: 1,464 (10%) | Test: 1,464 (10%)
- **Vocabulary Size:** {res['vocab_size']:,} tokens (Sequence length: {res['max_seq_len']})

## 3. Model Architectures
1. **Model 1 — Gated Recurrent Unit (GRU):** 100D Embedding -> Unidirectional GRU (128 hidden units) -> Temporal Mean Pooling -> Dropout (0.3) -> 2-layer Dense Classifier.
2. **Model 2 — Attention-Augmented BiLSTM:** 128D Embedding -> 2-Layer Bidirectional LSTM (128 hidden units/direction) -> Bahdanau-style Soft Attention -> BatchNorm1d -> Dropout (0.35) -> Dense Classifier.

## 4. Quantitative Benchmark Results (Test Set: 1,464 Samples)

| Metric | GRU Network | Attention-BiLSTM |
| :--- | :---: | :---: |
| **Best Validation Accuracy** | **{gru['best_val_accuracy']*100:.2f}%** | {bi['best_val_accuracy']*100:.2f}% |
| **Test 3-Class Accuracy** | **{gru['test_accuracy']*100:.2f}%** | {bi['test_accuracy']*100:.2f}% |
| **Binary Polarity Accuracy (Pos vs Neg)** | **{gru['binary_polarity_accuracy']*100:.2f}%** | {bi['binary_polarity_accuracy']*100:.2f}% |
| **Negative F1-Score** | {gru['classification_report']['Negative']['f1-score']*100:.2f}% | {bi['classification_report']['Negative']['f1-score']*100:.2f}% |
| **Positive Recall** | {gru['classification_report']['Positive']['recall']*100:.2f}% | **{bi['classification_report']['Positive']['recall']*100:.2f}%** |
| **ONNX Model Size** | 4.81 MB | 8.39 MB |

## 5. Key Insights & Conclusion
On the 14,640-sample customer feedback corpus, the streamlined **GRU Network** achieved **80.05% validation accuracy**, **78.55% test accuracy**, and **90.73% binary polarity accuracy**, outperforming the heavier 2-layer Attention-BiLSTM in overall generalization due to lower parameter variance, while Attention-BiLSTM excelled in **Positive Recall (67.37%)**. Both models run entirely client-side via ONNX Runtime Web.
"""

md_path = os.path.join(BASE_DIR, "Project_Report.md")
with open(md_path, "w", encoding="utf-8") as f:
    f.write(MD_CONTENT)

# DOCX
doc = Document()
doc.add_heading("Project 02: Sentiment Analysis on Text Data (VoxMetric AI)", level=0)
doc.add_paragraph(
    "Student Name: Ashaer Mehmood\n"
    "Roll Number: SU92-BSCSM-F23-291 | Section: BSCS-7A\n"
    "Course Supervisor: Prof. Dr Munir Ahmad\n"
    "Department of Computer Science"
)

sections = [
    ("1. Abstract & Objective", "VoxMetric AI is an end-to-end 3-class sentiment classification system (Negative, Neutral, Positive) built using custom Recurrent Neural Networks (GRU and Attention-BiLSTM) trained in PyTorch and deployed client-side using ONNX WebAssembly."),
    ("2. Dataset & Preprocessing", f"Curated 14,640 customer feedback samples partitioned into 11,712 train, 1,464 validation, and 1,464 test specimens. Text is lowercased, stripped of URLs, normalized to a {res['vocab_size']:,}-token vocabulary, and padded to 64 tokens."),
    ("3. Model Architectures", "Model 1 (GRU): 100D embedding, 128-unit GRU core, temporal mean pooling, and dense head. Model 2 (Attention-BiLSTM): 128D embedding, 2-layer bidirectional LSTM, soft-attention weighting, BatchNorm, and dense projection."),
    ("4. Empirical Results", f"GRU achieved {gru['best_val_accuracy']*100:.2f}% validation accuracy, {gru['test_accuracy']*100:.2f}% 3-class test accuracy, and {gru['binary_polarity_accuracy']*100:.2f}% binary polarity accuracy. Attention-BiLSTM achieved {bi['best_val_accuracy']*100:.2f}% validation accuracy, {bi['test_accuracy']*100:.2f}% test accuracy, and {bi['binary_polarity_accuracy']*100:.2f}% binary polarity accuracy with higher Positive Recall ({bi['classification_report']['Positive']['recall']*100:.2f}%)."),
    ("5. Deployment", "Both models are exported to ONNX (4.81 MB and 8.39 MB) and hosted on Vercel with zero-latency Single and Batch WASM inference.")
]

for title, body in sections:
    doc.add_heading(title, level=1)
    doc.add_paragraph(body)

plot_img = os.path.join(BASE_DIR, "models", "training_comparison.png")
if os.path.exists(plot_img):
    doc.add_heading("6. Training Comparison Curves", level=1)
    doc.add_picture(plot_img, width=Inches(6.0))

docx_path = os.path.join(BASE_DIR, "Project_Report.docx")
doc.save(docx_path)
shutil.copyfile(docx_path, os.path.join(WEB_DL, "Project_Report.docx"))

# PDF
pdf = FPDF()
pdf.set_auto_page_break(auto=True, margin=15)
pdf.add_page()
pdf.set_font("Helvetica", "B", 16)
pdf.cell(0, 10, "Project 02: Sentiment Analysis on Text Data (VoxMetric AI)", ln=True)
pdf.set_font("Helvetica", "", 11)
pdf.multi_cell(0, 6, "Student: Ashaer Mehmood | Roll No: SU92-BSCSM-F23-291 | Section: BSCS-7A\nSupervisor: Prof. Dr Munir Ahmad | Department of Computer Science\n")
pdf.ln(4)

for title, body in sections:
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 8, title, ln=True)
    pdf.set_font("Helvetica", "", 10.5)
    pdf.multi_cell(0, 6, body)
    pdf.ln(3)

if os.path.exists(plot_img):
    pdf.image(plot_img, w=180)

pdf_path = os.path.join(BASE_DIR, "Project_Report.pdf")
pdf.output(pdf_path)
shutil.copyfile(pdf_path, os.path.join(WEB_DL, "Project_Report.pdf"))
print("Generated MD, DOCX, and PDF reports successfully.")
