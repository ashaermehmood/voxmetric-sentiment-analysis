# Project 02: Sentiment Analysis on Text Data (VoxMetric AI)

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
- **Vocabulary Size:** 11,627 tokens (Sequence length: 64)

## 3. Model Architectures
1. **Model 1 — Gated Recurrent Unit (GRU):** 100D Embedding -> Unidirectional GRU (128 hidden units) -> Temporal Mean Pooling -> Dropout (0.3) -> 2-layer Dense Classifier.
2. **Model 2 — Attention-Augmented BiLSTM:** 128D Embedding -> 2-Layer Bidirectional LSTM (128 hidden units/direction) -> Bahdanau-style Soft Attention -> BatchNorm1d -> Dropout (0.35) -> Dense Classifier.

## 4. Quantitative Benchmark Results (Test Set: 1,464 Samples)

| Metric | GRU Network | Attention-BiLSTM |
| :--- | :---: | :---: |
| **Best Validation Accuracy** | **80.05%** | 79.23% |
| **Test 3-Class Accuracy** | **78.55%** | 76.37% |
| **Binary Polarity Accuracy (Pos vs Neg)** | **90.73%** | 90.21% |
| **Negative F1-Score** | 86.65% | 84.90% |
| **Positive Recall** | 63.98% | **67.37%** |
| **ONNX Model Size** | 4.81 MB | 8.39 MB |

## 5. Key Insights & Conclusion
On the 14,640-sample customer feedback corpus, the streamlined **GRU Network** achieved **80.05% validation accuracy**, **78.55% test accuracy**, and **90.73% binary polarity accuracy**, outperforming the heavier 2-layer Attention-BiLSTM in overall generalization due to lower parameter variance, while Attention-BiLSTM excelled in **Positive Recall (67.37%)**. Both models run entirely client-side via ONNX Runtime Web.
