# VoxMetric AI — Customer Sentiment & Opinion Intelligence

**Deep Learning Semester Project (Project 02: Sentiment Analysis on Text Data)**  
- **Student Name:** Ashaer Mehmood  
- **Roll Number:** `SU92-BSCSM-F23-291`  
- **Section:** `BSCS-7A` (Department of Computer Science)  
- **Course Supervisor:** Prof. Dr Munir Ahmad  

## Model Benchmarks (14,640 Customer Feedback Samples)

| Architecture | Best Val Acc | Test 3-Class Acc | Binary Polarity Acc | ONNX Size |
| :--- | :---: | :---: | :---: | :---: |
| **Gated Recurrent Unit (GRU)** | **80.05%** | **78.55%** | **90.73%** | 4.81 MB |
| **Attention-BiLSTM (2-Layer)** | 79.23% | 76.37% | 90.21% | 8.39 MB |

## Features
- Zero-backend in-browser ONNX Runtime Web (WASM) inference
- Single Review & Multi-Line Batch Analyzer
- Donut Confidence Gauge & Salient Emotional Token Extraction
- Full Academic Deliverables (`Project_Report.pdf`, `Project_Report.docx`, `VoxMetric_Presentation.pptx`, `VoxMetric_Presentation.mp4`, `voxmetric_dataset.zip`, `.pth` checkpoints)
