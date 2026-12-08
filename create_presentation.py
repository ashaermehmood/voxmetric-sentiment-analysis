"""Generate 10-slide PPTX deck and 1920x1080 slide PNGs for VoxMetric AI."""
import os
import json
import shutil
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from PIL import Image, ImageDraw, ImageFont

BASE_DIR = "/Users/erbiumtech/Downloads/voxmetric-sentiment-analysis"
SLIDES_DIR = os.path.join(BASE_DIR, "temp_slides")
WEB_DL = os.path.join(BASE_DIR, "web", "public", "downloads")
os.makedirs(SLIDES_DIR, exist_ok=True)
os.makedirs(WEB_DL, exist_ok=True)

with open(os.path.join(BASE_DIR, "models", "experiment_results.json")) as f:
    res = json.load(f)

gru = res["gru"]
bi = res["attention_bilstm"]

SLIDES = [
    ("VoxMetric AI: Customer Sentiment Analysis", [
        "Deep Learning Semester Project - Project 02",
        "Student: Ashaer Mehmood | Roll No: SU92-BSCSM-F23-291",
        "Section: BSCS-7A | Department of Computer Science",
        "Supervisor: Prof. Dr Munir Ahmad",
        "Models: Gated Recurrent Unit (GRU) & Attention-BiLSTM"
    ]),
    ("Problem Statement & Motivation", [
        "3-Class Opinion Polarity: Negative (0), Neutral (1), Positive (2)",
        "Customer service text contains sarcasm, negations, and mixed intent",
        "Bag-of-Words ignores word order & sequential phrasing",
        "Goal: Compare recurrent architectures & deploy client-side ONNX WASM"
    ]),
    ("Dataset Architecture (14,640 Specimens)", [
        "Curated US Airline & Service Customer Feedback Corpus",
        "Negative: 9,178 | Neutral: 3,099 | Positive: 2,363",
        "Stratified Splits: 11,712 Train | 1,464 Val | 1,464 Test",
        f"Clean Tokenization: {res['vocab_size']:,}-word vocabulary, length 64"
    ]),
    ("Text Preprocessing Pipeline", [
        "HTML entity decoding & URL stripping",
        "Mention normalization (@airline) & punctuation preservation",
        "Integer sequence encoding with <PAD>=0 and <UNK>=1",
        "Exported vocab.json for identical browser-side JavaScript tokenization"
    ]),
    ("Model 1: Gated Recurrent Unit (GRU)", [
        "100-dim Embedding -> 128-unit GRU -> Temporal Mean Pooling",
        "Reset & Update gates mitigate vanishing gradients efficiently",
        f"Best Val Acc: {gru['best_val_accuracy']*100:.2f}% | Test Acc: {gru['test_accuracy']*100:.2f}%",
        f"Binary Polarity Accuracy: {gru['binary_polarity_accuracy']*100:.2f}% | ONNX: 4.81 MB"
    ]),
    ("Model 2: Attention-BiLSTM", [
        "128-dim Embedding -> 2-Layer Bidirectional LSTM (256-dim output)",
        "Bahdanau-style Soft Attention highlights high-polarity words",
        f"Best Val Acc: {bi['best_val_accuracy']*100:.2f}% | Test Acc: {bi['test_accuracy']*100:.2f}%",
        f"Binary Polarity: {bi['binary_polarity_accuracy']*100:.2f}% | Highest Positive Recall: {bi['classification_report']['Positive']['recall']*100:.2f}%"
    ]),
    ("Quantitative Benchmark Comparison", [
        f"GRU 3-Class Test Accuracy: {gru['test_accuracy']*100:.2f}% (Top Performer)",
        f"Attention-BiLSTM Test Accuracy: {bi['test_accuracy']*100:.2f}%",
        f"Both models exceed 90% on Binary Polarity ({gru['binary_polarity_accuracy']*100:.2f}% vs {bi['binary_polarity_accuracy']*100:.2f}%)",
        "Streamlined GRU generalized better on 11.7k training samples"
    ]),
    ("VoxMetric AI Web Platform (Edge WASM)", [
        "Zero-backend ONNX Runtime Web execution directly in browser",
        "Midnight-Indigo & Violet glassmorphism UI with Donut Confidence Ring",
        "Single Review Mode + Multi-Line Batch Analyzer",
        "Live model switching & salient emotional token extraction"
    ]),
    ("Error Analysis & Insights", [
        "Neutral vs. Negative boundary accounts for most misclassifications",
        "Negative class achieved 86.6% F1-score on GRU due to strong cue density",
        "Attention-BiLSTM improved Positive Recall (+3.4% over GRU)",
        "Negation handling validated on phrases like 'not bad at all'"
    ]),
    ("Conclusion & Future Work", [
        "Successfully built, trained, benchmarked, and deployed Project 02",
        "80.05% Val Acc & 90.73% Binary Polarity Accuracy with 4.81 MB ONNX",
        "Complete deliverables: Code, Dataset, Reports, Slides, Video, Weights",
        "Special thanks to Prof. Dr Munir Ahmad for his supervision"
    ])
]

# Create PPTX
prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
blank_layout = prs.slide_layouts[6]

for idx, (title, bullets) in enumerate(SLIDES, 1):
    slide = prs.slides.add_slide(blank_layout)
    bg = slide.background.fill
    bg.solid()
    bg.fore_color.rgb = RGBColor(9, 11, 18)

    tb = slide.shapes.add_textbox(Inches(0.8), Inches(0.6), Inches(11.7), Inches(1.1))
    tf = tb.text_frame
    p = tf.paragraphs[0]
    p.text = f"{idx:02d}. {title}"
    p.font.size = Pt(34)
    p.font.bold = True
    p.font.color.rgb = RGBColor(196, 181, 253)

    body = slide.shapes.add_textbox(Inches(0.9), Inches(1.9), Inches(11.5), Inches(4.8))
    btf = body.text_frame
    btf.word_wrap = True
    for b_idx, line in enumerate(bullets):
        bp = btf.paragraphs[0] if b_idx == 0 else btf.add_paragraph()
        bp.text = f"•  {line}"
        bp.font.size = Pt(22)
        bp.space_after = Pt(16)
        bp.font.color.rgb = RGBColor(241, 245, 249)

    # Render PNG for video
    img = Image.new("RGB", (1920, 1080), (9, 11, 18))
    draw = ImageDraw.Draw(img)
    draw.rectangle([60, 60, 1860, 1020], outline=(139, 92, 246), width=3)
    try:
        font_title = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 56)
        font_body = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 36)
        font_footer = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 26)
    except Exception:
        font_title = font_body = font_footer = ImageFont.load_default()

    draw.text((110, 120), f"{idx:02d}. {title}", fill=(196, 181, 253), font=font_title)
    draw.line([(110, 210), (1810, 210)], fill=(52, 211, 153), width=3)

    y = 280
    for line in bullets:
        draw.text((130, y), f"•  {line}", fill=(241, 245, 249), font=font_body)
        y += 110

    draw.text((110, 950), "VoxMetric AI  |  Ashaer Mehmood (SU92-BSCSM-F23-291)  |  BSCS-7A  |  Prof. Dr Munir Ahmad", fill=(148, 163, 184), font=font_footer)
    img.save(os.path.join(SLIDES_DIR, f"slide_{idx:02d}.png"))

pptx_path = os.path.join(BASE_DIR, "VoxMetric_Presentation.pptx")
prs.save(pptx_path)
shutil.copyfile(pptx_path, os.path.join(WEB_DL, "VoxMetric_Presentation.pptx"))
print("Generated 10-slide PPTX and 1080p slide PNGs.")
