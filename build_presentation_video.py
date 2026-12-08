"""Generate 1080p MP4 presentation video with AI Voiceover for VoxMetric AI."""
import os
import subprocess
import asyncio
import edge_tts
import imageio_ffmpeg

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
BASE_DIR = "/Users/erbiumtech/Downloads/voxmetric-sentiment-analysis"
SLIDES_DIR = os.path.join(BASE_DIR, "temp_slides")
AUDIO_DIR = os.path.join(BASE_DIR, "temp_audio")
CLIPS_DIR = os.path.join(BASE_DIR, "temp_clips")
FINAL_VIDEO = os.path.join(BASE_DIR, "VoxMetric_Presentation.mp4")
WEB_VIDEO = os.path.join(BASE_DIR, "web", "public", "downloads", "VoxMetric_Presentation.mp4")

os.makedirs(AUDIO_DIR, exist_ok=True)
os.makedirs(CLIPS_DIR, exist_ok=True)

SCRIPTS = {
    1: "Hello everyone and respected Prof. Dr Munir Ahmad. I am Ashaer Mehmood, Roll Number SU92-BSCSM-F23-291, Section BSCS-7A. Welcome to my Deep Learning Semester Project presentation on VoxMetric AI: Customer Sentiment Analysis using Gated Recurrent Units and Attention-Augmented Bidirectional LSTM.",
    2: "On Slide 2, we define the problem statement. Customer feedback contains complex linguistic nuances, negations, and neutral inquiries. Traditional Bag-of-Words ignores word sequence. VoxMetric AI solves this by benchmarking recurrent neural networks and deploying them directly in the browser using WebAssembly.",
    3: "Slide 3 details our dataset. We curated 14,640 verified customer sentiment samples across three classes: 9,178 negative, 3,099 neutral, and 2,363 positive specimens, partitioned cleanly into 80% training, 10% validation, and 10% independent test splits.",
    4: "Slide 4 covers our preprocessing pipeline. Text undergoes HTML decoding, URL stripping, handle normalization, and lowercase tokenization into an 11,627-token vocabulary. Sequences are padded to length 64 and exported to JSON for exact parity inside the browser.",
    5: "On Slide 5, we introduce Model 1: our Gated Recurrent Unit network. Using a 100-dimensional embedding and 128-unit GRU core with temporal mean pooling, the GRU achieved 80.05% validation accuracy, 78.55% test accuracy, and an impressive 90.73% binary polarity accuracy.",
    6: "Slide 6 presents Model 2: our Attention-Augmented Bidirectional LSTM. It combines two bidirectional LSTM layers with Bahdanau-style soft attention and batch normalization, achieving 79.23% validation accuracy, 90.21% binary polarity accuracy, and the highest positive recall at 67.37%.",
    7: "Slide 7 compares our quantitative benchmarks. Both models exceed 90% on binary polarity classification. Notably, the streamlined 4.81-megabyte GRU generalized slightly better on the 3-class test set, proving that compact gated networks resist overfitting on 11,700 training samples.",
    8: "On Slide 8, we highlight the VoxMetric AI web platform. Exported to ONNX format, both models execute client-side via ONNX Runtime Web with zero server roundtrips. The interface features a donut confidence gauge, salient token highlighting, and a multi-line batch analyzer.",
    9: "Slide 9 summarizes our error analysis. Most misclassifications occur at the neutral-negative boundary in polite complaints, whereas negative feedback achieved an 86.6% F1-score on GRU due to distinct lexical markers.",
    10: "To conclude on Slide 10, VoxMetric AI delivers a complete end-to-end 3-class sentiment pipeline with 80.05% validation accuracy and 90.73% binary polarity accuracy. Thank you very much, Prof. Dr Munir Ahmad, for your guidance and support."
}


async def generate_audio():
    voice = "en-US-AndrewNeural"
    for idx, text in SCRIPTS.items():
        out = os.path.join(AUDIO_DIR, f"audio_{idx:02d}.mp3")
        if not os.path.exists(out) or os.path.getsize(out) < 500:
            comm = edge_tts.Communicate(text, voice=voice, rate="+4%")
            await comm.save(out)
            print(f"Generated voiceover slide {idx}")


def build_video():
    clip_list = []
    for idx in range(1, 11):
        img = os.path.join(SLIDES_DIR, f"slide_{idx:02d}.png")
        aud = os.path.join(AUDIO_DIR, f"audio_{idx:02d}.mp3")
        clip = os.path.join(CLIPS_DIR, f"clip_{idx:02d}.mp4")
        subprocess.run([
            FFMPEG, "-y", "-loop", "1", "-i", img, "-i", aud,
            "-c:v", "libx264", "-tune", "stillimage", "-c:a", "aac",
            "-b:a", "192k", "-pix_fmt", "yuv420p", "-shortest", clip
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        clip_list.append(clip)

    concat_txt = os.path.join(CLIPS_DIR, "concat.txt")
    with open(concat_txt, "w") as f:
        for c in clip_list:
            f.write(f"file '{c}'\n")

    subprocess.run([
        FFMPEG, "-y", "-f", "concat", "-safe", "0", "-i", concat_txt,
        "-c", "copy", FINAL_VIDEO
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    import shutil
    shutil.copyfile(FINAL_VIDEO, WEB_VIDEO)
    sz = os.path.getsize(FINAL_VIDEO) / (1024 * 1024)
    print(f"Built full presentation video: {FINAL_VIDEO} ({sz:.2f} MB)")


if __name__ == "__main__":
    asyncio.run(generate_audio())
    build_video()
