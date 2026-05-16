# 🎭 Multimodal Emotion Alignment Engine

> **Quantifying the gap between script intent and physical delivery.**

[![HuggingFace Space](https://img.shields.io/badge/🤗%20HuggingFace-Live%20Demo-orange)](https://huggingface.co/spaces/abhi-s/Multimodal_Emotion)
[![Python](https://img.shields.io/badge/Python-3.9+-blue)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red)](https://pytorch.org)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

---

## 🧠 What Is This?

Most emotion AI systems ask: *"What emotion is this?"*

We ask something harder: **"Does the physical delivery match what the script actually demands?"**

If a script contains intense, angry dialogue but the actor delivers it in a flat whisper — that's a **mismatch**. Traditional systems can't detect this because they evaluate emotion as a single flat entity. This project quantifies the **alignment gap** between:

- **Expected Intensity** — what the script semantically demands (0.0–1.0)
- **Expressed Intensity** — how the actor physically delivered it (0.0–1.0)

The system then classifies the delivery as one of three states:

| Verdict | Condition | Example |
|---|---|---|
| 📉 **Under-Expressive** | gap < −0.15 pts | Script expects 0.80, actor delivers 0.60 |
| ✅ **Correctly Expressive** | \|gap\| ≤ 0.15 pts | Delivery within ±0.15 of script demand |
| 📈 **Over-Expressive** | gap > +0.15 pts | Script expects 0.40, actor delivers 0.65 |

---

## Live Demo

Try it instantly on HuggingFace Spaces — no setup required:

**[huggingface.co/spaces/abhi-s/Multimodal_Emotion](https://huggingface.co/spaces/abhi-s/Multimodal_Emotion)**

Upload any video clip and get:
- Alignment verdict (Under / Correctly / Over-Expressive)
- Expected vs Expressed intensity bar chart
- Temporal attention graph across 50 frames
- Dominant emotion label (Anger, Joy, Fear, Sadness…)

---

## 🏗️ Architecture

The system consists of **three independent neural brains** built with BiLSTM + Temporal Attention:

```
┌─────────────────┐   ┌─────────────────┐   ┌──────────────────────┐
│   Text Brain    │   │  AV Brain       │   │  Tri-Modal Ensemble  │
│                 │   │                 │   │                      │
│ 300-dim spaCy   │   │ 74 audio +      │   │ All 409 features     │
│ word vectors    │   │ 35 video feats  │   │ (text + audio + vid) │
│       ↓         │   │       ↓         │   │         ↓            │
│ BiLSTM (128)    │   │ BiLSTM (64)     │   │  BiLSTM (256)        │
│       ↓         │   │       ↓         │   │         ↓            │
│ Temporal Attn   │   │ Temporal Attn   │   │  Late Fusion         │
│       ↓         │   │       ↓         │   │  128+64+256=448-dim  │
│ Expected        │   │ Expressed       │   │         ↓            │
│ Intensity       │   │ Intensity       │   │  Dense + Sigmoid     │
│ (0.0–1.0)       │   │ (0.0–1.0)       │   │  Ensemble Score      │
│ MAE:0.13 R>0.65 │   │ MAE: 0.17       │   │  MAE:~0.25 R=0.6462  │
└─────────────────┘   └─────────────────┘   └──────────────────────┘
         │                     │
         └──────────┬──────────┘
                    ↓
         Z-score gap calculation
         expressed − expected · threshold ±0.15 pts
                    ↓
    ┌───────────────┼───────────────┐
    ↓               ↓               ↓
Under-expressive  Correctly     Over-expressive
  gap < −0.15    expressive      gap > +0.15
                |gap| ≤ 0.15
```

**Parallel output:** An independent **Emotion Classifier** (BCEWithLogitsLoss on CMU-MOSEI's 6 Ekman labels) predicts the dominant emotion label for UI context.

---

## 📊 Performance

| Model | Pearson R | MAE |
|---|---|---|
| Text Brain (Expected Intensity) | > 0.65 | 0.13 |
| AV Brain (Expressed Intensity) | — | 0.17 |
| Tri-Modal Ensemble | **0.6462** | ~0.25 |

> A Pearson R of ~0.65 is exceptionally strong for highly subjective multimodal emotion tasks. It proves the model captures **directional variance** — when true intensity is high, predictions scale proportionally high.

---

## 🗂️ Dataset

**CMU-MOSEI** (Carnegie Mellon University Multimodal Opinion Sentiment and Emotion Intensity)

| Property | Value |
|---|---|
| Raw videos | 23,000+ in-the-wild YouTube monologues |
| Synced data points used | **15,347** |
| Features per time-step | **409** |
| Time-steps per sequence | **50** |
| Text features | 300 (spaCy `en_core_web_md` word vectors) |
| Audio features | 74 (40 MFCC + 12 Chroma + 20 Mel + ZCR + RMS) |
| Video features | 35 (MediaPipe FaceLandmarker: jaw, lip, eye) |

### Why CMU-MOSEI?
- Largest in-the-wild multimodal dataset available
- Real YouTube videos — noisy, diverse accents, varied lighting
- Forces model robustness beyond clean lab recordings
- Pre-extracted `.pkl` SDK files allow GPU-efficient training

---

## ⚙️ Preprocessing Pipeline

### 1. Knowledge Distillation (The Missing Label)
CMU-MOSEI lacked an **Expected Intensity** score. We engineered it locally using two specialized NLP transformers run entirely offline via HuggingFace pipeline:

- **`distilroberta-base`** — general emotion probability distributions
- **`j-hartmann/emotion-english-distilroberta-base`** (EmoRoBERTa) — high-arousal emotion probabilities

Both models output probability distributions over Anger, Fear, Joy etc. We mathematically collapsed these into a single `0.0–1.0` continuous score saved as `roberta_score` and `emoberta_score`.

> 💡 **100% offline · 100% free · Zero API calls · Runs on consumer hardware**

### 2. Temporal Interpolation
Videos vary from 2–10 seconds. We used `cv2.resize` linear interpolation to standardize every sequence to exactly **50 time-steps**.

Final tensor shape: `(Batch, 50, 409)`

### 3. Nearest-Neighbor Synchronization
Aligning annotation CSV with `.pkl` feature matrices using `video_id` matching with temporal nearest-neighbor search (tolerance `< 2.5 sec` drift).

### 4. NaN Handling
`torch.nan_to_num(nan=0.0)` gracefully handles missing frames (e.g. face turned away from camera).

### 5. Z-score Standardization
Audio/Video features normalized: `(X − Mean) / Std`

Prevents large loudness values from dominating small facial movement values during training.

### 6. Train / Val / Test Split
80 / 10 / 10 stratified split with balanced intensity label distribution.

---

## 🤖 ML Methodology

### Why BiLSTM?
Emotion is **sequential** — the build-up before a punchline matters. BiLSTMs read all 50 time-steps **forwards and backwards**, maintaining contextual memory across the full sequence. Feed-forward nets only see one frame at a time.

### Why Temporal Attention?
45 frames of silence + 5 frames of screaming? A plain LSTM averages the screaming out. Temporal Attention computes **importance weights (0–1) per frame**, dynamically highlighting exactly where critical emotional behavior occurs.

### Physical Amplifier Hook
Neural networks converge toward the dataset mean — too cautious to predict extreme values like 0.95 screaming intensity.

**Fix:** A programmatic `max()` override in `app.py`. If raw RMS loudness and jaw extension exceed thresholds, the amplifier forces the prediction to reflect the true extreme physical behavior, bypassing the network's conservatism.

### Late Fusion
```
Text Brain context   (128-dim)
AV Brain context     (64-dim)   →  Concatenate → 448-dim → Dense Head → Sigmoid → 0.0–1.0
Ensemble context     (256-dim)
```

### Alignment Verdict (Z-score Calibration)
```python
z_expected  = (i_expected  - 0.5) / 0.2
z_expressed = (i_expressed - 0.5) / 0.2
gap = z_expressed - z_expected   # threshold: ±0.15 pts
```

Networks regress toward the mean (0.5). Z-score normalization re-scales both outputs before computing the gap, making the ±0.15 pt threshold meaningful.

---

## 📁 Project Structure

```
📦 multimodal-emotion-alignment/
├── 📂 models/
│   ├── best_text_model.pth          # Text Brain weights
│   ├── best_av_model.pth            # AV Brain weights
│   └── best_complete_model.pth      # Tri-Modal Ensemble weights
├── 📂 training/
│   ├── train_text_model.py          # Text Brain training script
│   ├── train_av_model.py            # AV Brain training script
│   ├── train_complete_model.py      # Ensemble training script
│   ├── train_emotion_model.py       # Discrete emotion classifier
│   └── train_text_emotion.py        # Text emotion classifier
├── 📂 preprocessing/
│   ├── batched_mass_annotator.py    # RoBERTa/EmoRoBERTa annotation
│   ├── feature_extraction.py        # Audio/Video/Text feature extraction
│   └── sync_annotations.py          # Nearest-neighbor sync
├── 📂 data/
│   └── mosei_llm_annotations.csv   # Generated intensity labels
├── app.py                           # Gradio dashboard (main entry point)
├── app_complete.py                  # Full pipeline inference
├── final_allignment.py              # Z-score alignment verdict logic
├── requirements.txt
└── README.md
```

---

## 🛠️ Installation & Setup

```bash
# Clone the repository
git clone https://github.com/abhi-s/Multimodal_Emotion.git
cd Multimodal_Emotion

# Install dependencies
pip install -r requirements.txt

# Download spaCy model
python -m spacy download en_core_web_md

# Run the Gradio dashboard
python app.py
```

### Requirements
```
torch>=2.0
gradio>=4.0
librosa>=0.10
mediapipe>=0.10
spacy>=3.6
transformers>=4.30
opencv-python>=4.8
numpy
pandas
scikit-learn
```

---

## 🎮 Usage

### Run Locally
```bash
python app.py
```
Opens a Gradio UI at `http://localhost:7860`. Upload any `.mp4` video and click **Evaluate Alignment**.

### Inference Only
```python
from app_complete import run_inference

result = run_inference("your_video.mp4")
print(result['verdict'])          # "OVER-EXPRESSIVE"
print(result['expected'])         # 0.343
print(result['expressed'])        # 0.665
print(result['emotion'])          # "Surprise"
```

---

## 📱 Deployment

| Method | Details |
|---|---|
| **HuggingFace Spaces** | Live at [abhi-s/Multimodal_Emotion](https://huggingface.co/spaces/abhi-s/Multimodal_Emotion) |
| **Local laptop** | `python app.py` — runs on CPU/MPS, < 3 seconds per video |
| **Model size** | All 3 `.pth` files combined < **10MB** |
| **API dependency** | **Zero** — fully offline after setup |

---

## ⚠️ Limitations

- **Hardware variance** — Extreme webcam/mic quality differences affect LibROSA extraction. LayerNorm mitigates but doesn't eliminate.
- **Lighting sensitivity** — MediaPipe FaceLandmarker drops to 0.0 in dark or heavily backlit environments.
- **Cultural bias** — CMU-MOSEI is primarily Western/English. Indian and other cultural communicative nuances may need future fine-tuning.
- **Manual thresholds** — The ±0.15 pt gap threshold was statistically calibrated, not learned. A future adaptive classifier could improve this.

---

## 🔭 Future Scope

- [ ] Fine-tune on Indian/multilingual dataset
- [ ] Integrate Whisper ASR for real-time transcript generation
- [ ] Replace manual threshold with a learned adaptive classifier
- [ ] Expand to multi-speaker dialogue scenes
- [ ] Real-time webcam mode

---

## 👥 Team

**B.Tech CSAI — MLPR Final Project**

| Name |
|---|
| Abhishek |
| Manan Singla |
| Shivika Dhawan |

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

## 🙏 Acknowledgements

- [CMU-MOSEI Dataset](http://multicomp.cs.cmu.edu/resources/cmu-mosei-dataset/) — Zadeh et al., Carnegie Mellon University
- [j-hartmann/emotion-english-distilroberta-base](https://huggingface.co/j-hartmann/emotion-english-distilroberta-base) — EmoRoBERTa
- [Google MediaPipe](https://mediapipe.dev/) — FaceLandmarker
- [HuggingFace Transformers](https://huggingface.co/transformers/)

---

<p align="center">
  <i>Built with PyTorch · Gradio · HuggingFace · spaCy · LibROSA · MediaPipe</i>
</p>
