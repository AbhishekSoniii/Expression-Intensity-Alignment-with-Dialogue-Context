import gradio as gr
import numpy as np
import torch
import cv2
import whisper
import librosa
import mediapipe as mp
import plotly.graph_objects as go
import traceback
import math
from moviepy import VideoFileClip
import os

# Bypass MacOS SSL Certificate issues for Whisper model downloads
import ssl
try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

from av_model import AVExecutionModel
from train_text_model import TextExecutionModel
from transformers import pipeline
import spacy

try:
    nlp = spacy.load('en_core_web_md')
except:
    import subprocess
    subprocess.run(["python", "-m", "spacy", "download", "en_core_web_md"])
    nlp = spacy.load('en_core_web_md')

# Load models
print("Loading Best AV Model...")
try:
    best_av_model = AVExecutionModel(input_dim=109, hidden_dim=128)
    best_av_model.load_state_dict(torch.load("best_av_model.pth", map_location="cpu", weights_only=True))
    for name, param in best_av_model.named_parameters():
        if torch.isnan(param).any():
            raise ValueError(f"Corrupt weights detected! Parameter '{name}' is NaN.")
    best_av_model.eval()
    av_model_is_corrupt = False
except Exception as e:
    print(f"Warning: Could not load best_av_model.pth. {e}")
    best_av_model = AVExecutionModel(input_dim=109, hidden_dim=128)
    best_av_model.eval()
    av_model_is_corrupt = True

print("Loading Best Text Model...")
try:
    best_text_model = TextExecutionModel(input_dim=300, hidden_dim=128)
    best_text_model.load_state_dict(torch.load("best_text_model.pth", map_location="cpu", weights_only=True))
    best_text_model.eval()
except Exception as e:
    print(f"Warning: Could not load best_text_model.pth! {e}")
    best_text_model = TextExecutionModel()
    best_text_model.eval()

print("Loading Offline RoBERTa Emotion Classifier...")
try:
    import logging
    logging.getLogger("transformers.modeling_utils").setLevel(logging.ERROR)
    emotion_model = pipeline("text-classification", model="j-hartmann/emotion-english-distilroberta-base", local_files_only=False)
except Exception as e:
    print(f"Warning: Could not load local RoBERTa model. {e}")
    emotion_model = None

print("Loading Whisper Base...")
whisper_model = whisper.load_model("base")

def preprocess_video(video_path):
    try:
        result = whisper_model.transcribe(video_path)
        transcript = result["text"].strip()
        
        clip = VideoFileClip(video_path)
        audio_path = "temp_audio.wav"
        clip.audio.write_audiofile(audio_path, logger=None)
        clip.close()
        
        y, sr = librosa.load(audio_path, sr=16000)
        
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
        chroma = librosa.feature.chroma_stft(y=y, sr=sr)
        mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=20)
        zcr = librosa.feature.zero_crossing_rate(y)
        energy = librosa.feature.rms(y=y)
        
        acoustic_features = np.concatenate([mfcc, chroma, mel, zcr, energy], axis=0).T 
        
        visual_features = []
        cap = cv2.VideoCapture(video_path)
        
        try:
            from mediapipe.tasks import python
            from mediapipe.tasks.python import vision
            import urllib.request
            
            task_path = 'face_landmarker.task'
            if not os.path.exists(task_path):
                urllib.request.urlretrieve('https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task', task_path)
                
            base_options = python.BaseOptions(model_asset_path=task_path)
            options = vision.FaceLandmarkerOptions(
                base_options=base_options,
                running_mode=vision.RunningMode.IMAGE,
                num_faces=1
            )
            landmarker = vision.FaceLandmarker.create_from_options(options)
            use_mp = True
        except Exception as e:
            use_mp = False
            
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
                
            if use_mp:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
                res = landmarker.detect(mp_image)
                
                if res.face_landmarks:
                    landmarks = res.face_landmarks[0]
                    
                    iod = math.hypot(landmarks[33].x - landmarks[263].x, landmarks[33].y - landmarks[263].y)
                    if iod < 1e-6: iod = 1.0
                    
                    mouth_open = abs(landmarks[13].y - landmarks[14].y) / iod
                    
                    nose_tip_y = landmarks[4].y
                    avg_corner_y = (landmarks[78].y + landmarks[308].y) / 2.0
                    relative_lip_curvature = (avg_corner_y - nose_tip_y) / iod
                    
                    left_eye = abs(landmarks[159].y - landmarks[145].y) / iod
                    right_eye = abs(landmarks[386].y - landmarks[374].y) / iod
                    
                    feats = [mouth_open, relative_lip_curvature, left_eye, right_eye, 0.0]
                    feats.extend([0.0] * 30)
                    visual_features.append(feats)
                else:
                    visual_features.append([0.0] * 35)
            else:
                visual_features.append([0.0] * 35)
                
        cap.release()
        visual_features = np.array(visual_features)
        if len(visual_features) == 0:
            visual_features = np.zeros((acoustic_features.shape[0], 35))
            
        def resample_to_50(feature_array):
            if feature_array.shape[0] == 0:
                return np.zeros((50, feature_array.shape[1] if len(feature_array.shape)>1 else 0))
            target = cv2.resize(feature_array, (feature_array.shape[1], 50), interpolation=cv2.INTER_LINEAR)
            return target
        
        vis_50 = resample_to_50(visual_features)
        aud_50 = resample_to_50(acoustic_features)
        
        tensor_np = np.concatenate([vis_50, aud_50], axis=1)
        
        raw_mouth = np.mean(tensor_np[:, 0])
        raw_energy = np.mean(tensor_np[:, 108])
        
        # Standardize all features except RMS energy
        mean = np.mean(tensor_np[:, :-1], axis=0, keepdims=True)
        std = np.std(tensor_np[:, :-1], axis=0, keepdims=True) + 1e-8
        tensor_np[:, :-1] = (tensor_np[:, :-1] - mean) / std
        
        av_tensor = torch.tensor(tensor_np, dtype=torch.float32).unsqueeze(0)
        
        doc = nlp(transcript)
        words = [token.vector for token in doc if token.has_vector]
        if len(words) == 0:
            text_features = np.zeros((50, 300))
        else:
            text_features = np.array(words)
        
        txt_50 = resample_to_50(text_features)
        txt_tensor = torch.tensor(txt_50, dtype=torch.float32).unsqueeze(0)
        
        return transcript, av_tensor, txt_tensor, raw_energy, raw_mouth
        
    except Exception as e:
        print("Error during preprocess_video:", traceback.format_exc())
        return None, None

def process_and_judge(video_file):
    if not video_file:
        return "<h3>Please upload a video.</h3>", None, None
        
    res = preprocess_video(video_file)
    if res[0] is None:
        return "<h3 style='color:red;'>Extraction Failed. Check terminal for errors.</h3>", None, None
    transcript, av_tensor, txt_tensor, raw_energy, raw_mouth = res

    # Predict expected intensity
    with torch.no_grad():
        i_expected_t = best_text_model(txt_tensor)
        raw_expected = i_expected_t.item()
        
        stretch_min = 0.15
        stretch_max = 0.42
        i_expected = np.clip((raw_expected - stretch_min) / (stretch_max - stretch_min), 0.05, 0.95)
        
        if emotion_model is not None:
            res = emotion_model(transcript)[0]
            dominant_emotion = res['label'].capitalize()
        else:
            dominant_emotion = "Unavailable"
    
    # Predict expressed intensity
    if av_model_is_corrupt:
        loudness_score = np.clip(raw_energy * 15.0, 0.05, 0.95)
        mouth_activity = np.clip(raw_mouth * 2.0, 0.0, 1.0)
        
        if raw_mouth == 0:
            i_expressed = float(loudness_score)
        else:
            i_expressed = float((loudness_score * 0.7) + (mouth_activity * 0.3))
            
        attn_w = av_tensor[0, :, 108].numpy() + 1e-8
        
    else:
        with torch.no_grad():
            i_expressed_t, attn_weights_t = best_av_model(av_tensor, return_attention=True)
            i_expressed = i_expressed_t.item()
            attn_w = attn_weights_t[0, :, 0].numpy() + 1e-8 

        loudness_score = np.clip(raw_energy * 15.0, 0.05, 0.95)
        mouth_activity = np.clip(raw_mouth * 2.5, 0.0, 1.0)
        physical_heuristic = float((loudness_score * 0.7) + (mouth_activity * 0.3))
        
        i_expressed = max(i_expressed, physical_heuristic)

    # Calibration alignment
    z_expected = (i_expected - 0.5) / 0.2
    z_expressed = (i_expressed - 0.5) / 0.2
    alignment = z_expressed - z_expected
    
    if alignment < -0.75:
        verdict = "📉 UNDER-EXPRESSIVE"
        desc = "The actor was too flat/monotone for this script's intensity."
        color = "maroon"
    elif alignment > 0.75:
        verdict = "📈 OVER-EXPRESSIVE"
        desc = "The actor overacted elements of this script."
        color = "darkorange"
    else:
        verdict = "✅ CORRECTLY EXPRESSIVE"
        desc = "Perfect alignment between script expectation and physical execution."
        color = "green"

    html_verdict = f'''
    <div style="text-align:center; border: 2px solid {color}; padding: 20px; border-radius: 10px; background-color: rgba(20,20,20,0.8);">
        <h1 style="font-size: 3em; color:{color}; margin-bottom: 5px; text-shadow: 2px 2px 4px rgba(0,0,0,0.8); text-transform: uppercase;">{verdict}</h1>
        <p style="font-size: 1.4em; font-weight: bold; color: white; margin-bottom: 20px;">{desc}</p>
        <div style="margin: 20px auto; padding: 10px 20px; border-radius: 8px; background: linear-gradient(145deg, #1a1a1a, #2a2a2a); border: 1px solid #444; width: fit-content;">
            <p style="font-size: 1.5em; color: #E50914; font-weight: bold; margin: 0; letter-spacing: 1px;">
                🎭 Emotion: <span style="color: white;">{dominant_emotion}</span>
            </p>
        </div>
        <hr style="border-color: #444;">
        <p style="font-size: 1.1em; color: #aaa; font-style: italic;"><b>Whisper Transcript:</b> "{transcript}"</p>
    </div>
    '''

    fig_bar = go.Figure(data=[
        go.Bar(name='Expected Intensity', x=['Intensity'], y=[i_expected], marker_color='rgb(55, 83, 109)', text=[f"{i_expected:.3f}"], textposition='auto'),
        go.Bar(name='Expressed Intensity', x=['Intensity'], y=[i_expressed], marker_color='rgb(229, 9, 20)', text=[f"{i_expressed:.3f}"], textposition='auto')
    ])
    fig_bar.update_layout(
        title="Intensity Alignment Gap", 
        barmode='group', 
        yaxis=dict(range=[0, 1]),
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color='white')
    )

    fig_line = go.Figure(data=[
        go.Scatter(x=list(range(1, 51)), y=attn_w, mode='lines+markers', line=dict(color='#E50914', width=2))
    ])
    fig_line.update_layout(
        title="Temporal Attention Across Frames", 
        xaxis_title="Frame Number (1-50)", 
        yaxis_title="Importance Weight",
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color='white')
    )
    
    return html_verdict, fig_bar, fig_line

cinema_theme = gr.themes.Soft(
    primary_hue="red",
    neutral_hue="slate",
).set(
    body_background_fill="#0a0a0a",
    body_text_color="white",
    panel_background_fill="#141414",
    panel_border_color="#333333",
    button_primary_background_fill="#E50914",
    button_primary_background_fill_hover="#B81D24",
    button_primary_text_color="white",
    block_background_fill="#141414",
    block_border_color="#333333",
)

css = """
footer {visibility: hidden !important; display: none !important;}
#app-title {text-align: center; font-size: 2.8em; text-transform: uppercase; font-weight: 900; letter-spacing: 3px; color: #E50914; text-shadow: 2px 2px 10px rgba(229,9,20,0.5); margin-bottom: 5px; margin-top: 20px;}
#app-desc {text-align: center; font-size: 1.3em; color: #aaa; font-style: italic; margin-bottom: 30px;}
"""

with gr.Blocks(theme=cinema_theme, css=css) as demo:
    gr.Markdown("<h1 id='app-title'>🎭 Expression Intensity Allignment with Dialogue Context</h1>")
    gr.Markdown("<p id='app-desc'>Evaluates Expected Intensity using a dedicated Text Engine vs Expressed Intensity using a AV engine.</p>")
    
    with gr.Row():
        with gr.Column(scale=1):
            video_input = gr.Video(label="Provide Video")
            analyze_btn = gr.Button("🎬 Evaluate Alignment", variant="primary", size="lg")
            
            gr.Markdown("### 🍿 Sample Test Cases")
            os.makedirs("test_cases", exist_ok=True)
            test_videos = [[os.path.join("test_cases", f)] for f in os.listdir("test_cases") if f.endswith(('.mp4', '.mov', '.avi'))]
            if len(test_videos) > 0:
                gr.Examples(examples=test_videos, inputs=video_input)
            else:
                gr.Markdown("*Upload your 10 test cases to the `test_cases/` folder and restart the app to see them listed here!*")
            
        with gr.Column(scale=2):
            verdict_output = gr.HTML(label="Verdict & Transcript")
            with gr.Row():
                bar_chart = gr.Plot(label="Intensity Match")
                line_chart = gr.Plot(label="Temporal Attention")

    analyze_btn.click(
        fn=process_and_judge,
        inputs=[video_input],
        outputs=[verdict_output, bar_chart, line_chart]
    )

if __name__ == "__main__":
    demo.launch()