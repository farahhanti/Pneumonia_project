# app.py
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import cv2
import numpy as np


st.set_page_config(
    page_title="Pneumonia Detection AI",
    page_icon="🫁",
    layout="wide"
)


class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 28 * 28, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1)
        )

    def forward(self, x):
        return self.classifier(self.features(x)).squeeze(1)


MODEL_PATH = "simple_cnn_pneumonia.pth"
IMG_SIZE = 224
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@st.cache_resource
def load_model():
    model = SimpleCNN()
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.to(device)
    model.eval()
    return model


model = load_model()

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])


class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.gradients = None
        self.activations = None
        target_layer.register_forward_hook(self.save_activation)
        target_layer.register_full_backward_hook(self.save_gradient)

    def save_activation(self, module, input, output):
        self.activations = output.detach()

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, input_tensor):
        output = self.model(input_tensor)
        prob = torch.sigmoid(output).item()

        self.model.zero_grad()
        output.backward()

        gradients = self.gradients[0]
        activations = self.activations[0]
        weights = gradients.mean(dim=(1, 2))

        cam = torch.zeros(activations.shape[1:], dtype=torch.float32).to(input_tensor.device)

        for i, weight in enumerate(weights):
            cam += weight * activations[i]

        cam = F.relu(cam).cpu().numpy()
        cam = cv2.resize(cam, (IMG_SIZE, IMG_SIZE))
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)

        return cam, prob


gradcam = GradCAM(model, model.features[6])


def predict(image):
    image_gray = image.convert("L")
    image_tensor = transform(image_gray).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(image_tensor)
        prob = torch.sigmoid(output).item()

    prediction = "Pneumonia" if prob >= 0.5 else "Normal"
    confidence = prob if prediction == "Pneumonia" else 1 - prob
    return prediction, prob, confidence


def generate_gradcam_overlay(image):
    image_gray = image.convert("L")
    input_tensor = transform(image_gray).unsqueeze(0).to(device)

    cam, _ = gradcam.generate(input_tensor)

    img_resized = image_gray.resize((IMG_SIZE, IMG_SIZE))
    img_np = np.array(img_resized).astype(np.float32) / 255.0
    img_rgb = np.stack([img_np, img_np, img_np], axis=-1)

    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    heatmap = heatmap.astype(np.float32) / 255.0

    overlay = 0.55 * img_rgb + 0.45 * heatmap
    return np.clip(overlay, 0, 1)


st.markdown("""
<style>
[data-testid="stAppViewContainer"] {
    background: #f4fbfd;
}

.block-container {
    max-width: 1280px;
    padding-top: 0.5rem;
    padding-bottom: 1rem;
}
            
header {
    visibility: hidden;
}

.navbar {
    width: 100%;
    padding: 22px 0px;
    border-bottom: 1px solid #dbeafe;
    background: rgba(255,255,255,0.75);
    backdrop-filter: blur(8px);
    margin-bottom: 25px;
}

.nav-inner {
    max-width: 1220px;
    margin: auto;
    display: flex;
    align-items: center;
    justify-content: space-between;
}

.brand {
    display: flex;
    align-items: center;
    gap: 14px;
}

.logo {
    width: 52px;
    height: 52px;
    border-radius: 50%;
    background: #0891b2;
    color: white;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 26px;
    box-shadow: 0 10px 22px rgba(8,145,178,0.25);
}

.brand-title {
    font-size: 18px;
    font-weight: 800;
    color: #0f172a;
}

.brand-subtitle {
    font-size: 14px;
    color: #64748b;
    margin-top: -3px;
}

.demo-badge {
    color: #475569;
    font-size: 15px;
}

.main-wrap {
    max-width: 1220px;
    margin: auto;
}

.pill {
    display: inline-block;
    padding: 8px 16px;
    border: 1px solid #bae6fd;
    border-radius: 999px;
    background: rgba(255,255,255,0.7);
    color: #334155;
    font-size: 14px;
    margin-bottom: 25px;
}

.hero-title {
    font-size: 58px;
    line-height: 1.15;
    font-weight: 850;
    color: #061826;
    letter-spacing: -1.5px;
    margin-bottom: 26px;
}

.hero-title span {
    color: #0d9488;
}

.hero-text {
    font-size: 23px;
    line-height: 1.6;
    color: #475569;
    max-width: 980px;
    margin-bottom: 25px;
}

.card {
    background: rgba(255,255,255,0.92);
    border: 1px solid #cfe8ef;
    border-radius: 24px;
    padding: 30px;
    box-shadow: 0 22px 50px rgba(15, 23, 42, 0.06);
}

.upload-zone {
    border: 2px dashed #7dd3fc;
    border-radius: 22px;
    background: #f0fdfa;
    min-height: 440px;
    display: flex;
    align-items: center;
    justify-content: center;
    text-align: center;
    padding: 35px;
}

.upload-icon {
    width: 80px;
    height: 80px;
    border-radius: 24px;
    background: #bae6fd;
    color: #0891b2;
    display: inline-flex;
    justify-content: center;
    align-items: center;
    font-size: 42px;
    margin-bottom: 22px;
}

.upload-title {
    font-size: 24px;
    font-weight: 800;
    color: #020617;
}

.upload-subtitle {
    color: #475569;
    font-size: 16px;
    margin-top: 10px;
    margin-bottom: 24px;
}

.card-title {
    font-size: 15px;
    text-transform: uppercase;
    color: #334155;
    letter-spacing: 0.5px;
    margin-bottom: 28px;
}

.prediction-empty {
    font-size: 18px;
    color: #334155;
    line-height: 1.5;
}

.warning-card {
    margin-top: 22px;
    background: #fff7ed;
    border: 1px solid #fdba74;
    border-radius: 22px;
    padding: 24px;
    color: #334155;
}

.warning-title {
    font-size: 18px;
    font-weight: 800;
    color: #0f172a;
    margin-bottom: 8px;
}

.result-normal {
    background: #ecfdf5;
    border: 1px solid #86efac;
    color: #166534;
    padding: 22px;
    border-radius: 20px;
    font-size: 30px;
    font-weight: 850;
    text-align: center;
    margin-bottom: 24px;
}

.result-pneumonia {
    background: #fef2f2;
    border: 1px solid #fca5a5;
    color: #991b1b;
    padding: 22px;
    border-radius: 20px;
    font-size: 30px;
    font-weight: 850;
    text-align: center;
    margin-bottom: 24px;
}

.grad-title {
    font-size: 30px;
    font-weight: 850;
    color: #061826;
    margin: 45px 0 18px 0;
}

.footer {
    text-align: center;
    color: #64748b;
    margin-top: 35px;
    font-size: 14px;
}

/* Streamlit widgets */
.stButton > button {
    background: #0891b2;
    color: white;
    border: none;
    border-radius: 13px;
    padding: 0.7rem 1rem;
    font-weight: 750;
    box-shadow: 0 8px 18px rgba(8,145,178,0.25);
}

.stButton > button:hover {
    background: #0e7490;
    color: white;
}

# [data-testid="stFileUploader"] {
#     display: none;
# }

[data-testid="stMetric"] {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    padding: 18px;
    border-radius: 18px;
}
</style>
""", unsafe_allow_html=True)


st.markdown("""
<div class="navbar">
  <div class="nav-inner">
    <div class="brand">
      <div class="logo">🩺</div>
      <div>
        <div class="brand-title">Pneumonia Detection AI</div>
        <div class="brand-subtitle">CNN classifier · Grad-CAM interpretability</div>
      </div>
    </div>
    <div class="demo-badge">〽 Educational demo</div>
  </div>
</div>
""", unsafe_allow_html=True)

st.markdown('<div class="main-wrap">', unsafe_allow_html=True)

st.markdown("""
<div class="pill">⚕ Deep Learning · PyTorch-style demo</div>
<div class="hero-title">
Classify chest X-rays with <span>explainable</span><br>AI
</div>
<div class="hero-text">
Upload a chest radiograph to see a Normal vs. Pneumonia prediction with confidence scores
and a Grad-CAM heatmap highlighting the regions that drove the model's decision.
</div>
""", unsafe_allow_html=True)

left, right = st.columns([1.35, 0.9], gap="large")
left, right = st.columns([1.35, 0.9], gap="large")

with left:
    st.markdown('<div class="card">', unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Select image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is None:
        st.markdown("""
        <div class="upload-zone">
            <div>
                <div class="upload-icon">↥</div>
                <div class="upload-title">Drop a chest X-ray here</div>
                <div class="upload-subtitle">
                    PNG or JPG · best results with frontal PA/AP projections
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    else:
        image = Image.open(uploaded_file)

        st.image(
            image,
            caption="Uploaded Chest X-ray",
            use_container_width=True
        )

    st.markdown('</div>', unsafe_allow_html=True)

with right:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="card-title">Prediction</div>', unsafe_allow_html=True)

    if uploaded_file is None:
        st.markdown("""
        <div class="prediction-empty">
        Upload an X-ray to see the model's classification and confidence.
        </div>
        """, unsafe_allow_html=True)
    else:
        if st.button("Analyze X-ray", use_container_width=True):
            prediction, pneumonia_probability, confidence = predict(image)

            if prediction == "Pneumonia":
                st.markdown('<div class="result-pneumonia">⚠ Pneumonia Detected</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="result-normal">✅ Normal X-ray</div>', unsafe_allow_html=True)

            c1, c2 = st.columns(2)
            c1.metric("Pneumonia probability", f"{pneumonia_probability * 100:.2f}%")
            c2.metric("Confidence", f"{confidence * 100:.2f}%")

            st.progress(float(pneumonia_probability))
            st.caption("Decision threshold: 50%.")

            st.session_state["prediction_done"] = True
            st.session_state["image"] = image

        else:
            st.markdown("""
            <div class="prediction-empty">
            Image uploaded. Click Analyze X-ray to generate prediction.
            </div>
            """, unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="warning-card">
        <div class="warning-title">⚠ Educational use only</div>
        This demo does not provide medical diagnosis and must not be used in clinical settings.
        Predictions are produced for academic demonstration.
    </div>
    """, unsafe_allow_html=True)


if st.session_state.get("prediction_done", False):
    image = st.session_state["image"]

    st.markdown('<div class="grad-title">Grad-CAM explanation</div>', unsafe_allow_html=True)

    gc1, gc2 = st.columns(2, gap="large")

    gradcam_image = generate_gradcam_overlay(image)

    with gc1:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.image(image, caption="Original Chest X-ray", use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with gc2:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.image(gradcam_image, caption="Grad-CAM heatmap", use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    st.info(
        "Grad-CAM highlights the regions that influenced the CNN prediction. "
        "It is used for interpretability only, not for clinical diagnosis."
    )

st.markdown("""
<div class="footer">
Built with PyTorch · Streamlit · Grad-CAM · Academic Deep Learning Project
</div>
""", unsafe_allow_html=True)

st.markdown('</div>', unsafe_allow_html=True)