"""
MammoNet Streamlit Demo
=======================
A minimal, single-page Streamlit app for demonstrating the MammoNetV2
breast cancer mammography classifier live (e.g. to a supervisor), without
building out a full multi-page or explainability-heavy interface.

HOW TO RUN:
    1. pip install -r requirements.txt
    2. From a terminal, in this folder, run:
           streamlit run streamlit_app.py
       This opens the app in your browser (usually http://localhost:8501).

WHAT IT DOES:
    - Automatically fetches weights from Hugging Face Hub (St0Lexy/breast_model).
    - Lets you upload a lesion crop image (required).
    - Optionally lets you upload its corresponding ROI mask image, since the
      trained model takes a 2-channel (crop + mask) input. If no mask is
      uploaded, a blank mask channel is used instead - the same fallback
      behaviour the training script uses for cases without a usable mask.
    - Runs the trained MammoNetV2 model and displays the predicted label
      (Benign / Malignant) with a confidence score.

This is a research/academic demo, not a validated clinical tool - the app
includes a disclaimer to that effect, and should not be used to make real
medical decisions.
"""

import streamlit as st
import torch
import torch.nn as nn
import torchvision.transforms.functional as TF
from PIL import Image
import numpy as np
from huggingface_hub import hf_hub_download

# ----------------------------------------------------------------------------
# CONFIGURATION
# ----------------------------------------------------------------------------
REPO_ID = "St0Lexy/breast_model"
FILENAME = "best_model.pt"

IMG_SIZE = 224
CHANNELS = 2
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DECISION_THRESHOLD = 0.5252  # from the validation ROC curve (Youden's J)


# ----------------------------------------------------------------------------
# MODEL DEFINITION (must match the training script exactly)
# ----------------------------------------------------------------------------
class ResidualBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        self.downsample = nn.Conv2d(out_ch, out_ch, 3, stride=2, padding=1)
        self.downsample_bn = nn.BatchNorm2d(out_ch)

    def forward(self, x):
        identity = self.skip(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.relu(out + identity)
        out = self.relu(self.downsample_bn(self.downsample(out)))
        return out


class MammoNetV2(nn.Module):
    def __init__(self, in_channels=2):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.res1 = ResidualBlock(32, 64)
        self.res2 = ResidualBlock(64, 128)
        self.res3 = ResidualBlock(128, 256)
        self.res4 = ResidualBlock(256, 512)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 1),
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.res1(x)
        x = self.res2(x)
        x = self.res3(x)
        x = self.res4(x)
        x = self.gap(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


@st.cache_resource
def load_model_from_hf(repo_id: str, filename: str):
    """Downloads model weights from Hugging Face Hub and loads into MammoNetV2."""
    model_path = hf_hub_download(repo_id=repo_id, filename=filename)
    model = MammoNetV2(in_channels=CHANNELS).to(DEVICE)
    state_dict = torch.load(model_path, map_location=DEVICE)
    
    # Flexible state dict loading in case keys are wrapped in module.
    if isinstance(state_dict, dict) and "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]
        
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    return model


def preprocess(crop_pil, mask_pil):
    """Turn a crop image (and optional mask image) into the 2-channel tensor
    the model expects, matching the training script's preprocessing."""
    crop_img = crop_pil.convert("L")
    crop_img = TF.resize(crop_img, [IMG_SIZE, IMG_SIZE])
    crop_t = TF.to_tensor(crop_img)

    if mask_pil is not None:
        mask_img = mask_pil.convert("L")
        mask_img = TF.resize(mask_img, [IMG_SIZE, IMG_SIZE])
        mask_t = TF.to_tensor(mask_img)
    else:
        mask_t = torch.zeros_like(crop_t)

    image = torch.cat([crop_t, mask_t], dim=0).unsqueeze(0)  # (1, 2, H, W)
    return image.to(DEVICE)


# ----------------------------------------------------------------------------
# PAGE LAYOUT
# ----------------------------------------------------------------------------
st.set_page_config(page_title="MammoNet - Breast Cancer Classifier", layout="centered")

st.title("🩺 MammoNet: Breast Cancer Mammography Classifier")
st.markdown(
    """
This is a demonstration of **MammoNetV2**, a convolutional neural network trained
**from scratch** (no pretrained weights) to classify breast mammography lesion
crops as **Benign** or **Malignant**, developed as part of a final-year AI project.

The model takes two aligned inputs: a zoomed-in lesion **crop** (the actual tissue),
and its corresponding **ROI mask** (a shape outlining the lesion boundary) - the
mask channel is optional here, since not every case has one available.

**On the held-out test set, this model achieved 67% accuracy and an AUC of 0.72.**
"""
)
st.warning(
    "⚠️ This is a research/academic prototype, not a validated medical device. "
    "It should never be used to make real diagnostic or clinical decisions."
)

st.divider()

# ----------------------------------------------------------------------------
# MODEL LOADING
# ----------------------------------------------------------------------------
try:
    with st.spinner("Fetching model weights from Hugging Face..."):
        model = load_model_from_hf(REPO_ID, FILENAME)
    model_loaded = True
except Exception as e:
    model_loaded = False
    st.error(
        f"Failed to load the model from Hugging Face repo '{REPO_ID}'. "
        f"Please ensure the repository and weight file exist.\n\nError: {e}"
    )

# ----------------------------------------------------------------------------
# IMAGE UPLOAD
# ----------------------------------------------------------------------------
st.subheader("Upload a mammogram lesion crop")

col1, col2 = st.columns(2)
with col1:
    crop_file = st.file_uploader("Lesion crop image (required)", type=["png", "jpg", "jpeg"])
with col2:
    mask_file = st.file_uploader("ROI mask image (optional)", type=["png", "jpg", "jpeg"])

if crop_file is not None:
    crop_pil = Image.open(crop_file)
    mask_pil = Image.open(mask_file) if mask_file is not None else None

    preview_col1, preview_col2 = st.columns(2)
    with preview_col1:
        st.image(crop_pil, caption="Lesion crop", use_container_width=True)
    with preview_col2:
        if mask_pil is not None:
            st.image(mask_pil, caption="ROI mask", use_container_width=True)
        else:
            st.info("No mask uploaded - using a blank mask channel.")

    if model_loaded and st.button("Classify", type="primary"):
        with st.spinner("Running MammoNetV2..."):
            input_tensor = preprocess(crop_pil, mask_pil)
            with torch.no_grad():
                logit = model(input_tensor)
                probability = torch.sigmoid(logit).item()

        predicted_malignant = probability >= DECISION_THRESHOLD
        label = "MALIGNANT" if predicted_malignant else "BENIGN"
        confidence = probability if predicted_malignant else (1 - probability)

        st.divider()
        if predicted_malignant:
            st.error(f"### Prediction: {label}")
        else:
            st.success(f"### Prediction: {label}")

        st.metric("Confidence", f"{confidence * 100:.1f}%")
        st.progress(confidence)
        st.caption(
            f"Raw malignancy probability: {probability:.4f}  |  "
            f"Decision threshold: {DECISION_THRESHOLD:.4f}"
        )
else:
    st.info("Upload a lesion crop image above to get a prediction.")

st.divider()
st.caption(
    "MammoNetV2 - custom residual CNN trained from scratch on the CBIS-DDSM "
    "mammography dataset. Built as part of a final-year AI project."
)
