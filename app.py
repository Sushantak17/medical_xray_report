import streamlit as st
import torch
from PIL import Image
import torchvision.transforms as T
from transformers import T5Tokenizer

from src.model import XRayReportGenerator

# ==================================================
# PAGE CONFIG
# ==================================================
st.set_page_config(
    page_title="Medical X-Ray Report Generator",
    page_icon="🩻",
    layout="centered"
)

# ==================================================
# FORCE LIGHT THEME (CSS)
# ==================================================
st.markdown("""
<style>
.stApp {
    background-color: #ffffff;
}

.main-title {
    font-size: 38px;
    font-weight: 700;
    text-align: center;
    margin-bottom: 6px;
}

.subtitle {
    text-align: center;
    color: #555;
    margin-bottom: 30px;
    font-size: 16px;
}

.card {
    background-color: #ffffff;
    padding: 22px;
    border-radius: 14px;
    box-shadow: 0 6px 16px rgba(0,0,0,0.12);
    margin-bottom: 25px;
}

.report-box {
    background-color: #f7f9fb;
    color: #000;
    padding: 16px;
    border-radius: 10px;
    border-left: 6px solid #4CAF50;
    font-size: 15px;
    line-height: 1.6;
}

.footer {
    text-align: center;
    font-size: 12px;
    color: #777;
    margin-top: 40px;
}
</style>
""", unsafe_allow_html=True)

# ==================================================
# TITLE
# ==================================================
st.markdown("<div class='main-title'>🩻 Medical X-Ray Report Generator</div>", unsafe_allow_html=True)
st.markdown(
    "<div class='subtitle'>CNN + Transformer based radiology findings generation</div>",
    unsafe_allow_html=True
)

# ==================================================
# DEVICE
# ==================================================
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

# ==================================================
# LOAD MODEL (NO CACHE – IMPORTANT)
# ==================================================
model = XRayReportGenerator(
    image_feature_dim=512,
    text_model_name="t5-small",
    pretrained_cnn=True,
    freeze_cnn=False,
    freeze_t5_encoder=False,
)

state = torch.load(
    "models/xray_t5_findings_30ep/best_model.pt",
    map_location=device
)
model.load_state_dict(state)
model.to(device)
model.eval()

tokenizer = T5Tokenizer.from_pretrained("t5-small")

# ==================================================
# IMAGE TRANSFORM
# ==================================================
transform = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    )
])

# ==================================================
# UPLOAD CARD
# ==================================================
st.markdown("<div class='card'>", unsafe_allow_html=True)
st.subheader("📤 Upload Chest X-Ray")
uploaded_file = st.file_uploader(
    "Supported formats: JPG, JPEG, PNG",
    type=["jpg", "jpeg", "png"]
)
st.markdown("</div>", unsafe_allow_html=True)

# ==================================================
# INFERENCE
# ==================================================
if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.subheader("🖼 Uploaded X-Ray")
    st.image(image, use_column_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

    img_tensor = transform(image).unsqueeze(0).to(device)

    if st.button("🧠 Generate Radiology Report"):
        with st.spinner("Generating findings..."):
            with torch.no_grad():
                image_features = model.encoder(img_tensor)
                enc = model.image_proj(image_features).unsqueeze(1)
                mask = torch.ones(enc.size()[:2], dtype=torch.long).to(device)

                # 🔥 EXPLORATORY GENERATION
                generated_ids = model.t5.generate(
                    inputs_embeds=enc,
                    attention_mask=mask,
                    max_new_tokens=128,
                    do_sample=True,
                    top_p=0.85,
                    temperature=1.2,
                    repetition_penalty=1.2,
                    num_return_sequences=3
                )

        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.subheader("📄 Generated Findings (Multiple Samples)")
        st.caption("Below are multiple plausible radiology findings generated for the same X-ray image.")

        for i, gid in enumerate(generated_ids):
            text = tokenizer.decode(gid, skip_special_tokens=True)
            st.markdown(f"<div class='report-box'><b>Sample {i+1}</b><br>{text}</div>",
                        unsafe_allow_html=True)

        st.markdown("</div>", unsafe_allow_html=True)

# ==================================================
# FOOTER
# ==================================================
st.markdown(
    "<div class='footer'>M.Tech AI Project | IIT Jodhpur | PyTorch + DenseNet121 + T5</div>",
    unsafe_allow_html=True
)
