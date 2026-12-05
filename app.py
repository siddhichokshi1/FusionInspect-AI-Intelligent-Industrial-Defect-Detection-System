
import streamlit as st
import cv2
import numpy as np
import tempfile
from pathlib import Path
from PIL import Image

from core.preprocessing import ImagePreprocessor
from core.rgb_features import RGBFeatureExtractor
from core.edge_features import EdgeFeatureExtractor
from core.texture_features import TextureFeatureExtractor
from core.deep_features import DeepFeatureExtractor
from core.fusion_engine import FeatureFusionEngine
from core.anomaly_detector import AnomalyDetector


# ==============================
# PAGE CONFIG
# ==============================

st.set_page_config(
    page_title="FusionInspect AI",
    page_icon="🔬",
    layout="wide"
)

PROJECT_DIR = Path(__file__).resolve().parent
DATASET_DIR = PROJECT_DIR / "dataset"
MODEL_DIR = PROJECT_DIR / "models"

CATEGORIES = [
    "capsule", "grid", "pill", "screw", "tile",
    "toothbrush", "transistor", "wood", "zipper"
]

EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}


# ==============================
# PROFESSIONAL STYLING
# ==============================

st.markdown("""
<style>
.stApp {
    background: #0b1120;
    color: #f1f5f9;
}
.block-container {
    padding-top: 2rem;
    max-width: 1250px;
}
.hero {
    padding: 30px;
    border-radius: 16px;
    background: linear-gradient(120deg, #172554, #164e63);
    border: 1px solid #2563eb;
    margin-bottom: 25px;
}
.hero h1 {
    font-size: 38px;
    color: white;
    margin-bottom: 5px;
}
.hero p {
    color: #cbd5e1;
    font-size: 16px;
}
.metric-card {
    background: #172033;
    border: 1px solid #29364d;
    border-radius: 12px;
    padding: 18px;
    text-align: center;
}
.metric-value {
    font-size: 27px;
    font-weight: bold;
    color: #38bdf8;
}
.metric-label {
    color: #94a3b8;
    font-size: 13px;
}
.result-card {
    padding: 22px;
    border-radius: 12px;
    background: #172033;
    border: 1px solid #334155;
}
footer {visibility: hidden;}
#MainMenu {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# ==============================
# HEADER
# ==============================

st.markdown("""
<div class="hero">
    <h1>🔬 FusionInspect AI</h1>
    <p>Intelligent Industrial Defect Detection using Multi-Feature Fusion and Machine Learning</p>
    <p>Computer Vision &nbsp; | &nbsp; Feature Fusion &nbsp; | &nbsp; Anomaly Detection</p>
</div>
""", unsafe_allow_html=True)

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-value">09</div>
        <div class="metric-label">PRODUCT CATEGORIES</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-value">504</div>
        <div class="metric-label">FEATURE DIMENSIONS</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-value">Isolation Forest</div>
        <div class="metric-label">DETECTION MODEL</div>
    </div>
    """, unsafe_allow_html=True)


# ==============================
# LOAD MODELS AND EXTRACTORS
# ==============================

@st.cache_resource
def initialize_system():

    processor = ImagePreprocessor()
    rgb = RGBFeatureExtractor()
    edge = EdgeFeatureExtractor()
    texture = TextureFeatureExtractor()
    deep = DeepFeatureExtractor()
    fusion = FeatureFusionEngine()

    return processor, rgb, edge, texture, deep, fusion


@st.cache_resource
def load_detector(category):

    model_path = MODEL_DIR / f"{category}_model.joblib"

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    return AnomalyDetector.load_model(model_path)


# ==============================
# FEATURE EXTRACTION
# ==============================

def inspect_image(image_path, category):

    processor, rgb, edge, texture, deep, fusion = initialize_system()

    detector = load_detector(category)

    results = processor.process_image(image_path)

    rgb_features = rgb.extract_features(results["rgb"])
    edge_features = edge.extract_features(results["grayscale"])
    texture_features = texture.extract_features(results["grayscale"])
    deep_features = deep.extract_features(results["rgb"])

    feature_groups = fusion.extract_feature_groups(
        rgb_features,
        edge_features,
        texture_features,
        deep_features
    )

    fused_features = fusion.fuse_features(feature_groups)

    fused_features = np.asarray(
        fused_features,
        dtype=np.float32
    ).reshape(1, -1)

    return detector.predict(fused_features)


# ==============================
# IMAGE INPUT
# ==============================

st.markdown("## 📷 Image Inspection")
st.caption("Upload an image or select an existing image from the dataset.")

input_method = st.radio(
    "Choose image source",
    ["📤 Upload Your Image", "🗂️ Choose From Dataset"],
    horizontal=True
)

selected_image = None
selected_category = None
ground_truth = None
display_name = None

if input_method == "📤 Upload Your Image":

    uploaded_file = st.file_uploader(
        "Upload product image",
        type=["png", "jpg", "jpeg", "bmp"]
    )

    if uploaded_file:

        selected_category = st.selectbox(
            "Select product category",
            CATEGORIES
        )

        display_name = uploaded_file.name

        # Save uploaded image temporarily as a real file.
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=Path(uploaded_file.name).suffix
        ) as temp_file:

            temp_file.write(uploaded_file.getbuffer())
            selected_image = Path(temp_file.name)


else:

    available_categories = [
        category for category in CATEGORIES
        if (DATASET_DIR / category / "test").exists()
    ]

    selected_category = st.selectbox(
        "Select product category",
        available_categories
    )

    test_directory = DATASET_DIR / selected_category / "test"

    defect_folders = [
        folder for folder in sorted(test_directory.iterdir())
        if folder.is_dir()
    ]

    folder_options = [folder.name for folder in defect_folders]

    selected_folder = st.selectbox(
        "Select image class",
        folder_options
    )

    image_folder = test_directory / selected_folder

    image_files = [
        file for file in sorted(image_folder.iterdir())
        if file.suffix.lower() in EXTENSIONS
    ]

    if image_files:

        selected_filename = st.selectbox(
            "Select dataset image",
            [file.name for file in image_files]
        )

        selected_image = image_folder / selected_filename
        display_name = selected_filename

        ground_truth = (
            "Normal" if selected_folder == "good"
            else "Defective"
        )


# ==============================
# IMAGE PREVIEW
# ==============================

if selected_image is not None:

    st.divider()
    st.markdown("## 🖼️ Image Preview")

    col1, col2 = st.columns([1.2, 1])

    with col1:

        st.image(
            str(selected_image),
            caption=display_name,
            use_container_width=True
        )

    with col2:

        st.markdown("### Image Details")

        image = Image.open(selected_image)

        st.write(f"**Filename:** {display_name}")
        st.write(f"**Category:** {selected_category.upper()}")
        st.write(f"**Resolution:** {image.width} × {image.height}")
        st.write(f"**Color Mode:** {image.mode}")

        if ground_truth:
            st.write(f"**Dataset Ground Truth:** {ground_truth}")

        st.info("Image ready for AI inspection.")

    st.divider()

    if st.button(
        "🔍 INSPECT IMAGE",
        type="primary",
        use_container_width=True
    ):

        try:

            with st.spinner("Analyzing image using FusionInspect AI..."):

                result = inspect_image(
                    selected_image,
                    selected_category
                )

            prediction = str(
                result["predictions"][0]
            ).capitalize()

            score = float(
                result["anomaly_scores"][0]
            )

            threshold = float(
                result["threshold"]
            )

            st.markdown("## 📊 Inspection Results")

            if prediction.lower() == "defective":

                st.error("⚠️ DEFECT DETECTED")

            else:

                st.success("✅ PRODUCT NORMAL")

            col1, col2, col3 = st.columns(3)

            col1.metric("Prediction", prediction)
            col2.metric("Anomaly Score", f"{score:.4f}")
            col3.metric("Decision Threshold", f"{threshold:.4f}")

            st.markdown("### Analysis")

            st.write(
                f"The {selected_category} product was classified as "
                f"**{prediction.upper()}** by the Isolation Forest model."
            )

            if ground_truth:

                st.markdown("### Dataset Comparison")

                if prediction.lower() == ground_truth.lower():
                    st.success("Prediction matches dataset ground truth.")
                else:
                    st.warning("Prediction differs from dataset ground truth.")

        except Exception as error:

            st.error(f"Inspection failed: {error}")


# ==============================
# FOOTER
# ==============================

st.divider()

st.markdown("""
<div style="text-align:center; color:#64748b; padding:20px;">
    <b>FusionInspect AI</b><br>
    AI-Powered Industrial Defect Detection System<br>
    <small>Computer Vision | Feature Fusion | Anomaly Detection</small>
</div>
""", unsafe_allow_html=True)
