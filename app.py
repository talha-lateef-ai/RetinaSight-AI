
import streamlit as st
import numpy as np
import pandas as pd
import cv2
import joblib
import json
import os
import hashlib
import matplotlib.pyplot as plt

from skimage.feature import hog, graycomatrix, graycoprops
from PIL import Image

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="RetinaSight AI",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ---------------- LOAD MODEL ----------------

@st.cache_resource
def load_model():
    model = joblib.load(
        os.path.join(BASE_DIR, "reconstructed_random_forest.pkl")
    )

    with open(os.path.join(BASE_DIR, "hog_candidate_config.json")) as f:
        hog_config = json.load(f)

    with open(os.path.join(BASE_DIR, "color_histogram_candidate_config.json")) as f:
        color_config = json.load(f)

    with open(os.path.join(BASE_DIR, "glcm_candidate_config.json")) as f:
        glcm_config = json.load(f)

    return model, hog_config, color_config, glcm_config


# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #f4f7fb;
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 3rem;
    max-width: 1250px;
}

.hero {
    background: linear-gradient(120deg, #091b35, #123d61, #087e8b);
    padding: 48px 42px;
    border-radius: 24px;
    color: white;
    margin-bottom: 30px;
}

.hero h1 {
    font-size: 48px;
    font-weight: 800;
    margin-bottom: 5px;
}

.hero p {
    font-size: 17px;
    color: #d8eaf2;
}

.eyebrow {
    color: #66e1d0;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 3px;
}

.metric-card {
    background: white;
    border: 1px solid #e4ebf2;
    padding: 23px;
    border-radius: 17px;
    min-height: 120px;
    box-shadow: 0 5px 20px rgba(20,50,80,.04);
}

.metric-label {
    color: #718096;
    font-size: 13px;
}

.metric-value {
    color: #102b46;
    font-size: 29px;
    font-weight: 800;
    margin-top: 7px;
}

.section-title {
    color: #102b46;
    font-size: 25px;
    font-weight: 800;
    margin-top: 22px;
}

.info-card {
    background: white;
    padding: 22px;
    border: 1px solid #e4ebf2;
    border-radius: 16px;
    margin-bottom: 12px;
}

.result-card {
    background: linear-gradient(135deg, #e8f8f5, #ffffff);
    border: 1px solid #b9e8df;
    padding: 25px;
    border-radius: 18px;
}

.small-muted {
    color: #718096;
    font-size: 13px;
}

footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)


# ---------------- FEATURE EXTRACTION ----------------

def extract_features(image, hog_cfg, color_cfg, glcm_cfg):

    rgb = np.array(image.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    # Color histogram: 96 features
    color_features = []

    for channel in range(3):
        hist = cv2.calcHist(
            [rgb], [channel], None, [32], [0, 256]
        ).flatten()

        hist = hist / (hist.sum() + 1e-10)
        color_features.extend(hist)

    # Grayscale resize for GLCM and HOG
    size = tuple(glcm_cfg["image_size"])

    resized = cv2.resize(
        gray,
        size,
        interpolation=cv2.INTER_NEAREST
    )

    # GLCM: 24 features
    angles = np.deg2rad(glcm_cfg["angles_degrees"])

    glcm = graycomatrix(
        resized,
        distances=glcm_cfg["distance"],
        angles=angles,
        levels=glcm_cfg["levels"],
        symmetric=glcm_cfg["symmetric"],
        normed=glcm_cfg["normed"]
    )

    properties = glcm_cfg["properties"]
    glcm_features = []

    for prop in properties:
        glcm_features.extend(
            graycoprops(glcm, prop)[0].tolist()
        )

    # HOG: 6084 features
    hog_features = hog(
        resized,
        orientations=hog_cfg["orientations"],
        pixels_per_cell=tuple(hog_cfg["pixels_per_cell"]),
        cells_per_block=tuple(hog_cfg["cells_per_block"]),
        block_norm=hog_cfg["block_norm"],
        transform_sqrt=hog_cfg["transform_sqrt"],
        feature_vector=True
    )

    features = np.concatenate([
        np.asarray(color_features),
        np.asarray(glcm_features),
        np.asarray(hog_features)
    ])

    if len(features) != 6204:
        raise ValueError(
            f"Expected 6204 features, received {len(features)}"
        )

    if not np.isfinite(features).all():
        raise ValueError("Invalid feature values detected.")

    return features.reshape(1, -1)


# ---------------- DR CLASS INFORMATION ----------------

dr_info = {
    0: ("No DR", "No visible diabetic retinopathy signs."),
    1: ("Mild", "Mild non-proliferative diabetic retinopathy."),
    2: ("Moderate", "Moderate non-proliferative diabetic retinopathy."),
    3: ("Severe", "Severe non-proliferative diabetic retinopathy."),
    4: ("Proliferative", "Proliferative diabetic retinopathy.")
}


# ---------------- NAVIGATION ----------------

st.markdown("""
<div style="display:flex;align-items:center;justify-content:space-between;
padding:8px 0 22px 0;">
    <div style="font-size:22px;font-weight:800;color:#102b46;">
        👁️ RetinaSight <span style="color:#078c91;">AI</span>
    </div>
    <div style="color:#64748b;font-size:13px;">
        AI RESEARCH PROTOTYPE
    </div>
</div>
""", unsafe_allow_html=True)


# ---------------- HERO ----------------

st.markdown("""
<div class="hero">
    <div class="eyebrow">INTELLIGENT RETINAL IMAGE ANALYSIS</div>
    <h1>See Beyond the Image.</h1>
    <p>
        Explore AI-assisted diabetic retinopathy classification
        through retinal fundus image analysis.
    </p>
    <div style="margin-top:22px;color:#aeece4;font-size:13px;">
        FIVE DR CLASSES &nbsp; • &nbsp; MACHINE LEARNING
        &nbsp; • &nbsp; IMAGE FEATURES
    </div>
</div>
""", unsafe_allow_html=True)


# ---------------- METRICS ----------------

c1, c2, c3 = st.columns(3)

metrics = [
    (c1, "TEST ACCURACY", "36.52%"),
    (c2, "MACRO F1-SCORE", "0.3442"),
    (c3, "TEST SAMPLES", "460")
]

for col, label, value in metrics:
    with col:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
        </div>
        """, unsafe_allow_html=True)


# ---------------- MAIN ANALYSIS ----------------

st.markdown(
    '<div class="section-title">01 — Retinal Image Analysis</div>',
    unsafe_allow_html=True
)

left, right = st.columns([1.05, 0.95], gap="large")

with left:
    st.markdown('<div class="info-card">', unsafe_allow_html=True)

    st.markdown("### Upload Fundus Image")
    st.write("Select a retinal fundus image in JPG, JPEG or PNG format.")

    uploaded_file = st.file_uploader(
        "Choose retinal image",
        type=["jpg", "jpeg", "png"],
        label_visibility="collapsed"
    )

    image = None
    image_hash = None

    if uploaded_file is not None:
        file_bytes = uploaded_file.getvalue()
        image_hash = hashlib.sha256(file_bytes).hexdigest()

        image = Image.open(uploaded_file).convert("RGB")

        st.image(
            image,
            caption="Uploaded retinal image",
            use_container_width=True
        )

        st.caption(
            f"Image size: {image.width} × {image.height} pixels"
        )

    st.markdown('</div>', unsafe_allow_html=True)


with right:
    st.markdown('<div class="info-card">', unsafe_allow_html=True)
    st.markdown("### AI Prediction")

    if uploaded_file is not None:

        if st.button(
            "Analyze Retinal Image",
            type="primary",
            use_container_width=True
        ):

            try:
                with st.spinner("Analyzing retinal image..."):

                    model, hog_cfg, color_cfg, glcm_cfg = load_model()

                    features = extract_features(
                        image,
                        hog_cfg,
                        color_cfg,
                        glcm_cfg
                    )

                    # Raw prediction
                    raw_prediction = model.predict(features)[0]
                    prediction = int(raw_prediction)

                    # Class probabilities
                    probabilities = None

                    if hasattr(model, "predict_proba"):
                        probabilities = model.predict_proba(features)[0]

                    model_classes = [
                        int(c) for c in model.classes_
                    ]

                    if prediction not in dr_info:
                        raise ValueError(
                            f"Model predicted class {prediction}, "
                            "but the app only defines classes 0 to 4. "
                            "Check training labels and class mapping."
                        )

                name, description = dr_info[prediction]

                # Store result for this exact image
                st.session_state["analysis_result"] = {
                    "image_hash": image_hash,
                    "prediction": prediction,
                    "description": description,
                    "class_name": name,
                    "model_classes": model_classes,
                    "probabilities": (
                        [float(p) for p in probabilities]
                        if probabilities is not None else None
                    ),
                    "feature_count": int(features.shape[1]),
                    "feature_min": float(np.min(features)),
                    "feature_max": float(np.max(features)),
                    "feature_mean": float(np.mean(features)),
                    "feature_std": float(np.std(features))
                }

            except Exception as e:
                st.session_state.pop("analysis_result", None)
                st.error(f"Analysis failed: {e}")

    else:
        st.info("Upload an image to enable AI analysis.")

    result = st.session_state.get("analysis_result")

    if result is not None and result.get("image_hash") == image_hash:

        pred = result["prediction"]
        name = result["class_name"]
        description = result["description"]

        st.markdown(f"""
        <div class="result-card">
            <div style="color:#527b79;font-size:12px;font-weight:700;">
                MODEL PREDICTION
            </div>
            <div style="font-size:35px;font-weight:800;color:#087e75;">
                DR{pred} — {name}
            </div>
            <p style="color:#526879;">{description}</p>
        </div>
        """, unsafe_allow_html=True)

        st.warning(
            "This is a model prediction, not a medical diagnosis. "
            "The model has limited test performance and is not clinically validated."
        )

        # Debug panel
        with st.expander(
            "DEBUG — Model diagnostic details",
            expanded=True
        ):

            st.write(
                "**Raw prediction returned by model:**",
                pred
            )

            st.write(
                "**Model class labels:**",
                result["model_classes"]
            )

            st.write(
                "**Extracted feature count:**",
                result["feature_count"]
            )

            st.write("**Feature values — summary:**")

            st.json({
                "minimum": round(result["feature_min"], 6),
                "maximum": round(result["feature_max"], 6),
                "mean": round(result["feature_mean"], 6),
                "standard_deviation": round(result["feature_std"], 6)
            })

            if result["probabilities"] is not None:

                probability_data = pd.DataFrame({
                    "Class": [
                        f"DR{c}" for c in result["model_classes"]
                    ],
                    "Probability": result["probabilities"]
                })

                st.write("**Class probabilities:**")

                st.dataframe(
                    probability_data,
                    hide_index=True,
                    use_container_width=True
                )

                st.bar_chart(
                    probability_data.set_index("Class")["Probability"]
                )

            else:
                st.info(
                    "This saved model does not provide predict_proba()."
                )

            st.caption(
                "Debug values are for software investigation only. "
                "Probabilities are model scores, not medically calibrated confidence."
            )

    elif uploaded_file is not None:
        st.info(
            "Click **Analyze Retinal Image** to generate a prediction for this image."
        )

    st.markdown('</div>', unsafe_allow_html=True)


# ---------------- CLASS GUIDE ----------------

st.markdown(
    '<div class="section-title">02 — DR Classification Guide</div>',
    unsafe_allow_html=True
)

class_cols = st.columns(5)

for i, col in enumerate(class_cols):

    with col:
        name, desc = dr_info[i]

        st.markdown(f"""
        <div class="info-card" style="min-height:155px;">
            <div style="font-size:23px;font-weight:800;color:#087e91;">
                DR{i}
            </div>
            <b style="color:#17344d;">{name}</b>
            <p style="font-size:12px;color:#718096;">{desc}</p>
        </div>
        """, unsafe_allow_html=True)


# ---------------- MODEL INFORMATION ----------------

st.markdown(
    '<div class="section-title">03 — Model & Methodology</div>',
    unsafe_allow_html=True
)

with st.expander("View AI model details"):

    st.write("""
    **Algorithm:** Random Forest Classifier — Balanced Subsample

    **Feature extraction:**
    - Color Histogram: 96 features
    - GLCM Texture: 24 features
    - HOG Structure: 6,084 features
    - Total: 6,204 features

    **Dataset:** FDR26 retinal fundus image dataset.

    **Evaluation:** Group-aware train, validation and test split
    using candidate image-ID prefixes. These prefixes are not
    confirmed patient identifiers.
    """)


with st.expander("View final test performance"):

    st.write("Final evaluation on 460 test samples.")

    performance = pd.DataFrame({
        "Class": ["DR0", "DR1", "DR2", "DR3", "DR4"],
        "Precision": [0.4286, 0.5506, 0.2593, 0.2632, 0.3378],
        "Recall": [0.3293, 0.4375, 0.0814, 0.3608, 0.6024],
        "F1 Score": [0.3724, 0.4876, 0.1239, 0.3043, 0.4329]
    })

    st.dataframe(
        performance,
        hide_index=True,
        use_container_width=True
    )


with st.expander("About RetinaSight AI"):

    st.write("""
    RetinaSight AI is an academic artificial intelligence research
    project designed to explore five-class diabetic retinopathy
    classification using retinal fundus images.

    It is a research prototype and has not been clinically validated.
    """)


with st.expander("README — Project Documentation"):

    st.markdown("""
    # RetinaSight AI

    **Tagline:** See Beyond the Image.

    ### Objective
    Five-class diabetic retinopathy classification from retinal images.

    ### Technology
    Python, Streamlit, OpenCV, Scikit-learn, Scikit-image.

    ### Model
    Random Forest with 6,204 reconstructed candidate features.

    ### Test Results
    - Accuracy: 36.52%
    - Macro F1: 0.3442
    - Weighted F1: 0.3505

    ### Limitation
    This project is for research and educational purposes only.
    It must not be used to diagnose or make treatment decisions.
    """)


# ---------------- FOOTER ----------------

st.markdown("""
<hr>
<div style="text-align:center;padding:20px;color:#64748b;">
    <b style="color:#102b46;">RETINASIGHT AI</b>
    <p>See Beyond the Image.</p>
    <small>Academic AI Research Prototype · Not for clinical diagnosis</small>
</div>
""", unsafe_allow_html=True)
