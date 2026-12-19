
import streamlit as st
import numpy as np
import pandas as pd
import cv2
import joblib
import json
import os
import hashlib

from skimage.feature import hog, graycomatrix, graycoprops
from PIL import Image


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="RetinaSight AI",
    page_icon="👁️",
    layout="wide"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# =========================================================
# 2. CUSTOM CSS
# =========================================================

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
    max-width: 1250px;
    padding-top: 1.5rem;
}

.hero {
    background: linear-gradient(120deg, #091b35, #123d61, #087e8b);
    padding: 45px;
    border-radius: 22px;
    color: white;
    margin-bottom: 28px;
}

.hero h1 {
    font-size: 44px;
    font-weight: 800;
}

.hero p {
    color: #d8eaf2;
    font-size: 16px;
}

.metric-card {
    background: white;
    border: 1px solid #e4ebf2;
    padding: 22px;
    border-radius: 16px;
    min-height: 115px;
}

.metric-label {
    color: #718096;
    font-size: 12px;
}

.metric-value {
    color: #102b46;
    font-size: 29px;
    font-weight: 800;
    margin-top: 8px;
}

.info-card {
    background: white;
    padding: 22px;
    border: 1px solid #e4ebf2;
    border-radius: 16px;
    margin-bottom: 15px;
}

.result-card {
    background: linear-gradient(135deg, #e8f8f5, #ffffff);
    border: 1px solid #b9e8df;
    padding: 25px;
    border-radius: 18px;
}

.section-title {
    color: #102b46;
    font-size: 25px;
    font-weight: 800;
    margin-top: 25px;
}
</style>
""", unsafe_allow_html=True)


# =========================================================
# 3. LOAD MODEL AND CONFIGURATIONS
# =========================================================

@st.cache_resource
def load_model():

    model_path = os.path.join(
        BASE_DIR,
        "reconstructed_random_forest.pkl"
    )

    model = joblib.load(model_path)

    with open(
        os.path.join(BASE_DIR, "hog_candidate_config.json"),
        "r"
    ) as f:
        hog_config = json.load(f)

    with open(
        os.path.join(BASE_DIR, "color_histogram_candidate_config.json"),
        "r"
    ) as f:
        color_config = json.load(f)

    with open(
        os.path.join(BASE_DIR, "glcm_candidate_config.json"),
        "r"
    ) as f:
        glcm_config = json.load(f)

    return model, hog_config, color_config, glcm_config


# =========================================================
# 4. FEATURE EXTRACTION
# =========================================================

def extract_features(image, hog_cfg, color_cfg, glcm_cfg):

    # Convert image to RGB
    rgb = np.array(image.convert("RGB"))

    # Convert to grayscale
    gray = cv2.cvtColor(
        rgb,
        cv2.COLOR_RGB2GRAY
    )

    # -----------------------------------------------------
    # A. COLOR HISTOGRAM: 96 FEATURES
    # -----------------------------------------------------

    color_features = []

    for channel in range(3):

        hist = cv2.calcHist(
            [rgb],
            [channel],
            None,
            [32],
            [0, 256]
        ).flatten()

        hist = hist / (hist.sum() + 1e-10)

        color_features.extend(hist.tolist())

    # -----------------------------------------------------
    # B. IMAGE RESIZING
    # -----------------------------------------------------

    image_size = tuple(glcm_cfg["image_size"])

    resized = cv2.resize(
        gray,
        image_size,
        interpolation=cv2.INTER_NEAREST
    )

    # -----------------------------------------------------
    # C. GLCM: 24 FEATURES
    # -----------------------------------------------------

    angles = np.deg2rad(
        glcm_cfg["angles_degrees"]
    )

    glcm = graycomatrix(
        resized,
        distances=glcm_cfg["distance"],
        angles=angles,
        levels=glcm_cfg["levels"],
        symmetric=glcm_cfg["symmetric"],
        normed=glcm_cfg["normed"]
    )

    glcm_features = []

    for prop in glcm_cfg["properties"]:

        values = graycoprops(
            glcm,
            prop
        ).ravel()

        glcm_features.extend(values.tolist())

    # -----------------------------------------------------
    # D. HOG: 6084 FEATURES
    # -----------------------------------------------------

    hog_features = hog(
        resized,
        orientations=hog_cfg["orientations"],
        pixels_per_cell=tuple(
            hog_cfg["pixels_per_cell"]
        ),
        cells_per_block=tuple(
            hog_cfg["cells_per_block"]
        ),
        block_norm=hog_cfg["block_norm"],
        transform_sqrt=hog_cfg["transform_sqrt"],
        feature_vector=True
    )

    # -----------------------------------------------------
    # E. COMBINE ALL FEATURES
    # -----------------------------------------------------

    features = np.concatenate([
        np.asarray(color_features, dtype=np.float64),
        np.asarray(glcm_features, dtype=np.float64),
        np.asarray(hog_features, dtype=np.float64)
    ])

    if len(color_features) != 96:
        raise ValueError(
            f"Color feature count incorrect: {len(color_features)}"
        )

    if len(glcm_features) != 24:
        raise ValueError(
            f"GLCM feature count incorrect: {len(glcm_features)}"
        )

    if len(hog_features) != 6084:
        raise ValueError(
            f"HOG feature count incorrect: {len(hog_features)}"
        )

    if len(features) != 6204:
        raise ValueError(
            f"Expected 6204 features, got {len(features)}"
        )

    if not np.isfinite(features).all():
        raise ValueError("Non-finite feature values detected.")

    return features.reshape(1, -1)


# =========================================================
# 5. DR CLASS INFORMATION
# =========================================================

dr_info = {
    0: (
        "No DR",
        "No visible diabetic retinopathy signs."
    ),
    1: (
        "Mild",
        "Mild non-proliferative diabetic retinopathy."
    ),
    2: (
        "Moderate",
        "Moderate non-proliferative diabetic retinopathy."
    ),
    3: (
        "Severe",
        "Severe non-proliferative diabetic retinopathy."
    ),
    4: (
        "Proliferative",
        "Proliferative diabetic retinopathy."
    )
}


# =========================================================
# 6. HEADER
# =========================================================

st.markdown("""
<div style="display:flex;justify-content:space-between;
align-items:center;padding:10px 0 22px 0;">

<div style="font-size:23px;font-weight:800;color:#102b46;">
👁️ RetinaSight <span style="color:#087e8b;">AI</span>
</div>

<div style="font-size:12px;color:#64748b;">
AI RESEARCH PROTOTYPE
</div>

</div>
""", unsafe_allow_html=True)


# =========================================================
# 7. HERO SECTION
# =========================================================

st.markdown("""
<div class="hero">

<div style="color:#66e1d0;font-size:12px;
font-weight:700;letter-spacing:3px;">
INTELLIGENT RETINAL IMAGE ANALYSIS
</div>

<h1>See Beyond the Image.</h1>

<p>
AI-assisted diabetic retinopathy classification
using retinal fundus image analysis.
</p>

<div style="color:#aeece4;font-size:13px;margin-top:20px;">
FIVE DR CLASSES &nbsp; • &nbsp;
MACHINE LEARNING &nbsp; • &nbsp;
IMAGE FEATURES
</div>

</div>
""", unsafe_allow_html=True)


# =========================================================
# 8. MODEL PERFORMANCE OVERVIEW
# =========================================================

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


# =========================================================
# 9. IMAGE UPLOAD
# =========================================================

st.markdown(
    '<div class="section-title">01 — Retinal Image Analysis</div>',
    unsafe_allow_html=True
)

left, right = st.columns(
    [1.05, 0.95],
    gap="large"
)

with left:

    st.markdown('<div class="info-card">', unsafe_allow_html=True)

    st.subheader("Upload Fundus Image")

    st.write(
        "Upload a retinal fundus image in JPG, JPEG or PNG format."
    )

    uploaded_file = st.file_uploader(
        "Choose retinal image",
        type=["jpg", "jpeg", "png"]
    )

    image = None
    image_hash = None

    if uploaded_file is not None:

        file_bytes = uploaded_file.getvalue()

        image_hash = hashlib.sha256(
            file_bytes
        ).hexdigest()

        image = Image.open(
            uploaded_file
        ).convert("RGB")

        st.image(
            image,
            caption="Uploaded Retinal Image",
            use_container_width=True
        )

        st.caption(
            f"Image dimensions: {image.width} × {image.height}"
        )

    st.markdown('</div>', unsafe_allow_html=True)


# =========================================================
# 10. PREDICTION
# =========================================================

with right:

    st.markdown('<div class="info-card">', unsafe_allow_html=True)

    st.subheader("AI Prediction")

    if uploaded_file is not None:

        analyze = st.button(
            "Analyze Retinal Image",
            type="primary",
            use_container_width=True
        )

        if analyze:

            # Remove previous result before new analysis
            st.session_state.pop(
                "analysis_result",
                None
            )

            try:

                with st.spinner("Analyzing retinal image..."):

                    model, hog_cfg, color_cfg, glcm_cfg = load_model()

                    features = extract_features(
                        image,
                        hog_cfg,
                        color_cfg,
                        glcm_cfg
                    )

                    # Actual model prediction
                    raw_prediction = model.predict(features)[0]

                    prediction = int(raw_prediction)

                    # Class labels
                    model_classes = [
                        int(c) for c in model.classes_
                    ]

                    # Exact probabilities
                    probabilities = None

                    if hasattr(model, "predict_proba"):

                        probabilities = model.predict_proba(
                            features
                        )[0]

                    if prediction not in dr_info:

                        raise ValueError(
                            f"Unexpected model class: {prediction}"
                        )

                    # Save results
                    st.session_state["analysis_result"] = {

                        "image_hash": image_hash,

                        "prediction": prediction,

                        "model_classes": model_classes,

                        "probabilities": (
                            probabilities.tolist()
                            if probabilities is not None
                            else None
                        ),

                        "feature_count": int(features.shape[1]),

                        "feature_min": float(np.min(features)),

                        "feature_max": float(np.max(features)),

                        "feature_mean": float(np.mean(features)),

                        "feature_std": float(np.std(features))
                    }

            except Exception as e:

                st.error(f"Analysis failed: {str(e)}")

    else:

        st.info("Upload an image to start analysis.")

    # -----------------------------------------------------
    # DISPLAY RESULT FOR CURRENT IMAGE ONLY
    # -----------------------------------------------------

    result = st.session_state.get("analysis_result")

    if (
        result is not None
        and result["image_hash"] == image_hash
    ):

        prediction = result["prediction"]

        name, description = dr_info[prediction]

        st.markdown(f"""
        <div class="result-card">

        <div style="color:#527b79;font-size:12px;
        font-weight:700;">
        MODEL PREDICTION
        </div>

        <div style="font-size:34px;font-weight:800;
        color:#087e75;">
        DR{prediction} — {name}
        </div>

        <p style="color:#526879;">
        {description}
        </p>

        </div>
        """, unsafe_allow_html=True)

        st.warning(
            "This is a model prediction, not a medical diagnosis. "
            "The model has limited test performance and is not clinically validated."
        )

        # =================================================
        # 11. DEBUG PANEL
        # =================================================

        with st.expander(
            "DEBUG — Model Diagnostic Details",
            expanded=True
        ):

            st.write("### Raw Prediction")

            st.code(str(prediction))

            st.write("### Model Classes")

            st.write(result["model_classes"])

            st.write("### Extracted Feature Count")

            st.write(result["feature_count"])

            st.write("### Feature Summary")

            st.json({

                "minimum": round(
                    result["feature_min"], 6
                ),

                "maximum": round(
                    result["feature_max"], 6
                ),

                "mean": round(
                    result["feature_mean"], 6
                ),

                "standard_deviation": round(
                    result["feature_std"], 6
                )
            })

            # ---------------------------------------------
            # EXACT CLASS PROBABILITIES
            # ---------------------------------------------

            st.write("### Exact Class Probabilities")

            if result["probabilities"] is not None:

                probability_dict = {

                    f"DR{class_id}": round(
                        float(probability), 6
                    )

                    for class_id, probability in zip(
                        result["model_classes"],
                        result["probabilities"]
                    )
                }

                # Clear numeric display
                st.json(probability_dict)

                # Table display
                probability_table = pd.DataFrame({

                    "Class": list(probability_dict.keys()),

                    "Probability": list(
                        probability_dict.values()
                    )
                })

                st.dataframe(
                    probability_table,
                    hide_index=True,
                    use_container_width=True
                )

                # Highest probability
                highest_index = int(
                    np.argmax(result["probabilities"])
                )

                highest_class = result["model_classes"][
                    highest_index
                ]

                st.write("### Highest Probability Class")

                st.success(
                    f"DR{highest_class}"
                )

                # Probability bar chart
                st.bar_chart(
                    probability_table.set_index("Class")
                )

            else:

                st.info(
                    "The loaded model does not support predict_proba()."
                )

            st.caption(
                "Probabilities are model outputs, not medically "
                "calibrated confidence scores."
            )

    elif uploaded_file is not None:

        st.info(
            "Click Analyze Retinal Image to generate a new prediction."
        )

    st.markdown('</div>', unsafe_allow_html=True)


# =========================================================
# 12. DR CLASSIFICATION GUIDE
# =========================================================

st.markdown(
    '<div class="section-title">02 — DR Classification Guide</div>',
    unsafe_allow_html=True
)

class_cols = st.columns(5)

for i, col in enumerate(class_cols):

    with col:

        name, description = dr_info[i]

        st.markdown(f"""
        <div class="info-card" style="min-height:160px;">

        <div style="font-size:25px;font-weight:800;color:#087e91;">
        DR{i}
        </div>

        <b style="color:#17344d;">{name}</b>

        <p style="font-size:12px;color:#718096;">
        {description}
        </p>

        </div>
        """, unsafe_allow_html=True)


# =========================================================
# 13. MODEL METHODOLOGY
# =========================================================

st.markdown(
    '<div class="section-title">03 — Model & Methodology</div>',
    unsafe_allow_html=True
)

with st.expander("View AI Model Details"):

    st.markdown("""
    **Algorithm:** Random Forest Classifier

    **Feature Extraction:**

    - Color Histogram: 96 features
    - GLCM Texture: 24 features
    - HOG Structure: 6,084 features
    - Total: 6,204 features

    **Dataset:** FDR26 retinal fundus image dataset.

    **Task:** Five-class diabetic retinopathy classification.
    """)


# =========================================================
# 14. TEST PERFORMANCE
# =========================================================

with st.expander("View Final Test Performance"):

    st.write("Final evaluation results:")

    st.write("**Test Accuracy:** 36.52%")

    st.write("**Macro F1-score:** 0.3442")

    st.write("**Weighted F1-score:** 0.3505")

    st.write("**Test Samples:** 460")

    st.warning(
        "DR2 recall was 8.14%, indicating weak detection "
        "performance for this class."
    )


# =========================================================
# 15. ABOUT PROJECT
# =========================================================

with st.expander("About RetinaSight AI"):

    st.markdown("""
    # RetinaSight AI

    **Tagline:** See Beyond the Image.

    RetinaSight AI is an academic AI research project
    for retinal fundus image classification.

    It explores machine learning techniques for
    five-class diabetic retinopathy classification.

    ### Technologies

    - Python
    - Streamlit
    - OpenCV
    - Scikit-learn
    - Scikit-image
    - NumPy
    - Pandas
    """)


# =========================================================
# 16. README DOCUMENTATION
# =========================================================

with st.expander("README — Project Documentation"):

    st.markdown("""
    # RetinaSight AI

    **See Beyond the Image.**

    ### Project Objective

    Explore automated five-class diabetic retinopathy
    classification using retinal fundus images.

    ### Classes

    - DR0: No DR
    - DR1: Mild
    - DR2: Moderate
    - DR3: Severe
    - DR4: Proliferative

    ### Feature Extraction

    - Color Histogram
    - Gray-Level Co-occurrence Matrix
    - Histogram of Oriented Gradients

    ### Model

    Random Forest Classifier.

    ### Limitations

    This research prototype has limited test performance
    and is not clinically validated.
    """)


# =========================================================
# 17. MEDICAL DISCLAIMER
# =========================================================

st.markdown("---")

st.error("""
**MEDICAL DISCLAIMER**

RetinaSight AI is an academic research prototype.
It is not a medical device and must not be used for
diagnosis, treatment decisions, or replacing an eye-care
professional. Consult a qualified eye-care professional
for clinical evaluation.
""")


# =========================================================
# 18. FOOTER
# =========================================================

st.markdown("""
<div style="text-align:center;padding:20px;color:#64748b;">

<b style="color:#102b46;">RETINASIGHT AI</b>

<p>See Beyond the Image.</p>

<small>
Academic AI Research Prototype · Not for clinical diagnosis
</small>

</div>
""", unsafe_allow_html=True)
