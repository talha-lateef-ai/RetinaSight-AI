
import streamlit as st
import numpy as np
import pandas as pd
import cv2
import joblib
import json
import os
import hashlib

from io import BytesIO
from PIL import Image, UnidentifiedImageError
from skimage.feature import hog, graycomatrix, graycoprops


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="RetinaSight AI",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="collapsed"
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
    padding-bottom: 3rem;
}

.hero {
    background: linear-gradient(120deg, #091b35, #123d61, #087e8b);
    padding: 42px;
    border-radius: 22px;
    color: white;
    margin-bottom: 28px;
}

.hero h1 {
    font-size: 42px;
    font-weight: 800;
    color: white;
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

.section-title {
    color: #102b46;
    font-size: 25px;
    font-weight: 800;
    margin-top: 30px;
    margin-bottom: 15px;
}

div[data-testid="stFileUploader"] {
    background: #ffffff;
    border: 1px dashed #8ba9bd;
    border-radius: 14px;
    padding: 15px;
}

.result-card {
    background: linear-gradient(135deg, #e8f8f5, #ffffff);
    border: 1px solid #b9e8df;
    padding: 25px;
    border-radius: 18px;
}

.info-card {
    background: white;
    border: 1px solid #e4ebf2;
    padding: 20px;
    border-radius: 16px;
    margin-bottom: 12px;
}

.small-note {
    color: #718096;
    font-size: 12px;
}

.footer {
    text-align: center;
    padding: 25px;
    color: #64748b;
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

    hog_path = os.path.join(
        BASE_DIR,
        "hog_candidate_config.json"
    )

    color_path = os.path.join(
        BASE_DIR,
        "color_histogram_candidate_config.json"
    )

    glcm_path = os.path.join(
        BASE_DIR,
        "glcm_candidate_config.json"
    )

    required_files = [
        model_path,
        hog_path,
        color_path,
        glcm_path
    ]

    for path in required_files:

        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Required file not found: {os.path.basename(path)}"
            )

    model = joblib.load(model_path)

    with open(hog_path, "r") as f:
        hog_config = json.load(f)

    with open(color_path, "r") as f:
        color_config = json.load(f)

    with open(glcm_path, "r") as f:
        glcm_config = json.load(f)

    return (
        model,
        hog_config,
        color_config,
        glcm_config
    )


# =========================================================
# 4. FEATURE EXTRACTION
# =========================================================

def extract_features(
    image,
    hog_cfg,
    color_cfg,
    glcm_cfg
):

    # Convert image into RGB
    rgb = np.array(
        image.convert("RGB"),
        dtype=np.uint8
    )

    # Convert RGB to grayscale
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

        color_features.extend(
            hist.tolist()
        )

    # -----------------------------------------------------
    # B. IMAGE RESIZING
    # -----------------------------------------------------

    image_size = tuple(
        glcm_cfg["image_size"]
    )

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

        glcm_features.extend(
            values.tolist()
        )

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
    # E. COMBINE FEATURES
    # -----------------------------------------------------

    features = np.concatenate([
        np.asarray(color_features, dtype=np.float64),
        np.asarray(glcm_features, dtype=np.float64),
        np.asarray(hog_features, dtype=np.float64)
    ])

    # Validate feature dimensions
    if len(color_features) != 96:
        raise ValueError(
            f"Expected 96 color features, got {len(color_features)}"
        )

    if len(glcm_features) != 24:
        raise ValueError(
            f"Expected 24 GLCM features, got {len(glcm_features)}"
        )

    if len(hog_features) != 6084:
        raise ValueError(
            f"Expected 6084 HOG features, got {len(hog_features)}"
        )

    if len(features) != 6204:
        raise ValueError(
            f"Expected 6204 total features, got {len(features)}"
        )

    if not np.isfinite(features).all():
        raise ValueError(
            "Non-finite feature values detected."
        )

    return features.reshape(1, -1)


# =========================================================
# 5. DR CLASS INFORMATION
# =========================================================

dr_info = {

    0: {
        "name": "No DR",
        "description": "No visible diabetic retinopathy signs."
    },

    1: {
        "name": "Mild",
        "description": "Mild non-proliferative diabetic retinopathy."
    },

    2: {
        "name": "Moderate",
        "description": "Moderate non-proliferative diabetic retinopathy."
    },

    3: {
        "name": "Severe",
        "description": "Severe non-proliferative diabetic retinopathy."
    },

    4: {
        "name": "Proliferative",
        "description": "Proliferative diabetic retinopathy."
    }
}


# =========================================================
# 6. HEADER
# =========================================================

st.markdown("""
<div style="
display:flex;
justify-content:space-between;
align-items:center;
padding:10px 0 22px 0;
">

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

<div style="
color:#66e1d0;
font-size:12px;
font-weight:700;
letter-spacing:3px;
">
INTELLIGENT RETINAL IMAGE ANALYSIS
</div>

<h1>See Beyond the Image.</h1>

<p>
AI-assisted diabetic retinopathy classification
using retinal fundus image analysis.
</p>

<div style="
color:#aeece4;
font-size:13px;
margin-top:20px;
">
FIVE DR CLASSES &nbsp; • &nbsp;
MACHINE LEARNING &nbsp; • &nbsp;
IMAGE FEATURES
</div>

</div>
""", unsafe_allow_html=True)


# =========================================================
# 8. MODEL PERFORMANCE
# =========================================================

st.markdown(
    '<div class="section-title">Model Performance</div>',
    unsafe_allow_html=True
)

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

image = None
image_hash = None
uploaded_file = None

with left:

    st.markdown("### Upload Fundus Image")

    st.write(
        "Choose a retinal fundus image in JPG, JPEG or PNG format."
    )

    # File uploader is kept outside HTML wrappers
    uploaded_file = st.file_uploader(
        "Choose retinal image",
        type=["jpg", "jpeg", "png"],
        key="retinal_image_uploader"
    )

    if uploaded_file is not None:

        try:

            file_bytes = uploaded_file.getvalue()

            image_hash = hashlib.sha256(
                file_bytes
            ).hexdigest()

            # Open image safely from uploaded bytes
            image = Image.open(
                BytesIO(file_bytes)
            )

            # Verify image file
            image.verify()

            # Reopen after verification
            image = Image.open(
                BytesIO(file_bytes)
            ).convert("RGB")

            st.success(
                "Image uploaded successfully!"
            )

            st.image(
                image,
                caption="Uploaded Retinal Fundus Image",
                use_container_width=True
            )

            st.caption(
                f"Image dimensions: {image.width} × {image.height}"
            )

            st.caption(
                f"File size: {len(file_bytes) / (1024 * 1024):.2f} MB"
            )

        except (
            UnidentifiedImageError,
            OSError,
            ValueError
        ) as e:

            st.error(
                f"Unable to read this image: {str(e)}"
            )

            image = None
            image_hash = None

    else:

        st.info(
            "Please select an image to start analysis."
        )


# =========================================================
# 10. PREDICTION
# =========================================================

with right:

    st.markdown("### AI Prediction")

    if image is not None:

        analyze = st.button(
            "Analyze Retinal Image",
            type="primary",
            use_container_width=True,
            key="analyze_button"
        )

        if analyze:

            st.session_state.pop(
                "analysis_result",
                None
            )

            try:

                with st.spinner(
                    "Extracting features and analyzing image..."
                ):

                    model, hog_cfg, color_cfg, glcm_cfg = load_model()

                    features = extract_features(
                        image,
                        hog_cfg,
                        color_cfg,
                        glcm_cfg
                    )

                    # Check model input dimensions
                    if hasattr(model, "n_features_in_"):

                        if features.shape[1] != model.n_features_in_:
                            raise ValueError(
                                "Feature dimensions do not match model input."
                            )

                    # Predict class
                    raw_prediction = model.predict(
                        features
                    )[0]

                    prediction = int(
                        raw_prediction
                    )

                    if prediction not in dr_info:
                        raise ValueError(
                            f"Unexpected prediction: {prediction}"
                        )

                    model_classes = [
                        int(c) for c in model.classes_
                    ]

                    probabilities = None

                    if hasattr(model, "predict_proba"):

                        probabilities = model.predict_proba(
                            features
                        )[0]

                    # Save result
                    st.session_state["analysis_result"] = {

                        "image_hash": image_hash,

                        "prediction": prediction,

                        "model_classes": model_classes,

                        "probabilities": (
                            probabilities.tolist()
                            if probabilities is not None
                            else None
                        ),

                        "feature_count": int(
                            features.shape[1]
                        ),

                        "feature_min": float(
                            np.min(features)
                        ),

                        "feature_max": float(
                            np.max(features)
                        ),

                        "feature_mean": float(
                            np.mean(features)
                        ),

                        "feature_std": float(
                            np.std(features)
                        )
                    }

            except Exception as e:

                st.error(
                    f"Analysis failed: {str(e)}"
                )

    else:

        st.info(
            "Upload a valid retinal image before analysis."
        )


    # -----------------------------------------------------
    # DISPLAY RESULT
    # -----------------------------------------------------

    result = st.session_state.get(
        "analysis_result"
    )

    if (
        result is not None
        and result["image_hash"] == image_hash
        and image_hash is not None
    ):

        prediction = result["prediction"]

        name = dr_info[prediction]["name"]

        description = dr_info[prediction]["description"]

        st.markdown(f"""
        <div class="result-card">

        <div style="
        color:#527b79;
        font-size:12px;
        font-weight:700;
        ">
        MODEL PREDICTION
        </div>

        <div style="
        font-size:32px;
        font-weight:800;
        color:#087e75;
        margin-top:8px;
        ">
        DR{prediction} — {name}
        </div>

        <p style="color:#526879;">
        {description}
        </p>

        </div>
        """, unsafe_allow_html=True)

        st.warning(
            "This is an experimental model prediction, not a medical diagnosis. "
            "The model has limited test performance and is not clinically validated."
        )

        # -------------------------------------------------
        # PROBABILITY DISPLAY
        # -------------------------------------------------

        probabilities = result["probabilities"]

        if probabilities is not None:

            st.markdown("#### Class Probability Distribution")

            probability_table = pd.DataFrame({

                "Class": [
                    f"DR{c}"
                    for c in result["model_classes"]
                ],

                "Probability": [
                    float(p)
                    for p in probabilities
                ]
            })

            probability_table["Percentage"] = (
                probability_table["Probability"] * 100
            )

            st.dataframe(
                probability_table[
                    ["Class", "Percentage"]
                ].style.format({
                    "Percentage": "{:.2f}%"
                }),
                hide_index=True,
                use_container_width=True
            )

            st.bar_chart(
                probability_table.set_index("Class")[
                    "Probability"
                ]
            )

            st.caption(
                "Probabilities are model outputs and are not medically "
                "calibrated confidence scores."
            )

        # -------------------------------------------------
        # DEBUG PANEL
        # -------------------------------------------------

        with st.expander(
            "Technical Diagnostics",
            expanded=False
        ):

            st.write("**Raw prediction:**", prediction)

            st.write(
                "**Model classes:**",
                result["model_classes"]
            )

            st.write(
                "**Extracted features:**",
                result["feature_count"]
            )

            st.json({

                "feature_min": round(
                    result["feature_min"], 6
                ),

                "feature_max": round(
                    result["feature_max"], 6
                ),

                "feature_mean": round(
                    result["feature_mean"], 6
                ),

                "feature_std": round(
                    result["feature_std"], 6
                )
            })


# =========================================================
# 11. DR CLASSIFICATION GUIDE
# =========================================================

st.markdown(
    '<div class="section-title">02 — DR Classification Guide</div>',
    unsafe_allow_html=True
)

class_cols = st.columns(5)

for i, col in enumerate(class_cols):

    with col:

        name = dr_info[i]["name"]

        description = dr_info[i]["description"]

        st.markdown(f"""
        <div class="info-card" style="min-height:175px;">

        <div style="
        font-size:25px;
        font-weight:800;
        color:#087e91;
        ">
        DR{i}
        </div>

        <b style="color:#17344d;">
        {name}
        </b>

        <p style="
        font-size:12px;
        color:#718096;
        ">
        {description}
        </p>

        </div>
        """, unsafe_allow_html=True)


# =========================================================
# 12. MODEL METHODOLOGY
# =========================================================

st.markdown(
    '<div class="section-title">03 — Model & Methodology</div>',
    unsafe_allow_html=True
)

with st.expander("View AI Model Details"):

    st.markdown("""
    **Algorithm:** Random Forest Classifier

    **Dataset:** FDR26 retinal fundus image dataset.

    **Classification:** Five DR severity classes.

    ### Feature Extraction

    | Feature | Dimensions |
    |---|---:|
    | Color Histogram | 96 |
    | GLCM Texture | 24 |
    | HOG Structure | 6,084 |
    | **Total** | **6,204** |

    ### Technologies

    - Python
    - OpenCV
    - Scikit-image
    - NumPy
    - Scikit-learn
    - Streamlit
    """)


# =========================================================
# 13. TEST PERFORMANCE
# =========================================================

with st.expander("View Final Test Performance"):

    st.write("### Random Forest — Test Results")

    performance = pd.DataFrame({

        "Metric": [
            "Test Accuracy",
            "Macro F1-score",
            "Weighted F1-score",
            "Test Samples"
        ],

        "Value": [
            "36.52%",
            "0.3442",
            "0.3505",
            "460"
        ]
    })

    st.dataframe(
        performance,
        hide_index=True,
        use_container_width=True
    )

    st.warning(
        "DR2 recall was 8.14%. This indicates weak detection "
        "performance for the moderate DR class."
    )


# =========================================================
# 14. ABOUT PROJECT
# =========================================================

with st.expander("About RetinaSight AI"):

    st.markdown("""
    # RetinaSight AI

    **See Beyond the Image.**

    RetinaSight AI is an academic artificial intelligence
    research prototype for five-class diabetic retinopathy
    classification using retinal fundus images.

    ### Project Objective

    Explore traditional machine learning methods
    for automated retinal image classification.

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
# 15. README DOCUMENTATION
# =========================================================

with st.expander("README — Project Documentation"):

    st.markdown("""
    # RetinaSight AI

    **See Beyond the Image.**

    ### Project Objective

    Five-class diabetic retinopathy classification
    using retinal fundus images.

    ### Classification Classes

    - DR0: No DR
    - DR1: Mild
    - DR2: Moderate
    - DR3: Severe
    - DR4: Proliferative

    ### Feature Extraction

    - Color Histogram
    - Gray-Level Co-occurrence Matrix
    - Histogram of Oriented Gradients

    ### Machine Learning Model

    Random Forest Classifier.

    ### Limitations

    This project is an experimental research prototype.
    It has limited test performance and is not clinically validated.
    """)


# =========================================================
# 16. MEDICAL DISCLAIMER
# =========================================================

st.markdown("---")

st.error("""
**MEDICAL DISCLAIMER**

RetinaSight AI is an academic research prototype.

It is not a medical device and must not be used for
diagnosis, treatment decisions, or replacing an eye-care
professional.

Consult a qualified eye-care professional for clinical evaluation.
""")


# =========================================================
# 17. FOOTER
# =========================================================

st.markdown("""
<div class="footer">

<b style="color:#102b46;">
RETINASIGHT AI
</b>

<p>See Beyond the Image.</p>

<small>
Academic AI Research Prototype · Not for clinical diagnosis
</small>

</div>
""", unsafe_allow_html=True)
