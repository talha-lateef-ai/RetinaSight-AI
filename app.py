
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
