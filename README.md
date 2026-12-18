
# RetinaSight AI
### See Beyond the Image.

AI-powered diabetic retinopathy classification using retinal fundus images and machine learning.

## Overview

RetinaSight AI is an academic research prototype that explores automated five-class diabetic retinopathy (DR) classification from retinal fundus images.

The application allows users to upload a retinal image and receive a predicted DR grade through a trained Random Forest classifier.

## DR Classification

| Class | Description |
|---|---|
| DR0 | No Diabetic Retinopathy |
| DR1 | Mild |
| DR2 | Moderate |
| DR3 | Severe |
| DR4 | Proliferative |

## Key Features

- Single-page interactive web interface
- Retinal fundus image upload
- Automated feature extraction
- Five-class DR prediction
- Model performance information
- Project methodology and documentation

## Technology Stack

- Python
- Streamlit
- Scikit-learn
- OpenCV
- Scikit-image
- NumPy
- Pandas
- Pillow

## Machine Learning Methodology

**Selected model:** Random Forest Classifier with balanced subsample class weighting.

### Feature Extraction

| Feature Group | Number of Features |
|---|---:|
| Color Histogram | 96 |
| GLCM Texture | 24 |
| HOG Structure | 6,084 |
| **Total** | **6,204** |

The deployment feature extraction settings are reconstructed candidate settings. The original feature extraction implementation was not available for exact verification.

## Dataset

The project uses the FDR26 retinal fundus image dataset.

The processed dataset contains 2,999 matched image records across five DR classes.

## Final Test Performance

Evaluation was performed on 460 test samples.

| Metric | Result |
|---|---:|
| Accuracy | 36.52% |
| Macro F1-score | 0.3442 |
| Weighted F1-score | 0.3505 |

### Class-wise F1 Scores

| Class | F1-score |
|---|---:|
| DR0 | 0.3724 |
| DR1 | 0.4876 |
| DR2 | 0.1239 |
| DR3 | 0.3043 |
| DR4 | 0.4329 |

## Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/RetinaSight-AI.git
cd RetinaSight-AI
