# Smart Agriculture – Crop Recommendation System

A college machine learning project and interactive Streamlit web application that recommends suitable crops based on soil macronutrients and local climate conditions using a pre-trained Random Forest model.

## Project Overview

Choosing the right crop for a given soil and climate profile is an important agricultural decision. This project applies supervised machine learning to predict the most suitable crop from seven measurable soil and weather features and exposes the trained model through a clean green-and-white Streamlit dashboard.

> **Educational Note:** This is an educational machine learning project. Predictions are generated from patterns in the training dataset and do not represent guaranteed agricultural or agronomic advice.

## Dataset & Input Features

The trained model expects seven numerical input features in the following exact order:

| Feature Name | Description | Unit |
| --- | --- | --- |
| `N` | Nitrogen content ratio in soil | kg/ha |
| `P` | Phosphorus content ratio in soil | kg/ha |
| `K` | Potassium content ratio in soil | kg/ha |
| `temperature` | Ambient temperature | °C |
| `humidity` | Relative humidity | % |
| `ph` | Soil pH value | 0–14 scale |
| `rainfall` | Rainfall | mm |

The loaded model classifies inputs into **22 crop classes**:
`apple`, `banana`, `blackgram`, `chickpea`, `coconut`, `coffee`, `cotton`, `grapes`, `jute`, `kidneybeans`, `lentil`, `maize`, `mango`, `mothbeans`, `mungbean`, `muskmelon`, `orange`, `papaya`, `pigeonpeas`, `pomegranate`, `rice`, `watermelon`.

## Algorithms & Model Performance

Model training and evaluation were completed in Google Colab across three classification algorithms:

1. **K-Nearest Neighbors (KNN)**
2. **Random Forest**
3. **Extra Trees**

- **Best-Performing Model:** **Random Forest**
- **Test Accuracy (from evaluation):** **99.77%**
- **Saved Model Artifact:** `models/crop_recommendation_model.pkl` (loaded directly via `joblib` without retraining in the web app)

## Project Structure

```text
Smart_Crop_Recommendation/
├── .streamlit/
│   └── config.toml                  # Green & white Streamlit theme configuration
├── models/
│   └── crop_recommendation_model.pkl # Pre-trained Random Forest classifier
├── app.py                           # Streamlit web application
├── requirements.txt                 # Python dependencies
├── README.md                        # Project documentation
└── .gitignore                       # Git ignore rules
```

## Setup & Installation (Windows)

1. Open a terminal (PowerShell or Command Prompt) in the project directory:
   ```powershell
   cd C:\Users\CHERRY\Desktop\Smart_Crop_Recommendation
   ```

2. (Optional) Create and activate a virtual environment:
   ```powershell
   python -m venv venv
   .\venv\Scripts\activate
   ```

3. Install the required packages:
   ```powershell
   pip install -r requirements.txt
   ```

## How to Run the Application

Make sure `models/crop_recommendation_model.pkl` is present, then launch the Streamlit app with:

```powershell
python -m streamlit run app.py
```

*(If `streamlit` is on your system `PATH`, `streamlit run app.py` also works.)*

Streamlit will start a local web server and open the dashboard in your default browser (typically at `http://localhost:8501`).
