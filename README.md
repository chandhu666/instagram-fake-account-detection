# InstaShield AI: Instagram Fake Account & Bot Detection Platform 🛡️🤖

[![Python](https://img.shields.io/badge/Python-3.10-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Flask-3.1-000000?style=flat&logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.7-F7931E?style=flat&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Chart.js](https://img.shields.io/badge/Chart.js-4.4-FF6384?style=flat&logo=chart.js&logoColor=white)](https://www.chartjs.org/)

An enterprise-grade Machine Learning system and interactive web platform designed to detect fraudulent Instagram accounts, automated spam bots, and fake profiles in real-time. Built with **Flask**, **Random Forest / Gradient Boosting Ensembles**, **Explainable AI (XAI)**, and a modern **Glassmorphism UI Dashboard**.

---

## 🎯 Resume Bullet Points (Copy & Paste to Resume)

If you are adding this project to your Software Engineering or Data Science resume, use these quantified bullet points:

- **End-to-End ML Architecture**: Built a high-accuracy ensemble classification pipeline (Random Forest & Gradient Boosting) to detect automated Instagram spam bots with **96.3% Accuracy** and a **0.9934 ROC-AUC** score.
- **Explainable AI (XAI)**: Implemented feature attribution algorithms providing human-readable explanations for individual prediction risks based on follower ratios, username digit density, and profile completeness.
- **Production Flask Backend**: Developed a modular Flask backend providing RESTful API endpoints (`/api/v1/predict`), CSV batch upload handlers, and automated sample dataset generators.
- **Interactive Web Dashboard**: Designed a glassmorphism dark-mode UI (HTML5, Vanilla CSS3, JS, Chart.js) featuring real-time risk gauges, interactive ROC curves, confusion matrix visualizers, and exportable batch CSV reports.

---

## 🚀 Key Features

### 1. ⚡ Live Account Authenticity Predictor
- Input account parameters (Followers, Following, Post Count, Bio Length, Username Digit Ratio, Avatar presence, etc.).
- Instant AI evaluation with 1-click **Preset Loaders** ("Bot Account Pattern", "Genuine User Pattern").
- **Explainable AI (XAI)** breakdown detailing *why* an account was flagged (e.g. *Mass following signature*, *High digit username ratio*).

### 2. 📁 Batch CSV Account Audit
- Drag-and-drop CSV file uploader capable of auditing hundreds of profiles concurrently.
- Instant calculation of batch bot ratio %, fake count, genuine count, and preview table.
- Downloadable exportable CSV report containing predicted risk labels and probability confidence scores.

### 3. 📊 Interactive Model Performance Analytics
- Real-time Chart.js visualizers rendering ROC-AUC Curves, Confusion Matrices, and Feature Importance bar charts.
- Detailed metrics breakdown: **Accuracy (96.33%)**, **Precision (95.72%)**, **Recall (97.00%)**, **F1 Score (96.36%)**.

### 4. 🔌 Developer REST API
- Programmatic JSON API endpoint (`/api/v1/predict`) for third-party integration into social media compliance or security tooling.

---

## 🏗️ System Architecture

```
ml project/
│── app.py                    # Flask application & route handlers
│── train_model.py            # Dataset generation, feature engineering & model training
│── requirements.txt          # Project Python dependencies
│── README.md                 # Resume documentation & setup guide
│
├── model/
│   ├── fake_account_model.pkl # Trained Random Forest model binary
│   ├── scaler.pkl            # StandardScaler normalization binary
│   └── model_metrics.json    # Model evaluation metrics & ROC coordinates
│
├── utils/
│   └── predictor.py          # Prediction engine with Explainable AI (XAI) logic
│
├── static/
│   ├── css/
│   │   └── style.css         # Modern dark-mode Glassmorphism design system
│   └── js/
│       ├── app.js            # Main application UI controller & AJAX handlers
│       └── dashboard.js      # Chart.js initialization for ROC & Feature Importance
│
└── templates/
    └── index.html            # Main SPA Dashboard
```

---

## 💻 Local Setup & Installation

### 1. Clone & Set Up Directory
```bash
git clone https://github.com/sammu78/instagram-fake-account-detection.git
cd instagram-fake-account-detection
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Train Machine Learning Pipeline
```bash
python train_model.py
```
*Output: Generates `fake_account_model.pkl`, `scaler.pkl`, `model_metrics.json`, and sample test CSV at `data/sample_test_accounts.csv`.*

### 4. Run Flask Server
```bash
python app.py
```
*Access the web dashboard in your browser at:* `http://127.0.0.1:5000`

---

## 🔌 API Documentation

### Single Prediction Endpoint
- **URL**: `POST /api/v1/predict`
- **Content-Type**: `application/json`

#### Request Payload
```json
{
  "profile_pic": 0,
  "nums_length_username": 0.65,
  "fullname_words": 0,
  "nums_length_fullname": 0.40,
  "name_equals_username": 1,
  "bio_length": 2,
  "external_url": 1,
  "private_account": 0,
  "posts_count": 1,
  "followers_count": 45,
  "following_count": 3200
}
```

#### Response Payload
```json
{
  "api_version": "v1.0",
  "confidence_score_%": 98.4,
  "is_fake": true,
  "prediction": "Fake Account",
  "risk_classification": "HIGH RISK (FAKE BOT)",
  "status": "success",
  "explanations": [
    {
      "description": "User follows significantly more accounts than followers (ratio: 0.01). Typical mass-following bot signature.",
      "factor": "High Following to Follower Ratio",
      "impact": "Suspicious",
      "weight": 0.25
    }
  ]
}
```

---

## 🛠️ Tech Stack & Technologies Used
- **Backend Core**: Python 3.10, Flask 3.1, Jinja2
- **Machine Learning**: Scikit-Learn (Random Forest, Gradient Boosting, StandardScaler, Metrics), Joblib, NumPy, Pandas
- **Frontend & Visualization**: HTML5, Vanilla CSS3 (Glassmorphism), JavaScript (ES6+), Chart.js (v4.4)
- **Deployment & Tooling**: REST APIs, CSV Batch I/O Stream
