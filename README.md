# 🛡️ AI Scam Intelligence Platform with Explainable AI

An AI-powered scam detection platform that identifies potentially fraudulent and phishing attempts across **Emails, SMS/WhatsApp Messages, and URLs** using Machine Learning, Natural Language Processing, and Explainable AI (XAI).

The platform not only predicts whether an input is legitimate or suspicious but also provides risk assessment, explanations, and actionable recommendations to help users understand potential threats.

## 📌 1. Project Overview

With the increasing number of online scams and phishing attacks, identifying fraudulent messages and malicious URLs has become a major challenge.

Traditional detection systems often provide only a binary prediction without explaining why an input is classified as suspicious.

The **AI Scam Intelligence Platform** addresses this limitation by combining machine learning-based detection with Explainable AI techniques.

The system analyzes user-provided inputs, predicts their legitimacy, evaluates the associated risk, and provides explanations and recommendations.

## 🎯 2. Objectives

- Detect fraudulent and suspicious emails.
- Identify scam messages received through SMS and WhatsApp text.
- Detect potentially malicious and phishing URLs.
- Generate risk assessments for detected threats.
- Provide explainable predictions using XAI techniques.
- Offer recommendations to help users respond safely to suspicious inputs.
- Improve transparency and understandability in AI-based scam detection.

## 🚀 3. Key Features

### 📧 Email Scam Detection
- Analyzes email content.
- Uses a trained Machine Learning model.
- Classifies emails as Safe or Suspicious.
- Provides detection results and explanations.

### 💬 SMS / WhatsApp Text Detection
- Analyzes message content.
- Identifies suspicious patterns commonly associated with scams.
- Uses a trained classification model.
- Provides prediction and risk-related information.

### 🔗 URL Phishing Detection
- Analyzes submitted URLs.
- Uses character-level TF-IDF feature extraction.
- Uses a Logistic Regression classification model.
- Predicts whether a URL is Phishing or Legitimate.
- Integrates Explainable AI for model interpretation.

### 🧠 Explainable AI (XAI)
- Helps explain model predictions.
- Provides insights into factors influencing classification.
- Improves transparency and interpretability.

### ⚠️ Risk Assessment
- Evaluates the potential risk associated with an input.
- Provides risk-related information based on detection results.

### 💡 Recommendations
- Provides suggestions based on the detection outcome.
- Helps users understand appropriate precautions when suspicious content is detected.

## 🏗️ 4. System Architecture

The platform follows a frontend-backend architecture.

1. **User Input:** The user submits an email, SMS/WhatsApp message, or URL.
2. **Input Processing:** The input is processed according to its type.
3. **Machine Learning Models:** The corresponding trained model analyzes the input.
4. **Prediction:** The system generates a classification result.
5. **Explainability:** XAI components help interpret the prediction.
6. **Risk Assessment:** The system evaluates the potential threat.
7. **Recommendations:** The platform provides relevant suggestions.
8. **Result Display:** The final analysis is displayed through the user interface.

## 🛠️ 5. Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Frontend | Streamlit |
| Backend | FastAPI |
| Machine Learning | Scikit-learn |
| NLP | TF-IDF |
| Explainable AI | SHAP / XAI components |
| Model Storage | Joblib |
| Data Processing | NumPy, Pandas |
| Development Tools | VS Code, Jupyter Notebook |
| Version Control | Git and GitHub |

## 📂 6. Project Structure

```text
AI-Scam-Intelligence-Platform/
│
├── app.py
├── README.md
├── requirements.txt
│
├── backend/
│   └── main.py
│
├── models/
│   ├── email_model.joblib
│   ├── sms_model.joblib
│   ├── final_url_phishing_model.joblib
│   └── url_shap_background.npz
│
├── notebooks/
│   ├── email_model(code).ipynb
│   ├── sms_model(code).ipynb
│   └── URL_Phishing_Detection_XAI.ipynb
│
├── src/
│   ├── explainability.py
│   ├── recommendations.py
│   ├── risk_assessment.py
│   └── url_xai.py
│
├── docs/
│   └── README_URL_XAI_INTEGRATION.md
│
├── test_email_model.py
└── test_sms_model.py
```

## ⚙️ 7. Installation and Setup

### Prerequisites

- Python installed
- Git installed
- VS Code or any Python IDE

### Step 1: Clone the Repository

```bash
git clone https://github.com/Harshithaa0717793/AI-Scam-Intelligence-Platform.git
```

### Step 2: Navigate to the Project Directory

```bash
cd AI-Scam-Intelligence-Platform
```

### Step 3: Create a Virtual Environment

```bash
python -m venv .venv
```

### Step 4: Activate the Virtual Environment

Windows:

```bash
.venv\Scripts\activate
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Run the Application

```bash
streamlit run app.py
```

The Streamlit application will open in your browser.

## 🧪 8. Testing

The project includes test files for email and SMS detection.

Run the tests using:

```bash
python test_email_model.py
```

```bash
python test_sms_model.py
```

## 📊 9. Expected Output

The platform provides:

- Input analysis for emails, SMS/WhatsApp messages, and URLs.
- Safe or suspicious classification results.
- Risk assessment.
- Explainable AI insights.
- Recommendations based on the analysis.

## 🌟 10. Advantages

- Supports multiple scam detection input types in one platform.
- Combines Machine Learning with Explainable AI.
- Provides more transparency than prediction-only systems.
- Includes risk assessment and recommendations.
- Offers a user-friendly interface.
- Can be extended to support additional scam detection methods.

## 🔮 11. Future Enhancements

- Integration of additional scam detection datasets.
- Improved detection accuracy through model optimization.
- Real-time URL threat intelligence integration.
- Browser extension for detecting suspicious URLs.
- Support for additional languages.
- Enhanced explainability and visualization.
- Expansion to additional communication channels.

## 👩‍💻 12. Project Information

**Project Name:** AI Scam Intelligence Platform with Explainable AI

**Domain:** Artificial Intelligence, Machine Learning, Natural Language Processing and Cybersecurity

**Application Areas:** Email Scam Detection, SMS/WhatsApp Scam Detection and URL Phishing Detection

---

*This project aims to make digital communication safer by combining intelligent scam detection with transparent and explainable AI.*