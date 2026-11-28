# URL Phishing Detection Model

## 1. Project Overview

This module detects potentially phishing URLs using Machine Learning and Explainable AI (XAI).

It accepts a raw URL as input and predicts whether it is Phishing or Legitimate.

## 2. Model Details

- **Algorithm:** Logistic Regression
- **Feature extraction:** Character-level TF-IDF
- **N-gram range:** (3, 5)
- **Maximum features:** 100,000
- **Decision threshold:** 0.3
- **Dataset:** UCI PhiUSIIL Phishing URL Dataset
- **XAI technique:** SHAP

## 3. Label Mapping

| Label | Meaning |
|---|---|
| 0 | Phishing |
| 1 | Legitimate |

## 4. Evaluation Results

Final test evaluation:

| Metric | Result |
|---|---:|
| Accuracy | 99.70% |
| Phishing Precision | 99.99% |
| Phishing Recall | 99.29% |
| Phishing F1-score | 99.65% |

Domain-based test evaluation:

| Metric | Result |
|---|---:|
| Accuracy | 99.64% |
| Phishing Precision | 100.00% |
| Phishing Recall | 99.15% |
| Phishing F1-score | 99.57% |

The domain-based test used separate training and testing domains, with zero shared domains reported.

## 5. Required Input

The model expects **one raw URL string**.

Example:

`https://www.google.com`

It does not require the other engineered dataset columns.

## 6. Model File

Filename: `final_url_phishing_model.joblib`

The package contains:

- Trained model
- Fitted TF-IDF vectorizer
- Label mapping
- Decision threshold

## 7. How to Load the Model

```python
import joblib

package = joblib.load("final_url_phishing_model.joblib")

model = package["model"]
vectorizer = package["vectorizer"]
label_mapping = package["label_mapping"]
threshold = package["threshold"]
```

## 8. How to Predict a URL

```python
url = "https://www.google.com"

url_vector = vectorizer.transform([url])

phishing_probability = model.predict_proba(url_vector)[0][0]

prediction = 0 if phishing_probability >= threshold else 1

print("Prediction:", label_mapping[prediction])
print("Phishing probability:", round(phishing_probability * 100, 2), "%")
```

## 9. Explainable AI

SHAP is used to explain the model's predictions by showing which character-level URL patterns contribute towards the Phishing or Legitimate classification.

The notebook includes SHAP explanations and visualizations.

## 10. Project Files

1. `URL_Phishing_Detection_XAI.ipynb` – Training, evaluation and SHAP implementation.
2. `final_url_phishing_model.joblib` – Final trained model package.
3. `README.md` – Model documentation.

## 11. Important Note

The model's predictions and probabilities are estimates, not guarantees that a website is safe or malicious. SHAP explains the model's reasoning, not the actual security status of a website.