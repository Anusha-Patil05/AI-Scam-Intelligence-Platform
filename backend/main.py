
import sys
from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.recommendations import get_recommendation
from src.risk_assessment import assess_risk
from src.url_xai import explain_url

MODEL_DIR = BASE_DIR / "models"
URL_MODEL_PATH = MODEL_DIR / "final_url_phishing_model.joblib"
URL_BG_PATH = MODEL_DIR / "url_shap_background.npz"

# Load existing and URL trained models
try:
    email_model = joblib.load(MODEL_DIR / "email_model.joblib")
    sms_model = joblib.load(MODEL_DIR / "sms_model.joblib")

    # Load URL model package
    url_package = joblib.load(URL_MODEL_PATH)

    url_model = url_package["model"]
    url_vectorizer = url_package["vectorizer"]
    url_label_mapping = url_package["label_mapping"]
    url_threshold = float(url_package["threshold"])

except Exception as exc:
    raise RuntimeError(
        f"Could not load the trained models from {MODEL_DIR}: {exc}"
    ) from exc


app = FastAPI(
    title="AI Scam Intelligence Platform",
    description="AI scam detection API for Email, SMS/WhatsApp and URLs",
    version="1.1.0",
)


class ScanRequest(BaseModel):
    text: str = Field(min_length=1, description="Content to analyze")
    content_type: str = Field(
        default="Email",
        description="Email, SMS / WhatsApp Message or URL",
    )


@app.get("/")
def home():
    return {
        "message": "AI Scam Intelligence Platform backend is running!"
    }


@app.post("/scan")
def scan_text(request: ScanRequest):

    text = request.text.strip()

    if not text:
        raise HTTPException(
            status_code=400,
            detail="Please provide content to analyze.",
        )

    content_type = request.content_type.strip().lower()

    # EMAIL ANALYSIS
    if content_type == "email":

        model = email_model
        label = "Email"

        try:
            prediction = int(model.predict([text])[0])

        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail="The email model could not analyze this text.",
            ) from exc

        if prediction == 1:
            result = "Potentially Suspicious"
        elif prediction == 0:
            result = "Likely Legitimate"
        else:
            raise HTTPException(
                status_code=500,
                detail="The model returned an unexpected label.",
            )

        return {
            "project": "AI Scam Intelligence Platform",
            "content_type": label,
            "prediction": prediction,
            "result": result,
            "text_length": len(text),
            "notice": (
                "This is a machine-learning prediction, not proof that "
                "content is safe or malicious."
            ),
        }

    # SMS / WHATSAPP ANALYSIS
    elif content_type in {
        "sms",
        "whatsapp",
        "sms / whatsapp message",
    }:

        try:
            prediction = int(sms_model.predict([text])[0])

        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail="The SMS model could not analyze this text.",
            ) from exc

        if prediction == 1:
            result = "Potentially Suspicious"
        elif prediction == 0:
            result = "Likely Legitimate"
        else:
            raise HTTPException(
                status_code=500,
                detail="The model returned an unexpected label.",
            )

        return {
            "project": "AI Scam Intelligence Platform",
            "content_type": "SMS / WhatsApp Message",
            "prediction": prediction,
            "result": result,
            "text_length": len(text),
            "notice": (
                "This is a machine-learning prediction, not proof that "
                "content is safe or malicious."
            ),
        }

    # URL ANALYSIS
    elif content_type == "url":

        if any(ch.isspace() for ch in text) or (
            "://" not in text and "." not in text and "localhost" not in text.lower()
        ):
            raise HTTPException(
                status_code=400,
                detail="Please enter a valid website URL (for example, https://example.com).",
            )

        try:
            url_features = url_vectorizer.transform([text])

            # Get probability for phishing class (label 0)
            class_zero_index = list(url_model.classes_).index(0)

            phishing_probability = float(
                url_model.predict_proba(url_features)[0][class_zero_index]
            )

            # Apply the saved threshold
            if phishing_probability >= url_threshold:
                prediction = 0
            else:
                prediction = 1

            result = url_label_mapping[prediction]

        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail="The URL model could not analyze this URL.",
            ) from exc

        phishing_pct = round(phishing_probability * 100, 2)
        legitimate_pct = round((1 - phishing_probability) * 100, 2)
        risk = assess_risk(prediction, content_type="URL", risk_score=phishing_pct)
        recommendations = get_recommendation(
            prediction, content_type="URL", text=text
        )["advice"]

        explainability = None
        explanation_error = None
        try:
            xai_result = explain_url(
                text,
                model_path=URL_MODEL_PATH,
                background_path=URL_BG_PATH,
                top_n=10,
            )
            explainability = {
                "method": "SHAP (LinearExplainer)",
                "explained_class": xai_result["explained_class"],
                "expected_value": round(xai_result["expected_value"], 5),
                "decision_score": round(xai_result["decision_score"], 5),
                "reconstruction_difference": xai_result["reconstruction_difference"],
                "top_patterns": [
                    {
                        "pattern": str(row["URL Pattern"]),
                        "shap_contribution": round(float(row["SHAP Contribution"]), 5),
                    }
                    for _, row in xai_result["contributions"].iterrows()
                ],
            }
        except Exception as exc:
            explanation_error = str(exc)

        response_payload = {
            "project": "AI Scam Intelligence Platform",
            "content_type": "URL",
            "prediction": prediction,
            "result": result,
            "phishing_probability": phishing_pct,
            "legitimate_probability": legitimate_pct,
            "threshold": url_threshold,
            "risk": risk,
            "recommendations": recommendations,
            "explainability": explainability,
            "notice": (
                "This is a machine-learning prediction, not a guarantee "
                "that the website is safe or malicious."
            ),
        }
        if explanation_error:
            response_payload["explanation_error"] = explanation_error
        return response_payload

    else:
        raise HTTPException(
            status_code=400,
            detail=(
                "Unsupported content type. Choose Email, "
                "SMS / WhatsApp Message or URL."
            ),
        )
