
def assess_risk(prediction, content_type=None, risk_score=None):
    prediction = int(prediction)

    # URL model uses 0 = Phishing, 1 = Legitimate; Email/SMS use 1 = Suspicious, 0 = Legitimate.
    is_url = str(content_type or "").strip().lower() == "url"
    is_suspicious = (prediction == 0) if is_url else (prediction == 1)

    if is_suspicious:
        result = {
            "level": "High",
            "description": (
                "The model flagged this content as potentially suspicious."
            ),
        }
    else:
        result = {
            "level": "Lower predicted risk",
            "description": (
                "The model classified this content as safe or legitimate. "
                "Still verify the sender and links."
            ),
        }

    if risk_score is not None:
        result["risk_score"] = f"{float(risk_score):.2f}%"

    return result
