
import numpy as np
from lime.lime_text import LimeTextExplainer


def explain_email(model, email_text):
    class_names = ["Safe / Legitimate", "Phishing / Spam / Scam"]

    explainer = LimeTextExplainer(class_names=class_names)

    def predict_probabilities(texts):
        scores = model.decision_function(texts)

        # Convert LinearSVC decision scores into
        # approximate two-class scores for LIME.
        scores = np.asarray(scores).reshape(-1)
        scam_scores = 1 / (1 + np.exp(-np.clip(scores, -50, 50)))

        return np.column_stack((1 - scam_scores, scam_scores))

    explanation = explainer.explain_instance(
        email_text,
        predict_probabilities,
        num_features=8,
        labels=[0, 1]
    )

    return explanation.as_list(label=int(model.predict([email_text])[0]))


def explain_sms(model, sms_text):
    class_names = ["Normal / Legitimate SMS", "Spam / Suspicious SMS"]
    explainer = LimeTextExplainer(class_names=class_names)

    def predict_probabilities(texts):
        scores = model.decision_function(texts)
        scores = np.asarray(scores).reshape(-1)
        spam_scores = 1 / (1 + np.exp(-np.clip(scores, -50, 50)))
        return np.column_stack((1 - spam_scores, spam_scores))

    prediction = int(model.predict([sms_text])[0])

    explanation = explainer.explain_instance(
        sms_text,
        predict_probabilities,
        num_features=8,
        labels=[0, 1]
    )

    return explanation.as_list(label=prediction)
