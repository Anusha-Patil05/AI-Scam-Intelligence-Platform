import html
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import requests
import streamlit as st

from src.risk_assessment import assess_risk
from src.explainability import explain_email, explain_sms
from src.recommendations import get_recommendation
from src.url_xai import explain_url, make_waterfall_plot


# ------------------------------------------------------------------
# CONFIG
# ------------------------------------------------------------------

st.set_page_config(
    page_title="AI Scam Intelligence Platform | Check emails, texts & links",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
URL_MODEL_PATH = MODEL_DIR / "final_url_phishing_model.joblib"
URL_BG_PATH = MODEL_DIR / "url_shap_background.npz"
API_URL = "https://ai-scam-intelligence-backend.onrender.com/scan"
API_HEALTH_URL = "https://ai-scam-intelligence-backend.onrender.com/"
CHECKS = {
    "Email": {
        "api": "Email",
        "key": "in_email",
        "prompt": "Paste the email, including the subject line",
        "hint": "Uses LIME Explainable AI to highlight the words that triggered a scam or safe prediction.",
        "placeholder": "Subject: Your account will be suspended\n\nDear customer, verify your details within 24 hours...",
        "height": 200,
        "model": "email_model.joblib",
        "explain": explain_email,
        "noun": "email",
        "tips": [
            "Inspect the sender's actual email domain, not just the display name",
            "Be cautious of urgent 24-hour account suspension threats",
            "Never pay fees or share banking info for unexpected prizes",
            "Hover over links or check them in the Link tab before clicking",
        ],
        "samples": [
            (
                "Subject: URGENT - Your account will be suspended\n\n"
                "Dear customer, we detected unusual activity. Verify your login and "
                "banking details within 24 hours at http://secure-verify-account.xyz "
                "or your account will be permanently closed."
            ),
            (
                "Subject: Meeting notes from Tuesday\n\n"
                "Hi team, thanks for joining today. I've attached the notes and action items. "
                "Please add your updates to the shared document before Friday's review."
            ),
            (
                "Subject: Congratulations! You have won $50,000\n\n"
                "You were selected in our global lottery. To claim your prize, reply with your "
                "full name, address and bank account number along with a processing fee of $200."
            ),
        ],
    },
    "Text message": {
        "api": "SMS",
        "key": "in_sms",
        "prompt": "Paste the SMS or WhatsApp message",
        "hint": "Uses LIME Explainable AI to show which phrases flagged the message.",
        "placeholder": "Your KYC has expired. Click the link to update now...",
        "height": 150,
        "model": "sms_model.joblib",
        "explain": explain_sms,
        "noun": "message",
        "tips": [
            "Banks never ask for OTPs, PINs, or KYC updates via SMS links",
            "Avoid calling unknown numbers or texting short codes for prizes",
            "Watch out for shortened links (bit.ly, tinyurl) from strangers",
            "Verify delivery or bank alerts inside the official app directly",
        ],
        "samples": [
            "Congratulations! You have won a cash prize of Rs 10,000. Call 09061701461 now to claim your reward. Offer ends today!",
            "Hi, are we still meeting at 6 pm for dinner? Let me know if you want me to book a table.",
            "FREE entry to win a brand new phone! Text WIN to 87121 now. T&Cs apply. Reply STOP to opt out.",
            "Dear user, your bank KYC has expired. Update immediately at bit.ly/kyc-update-now or your account will be blocked today.",
            "Your OTP for the transaction is 482913. Do not share it with anyone. - Your Bank",
        ],
    },
    "Link": {
        "api": "URL",
        "key": "in_url",
        "prompt": "Paste the website link",
        "hint": "Uses your friend's URL phishing model and SHAP Explainable AI to inspect character patterns.",
        "placeholder": "https://example.com",
        "noun": "link",
        "tips": [
            "Check the exact domain spelling before entering passwords",
            "Be wary of raw IP addresses or unusual TLDs like .xyz or .top",
            "Look out for brand names placed inside subdomains or hyphens",
            "Prefer typing the official website address directly in your browser",
        ],
        "samples": [
            "http://paypal-secure-login.verify-account.xyz/signin",
            "https://www.wikipedia.org",
            "http://192.168.10.5/login/update-bank-account.php",
            "https://www.google.com",
        ],
    },
}


# ------------------------------------------------------------------
# STYLES
# ------------------------------------------------------------------

THEMES = {
    "Indigo": dict(bg="#F4F3FB", surface="#FFFFFF", ink="#1B1740", muted="#5E5B7E", line="#DAD7EE",
                   brand="#4F46E5", brand_dark="#3B33C4", on_brand="#FFFFFF", input="#FAFAFE", track="#E4E2F3",
                   danger="#C62A47", danger_bg="#FDECEF", safe="#12805C", safe_bg="#E5F5EE"),
    "Ocean": dict(bg="#EEF4FA", surface="#FFFFFF", ink="#0F2438", muted="#51677B", line="#D3E0EC",
                  brand="#0B6FD6", brand_dark="#0856AA", on_brand="#FFFFFF", input="#F8FBFE", track="#DEE8F2",
                  danger="#D13B2E", danger_bg="#FDEEEC", safe="#178A55", safe_bg="#E6F5EC"),
    "Midnight": dict(bg="#0B1020", surface="#141B33", ink="#E8ECFF", muted="#9AA5C7", line="#2A3558",
                     brand="#8B7CFF", brand_dark="#A196FF", on_brand="#0B1020", input="#0E1530", track="#25305A",
                     danger="#FF6B81", danger_bg="#3A1620", safe="#34D399", safe_bg="#0F2E27"),
    "Forest": dict(bg="#F2F5F3", surface="#FFFFFF", ink="#11202E", muted="#586874", line="#D6DFDA",
                   brand="#0E6B63", brand_dark="#0A524C", on_brand="#FFFFFF", input="#FBFCFB", track="#E3E9E6",
                   danger="#B3261E", danger_bg="#FCECEA", safe="#1B6E43", safe_bg="#E7F4EC"),
}

_t = THEMES.get(st.session_state.get("theme", "Indigo"), THEMES["Indigo"])
st.markdown(
    "<style>:root{" + "".join(f"--{k.replace('_', '-')}:{v};" for k, v in _t.items()) + "}</style>",
    unsafe_allow_html=True,
)

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,600;12..96,700;12..96,800&family=Source+Sans+3:wght@400;500;600;700&display=swap');

html, body, [class*="css"], .stApp {
    font-family: 'Source Sans 3', sans-serif;
    color: var(--ink);
}
.stApp { background: var(--bg); }
[data-testid="stHeader"], [data-testid="stSidebar"], footer { display: none; }
.block-container { max-width: 1160px; padding-top: 1.25rem; padding-bottom: 3rem; }

h1, h2, h3, .display {
    font-family: 'Bricolage Grotesque', sans-serif;
    color: var(--ink);
    letter-spacing: -0.02em;
}

/* Header */
.brand {
    padding-top: 6px;
    font: 800 21px 'Bricolage Grotesque', sans-serif;
    color: var(--brand);
    display: flex;
    align-items: center;
    gap: 10px;
}
.status-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 3px 10px;
    border-radius: 999px;
    font: 600 12px 'Source Sans 3', sans-serif;
    letter-spacing: 0.01em;
}
.status-pill.online { background: var(--safe-bg); color: var(--safe); }
.status-pill.offline { background: var(--danger-bg); color: var(--danger); }

.hero-title {
    font: 800 52px/1.05 'Bricolage Grotesque', sans-serif;
    letter-spacing: -0.03em;
    margin: 22px 0 12px 0;
    max-width: 640px;
}
.hero-sub { font-size: 18px; color: var(--muted); max-width: 560px; line-height: 1.55; margin-bottom: 24px; }
.section-title { font: 700 20px 'Bricolage Grotesque', sans-serif; margin: 24px 0 10px 0; }

/* Navigation (radio styled as pill tabs) */
div[role="radiogroup"] { gap: 6px; flex-wrap: wrap; }
div[role="radiogroup"] label {
    background: transparent;
    border: 1px solid transparent;
    border-radius: 999px;
    padding: 6px 16px;
    cursor: pointer;
    transition: background-color 0.15s ease, border-color 0.15s ease;
}
div[role="radiogroup"] label:hover {
    border-color: var(--line);
    background: color-mix(in srgb, var(--brand) 6%, transparent);
}
div[role="radiogroup"] label:has(input:checked) {
    background: var(--brand);
    border-color: var(--brand);
}
div[role="radiogroup"] label:has(input:checked) p { color: var(--on-brand) !important; }
div[role="radiogroup"] label > div:first-child { display: none; }
div[role="radiogroup"] label p { font-weight: 600; font-size: 15px; }

/* Bordered containers act as cards */
[data-testid="stVerticalBlockBorderWrapper"] {
    background: var(--surface);
    border: 1px solid var(--line) !important;
    border-radius: 16px;
    box-shadow: 0 4px 18px rgba(15, 23, 42, 0.04);
}

/* Inputs */
.stTextArea textarea, .stTextInput input {
    background: var(--input) !important;
    color: var(--ink) !important;
    border: 1.5px solid var(--line) !important;
    border-radius: 12px !important;
    font-size: 16px !important;
}
.stTextArea textarea:focus, .stTextInput input:focus {
    border-color: var(--brand) !important;
    box-shadow: 0 0 0 3px color-mix(in srgb, var(--brand) 18%, transparent) !important;
}
label[data-testid="stWidgetLabel"] p { font-weight: 600; font-size: 15px; }

/* Buttons */
.stButton > button {
    border-radius: 11px;
    font-weight: 600;
    min-height: 46px;
    border: 1.5px solid var(--line);
    background: var(--surface);
    color: var(--ink);
    transition: transform 0.12s ease, border-color 0.15s ease, background-color 0.15s ease;
}
.stButton > button:hover { border-color: var(--brand); color: var(--brand); transform: translateY(-1px); }
.stButton > button[kind="primary"] {
    background: var(--brand);
    border-color: var(--brand);
    color: var(--on-brand);
    font-size: 16px;
    min-height: 48px;
}
.stButton > button[kind="primary"]:hover {
    background: var(--brand-dark);
    border-color: var(--brand-dark);
    color: var(--on-brand);
}
.stButton > button[kind="primary"] p { color: var(--on-brand) !important; }
.stButton > button:focus-visible { outline: 3px solid color-mix(in srgb, var(--brand) 35%, transparent); outline-offset: 2px; }

/* Theme-aware text, expanders, selects */
.stApp p, .stApp li, .stApp label, .stApp summary span { color: var(--ink); }
.stApp .stCaption, .stApp [data-testid="stCaptionContainer"] p { color: var(--muted); }
[data-testid="stExpander"] details { background: var(--surface); border: 1px solid var(--line); border-radius: 14px; }
[data-testid="stExpander"] summary:hover { color: var(--brand); }
div[data-baseweb="select"] > div { background: var(--input); border-color: var(--line); color: var(--ink); }
div[data-baseweb="select"] svg { fill: var(--ink); }

/* Verdict */
.verdict {
    display: flex; gap: 18px; align-items: center;
    border-radius: 16px; padding: 20px 24px; margin: 8px 0 18px 0;
    border: 1.5px solid;
}
.verdict.danger { background: var(--danger-bg); border-color: var(--danger); }
.verdict.safe { background: var(--safe-bg); border-color: var(--safe); }
.v-icon {
    flex: none; width: 52px; height: 52px; border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font: 800 26px 'Bricolage Grotesque', sans-serif; color: var(--on-brand);
}
.danger .v-icon { background: var(--danger); }
.safe .v-icon { background: var(--safe); }
.v-title { font: 800 26px/1.12 'Bricolage Grotesque', sans-serif; letter-spacing: -0.02em; }
.danger .v-title { color: var(--danger); }
.safe .v-title { color: var(--safe); }
.v-sub { color: var(--ink); margin-top: 4px; font-size: 16px; }

/* Risk badge card */
.risk-strip {
    display: flex; align-items: center; justify-content: space-between;
    gap: 14px; flex-wrap: wrap; margin-bottom: 6px;
}
.risk-pill {
    display: inline-block; padding: 5px 13px; border-radius: 999px;
    font: 700 13px 'Source Sans 3', sans-serif; letter-spacing: 0.03em; text-transform: uppercase;
}
.risk-pill.high { background: var(--danger-bg); color: var(--danger); border: 1px solid color-mix(in srgb, var(--danger) 35%, transparent); }
.risk-pill.low { background: var(--safe-bg); color: var(--safe); border: 1px solid color-mix(in srgb, var(--safe) 35%, transparent); }
.risk-score-tag { font: 700 15px 'Bricolage Grotesque', sans-serif; color: var(--ink); }

/* Metric tiles */
.metric-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; margin: 12px 0 18px 0; }
.metric-tile {
    background: var(--surface); border: 1px solid var(--line); border-radius: 14px;
    padding: 14px 16px;
}
.metric-k { font-size: 13px; font-weight: 600; color: var(--muted); }
.metric-v { font: 800 24px/1.15 'Bricolage Grotesque', sans-serif; margin-top: 4px; color: var(--ink); }

/* XAI chips */
.xai-chips { display: flex; flex-wrap: wrap; gap: 8px; margin: 10px 0 14px 0; }
.xai-chip {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 5px 11px; border-radius: 999px; font-size: 13px; font-weight: 600;
    border: 1px solid transparent;
}
.xai-chip.bad {
    background: var(--danger-bg); color: var(--danger);
    border-color: color-mix(in srgb, var(--danger) 30%, transparent);
}
.xai-chip.good {
    background: var(--safe-bg); color: var(--safe);
    border-color: color-mix(in srgb, var(--safe) 30%, transparent);
}
.xai-chip code {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 12px; background: transparent; padding: 0; color: inherit;
}

/* Probability meter */
.meter-label { display: flex; justify-content: space-between; font-weight: 600; margin-bottom: 6px; }
.meter { height: 11px; background: var(--track); border-radius: 99px; overflow: hidden; }
.meter-fill { height: 100%; border-radius: 99px; }

/* Steps */
.step { display: flex; gap: 16px; padding: 6px 0; }
.step-n {
    flex: none; width: 34px; height: 34px; border-radius: 50%;
    background: var(--brand); color: var(--on-brand); font-weight: 700;
    display: flex; align-items: center; justify-content: center;
}

.nav-line { border-bottom: 1px solid var(--line); margin: 4px 0 26px 0; }
.center { text-align: center; }
.badge {
    display: inline-block; padding: 6px 14px; border-radius: 99px; margin-top: 14px;
    background: color-mix(in srgb, var(--brand) 14%, transparent);
    color: var(--brand); font-weight: 600; font-size: 14px;
}
.mode-hint {
    background: color-mix(in srgb, var(--brand) 8%, transparent);
    border-left: 3px solid var(--brand);
    padding: 8px 12px;
    border-radius: 0 8px 8px 0;
    font-size: 14px;
    color: var(--muted);
    margin: 4px 0 12px 0;
}
.preview {
    background: var(--surface); border: 1px solid var(--line); border-radius: 20px;
    padding: 22px; box-shadow: 0 20px 50px rgba(15, 23, 42, 0.09);
}
.pv-top { font-weight: 600; color: var(--muted); font-size: 14px; }
.bubble {
    background: var(--bg); border-radius: 16px 16px 16px 4px;
    padding: 12px 15px; margin: 12px 0 14px 0; font-size: 15px; line-height: 1.45;
}
.pv-list { color: var(--muted); font-size: 15px; line-height: 1.7; margin-top: 4px; }
.fcard {
    background: var(--surface); border: 1px solid var(--line); border-radius: 16px;
    padding: 22px; min-height: 185px;
    box-shadow: 0 4px 16px rgba(15, 23, 42, 0.04);
    transition: transform 0.15s ease, border-color 0.15s ease;
}
.fcard:hover { transform: translateY(-2px); border-color: var(--brand); }
.ficon {
    width: 46px; height: 46px; border-radius: 12px; font-size: 22px; margin-bottom: 14px;
    display: flex; align-items: center; justify-content: center;
    background: color-mix(in srgb, var(--brand) 14%, transparent);
}
.ftitle { font: 700 19px 'Bricolage Grotesque', sans-serif; }
.fdesc { color: var(--muted); margin-top: 6px; line-height: 1.55; }
.foot-title { font: 700 16px 'Bricolage Grotesque', sans-serif; margin-bottom: 8px; }
.foot-text { color: var(--muted); font-size: 15px; line-height: 1.7; }
.fine { color: var(--muted); font-size: 13px; }
@media (max-width: 720px) {
    .hero-title { font-size: 32px; }
    .v-title { font-size: 22px; }
    .metric-grid { grid-template-columns: 1fr; }
}
@media (prefers-reduced-motion: reduce) { * { transition: none !important; } }
</style>
""",
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------
# HELPERS
# ------------------------------------------------------------------

def esc(value):
    return html.escape(str(value))


@st.cache_resource(show_spinner=False)
def load_model(filename):
    path = MODEL_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")
    return joblib.load(path)


def check_backend_online():
    try:
        res = requests.get(API_HEALTH_URL, timeout=0.6)
        return res.status_code == 200
    except Exception:
        return False


def use_sample(key, samples):
    i = st.session_state.get(key + "_n", 0)
    st.session_state[key] = samples[i % len(samples)]
    st.session_state[key + "_n"] = i + 1


def clear_input(key):
    st.session_state[key] = ""


def clear_history():
    st.session_state["history"] = []


def show_risk_card(risk_output, is_bad):
    if not isinstance(risk_output, dict):
        show_output("Risk level", risk_output)
        return
    level = str(risk_output.get("level", "Unknown"))
    description = str(risk_output.get("description", ""))
    risk_score = risk_output.get("risk_score")
    pill_cls = "high" if is_bad else "low"
    score_html = f'<span class="risk-score-tag">Risk Score: {esc(risk_score)}</span>' if risk_score is not None else ""

    st.markdown('<div class="section-title">Risk assessment</div>', unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown(
            f"""<div class="risk-strip">
<span class="risk-pill {pill_cls}">{esc(level)}</span>
{score_html}
</div>
<div style="color:var(--ink);font-size:15px;line-height:1.5;">{esc(description)}</div>""",
            unsafe_allow_html=True,
        )


def show_output(title, output):
    """Render helper output (dict / list / text) without assuming its shape."""
    if output is None:
        return
    st.markdown(f'<div class="section-title">{esc(title)}</div>', unsafe_allow_html=True)
    with st.container(border=True):
        if isinstance(output, dict):
            for key, value in output.items():
                label = str(key).replace("_", " ").capitalize()
                if isinstance(value, (list, tuple)):
                    if len(output) > 1:
                        st.markdown(f"**{label}**")
                    for item in value:
                        st.markdown(f"- {item}")
                else:
                    st.markdown(f"**{label}:** {value}")
        elif isinstance(output, (list, tuple)):
            for item in output:
                st.markdown(f"- {item}")
        else:
            st.write(output)


def render_xai_chips(items):
    """Render (label, weight, pushes_bad) tuples as clean color-coded pills."""
    chips = []
    for text_token, weight, pushes_bad in items:
        cls = "bad" if pushes_bad else "good"
        arrow = "▲" if pushes_bad else "▼"
        chips.append(
            f'<span class="xai-chip {cls}">'
            f'{arrow} <code>{esc(text_token)}</code> '
            f'<span>({weight:+.3f})</span>'
            f'</span>'
        )
    st.markdown('<div class="xai-chips">' + "".join(chips) + "</div>", unsafe_allow_html=True)


def verdict(is_bad, title, sub):
    kind = "danger" if is_bad else "safe"
    icon = "!" if is_bad else "✓"
    st.markdown(
        f"""<div class="verdict {kind}" role="status">
<div class="v-icon">{icon}</div>
<div><div class="v-title">{esc(title)}</div><div class="v-sub">{esc(sub)}</div></div>
</div>""",
        unsafe_allow_html=True,
    )


def meter(label, value, color):
    try:
        pct = max(0.0, min(100.0, float(value)))
    except (TypeError, ValueError):
        return
    st.markdown(
        f"""<div style="margin:10px 0 14px 0">
<div class="meter-label"><span>{esc(label)}</span><span>{pct:g}%</span></div>
<div class="meter"><div class="meter-fill" style="width:{pct}%;background:{color}"></div></div>
</div>""",
        unsafe_allow_html=True,
    )


def remember(kind, bad, text):
    history = st.session_state.setdefault("history", [])
    snippet = text.strip().replace("\n", " ")
    history.insert(0, {"kind": kind, "bad": bad, "text": snippet[:70] + ("…" if len(snippet) > 70 else "")})
    del history[5:]


# ------------------------------------------------------------------
# RESULT RENDERING
# ------------------------------------------------------------------

def render_text_result(kind, cfg, result, text):
    prediction = int(result.get("prediction"))
    bad = prediction == 1
    noun = cfg["noun"]

    if bad:
        verdict(True, f"This {noun} looks like a scam",
                "Don't click links, reply, or share any personal or payment details.")
    else:
        verdict(False, f"This {noun} looks safe",
                "We found no strong scam signs. Stay careful with links and requests for money.")

    for key in ("confidence", "probability"):
        if result.get(key) is not None:
            meter("How sure the model is", result[key], "var(--danger)" if bad else "var(--safe)")
            break

    try:
        show_risk_card(assess_risk(prediction), bad)
    except Exception as error:
        st.warning(f"Risk level is unavailable right now: {error}")

    try:
        show_output("What to do next", get_recommendation(prediction, cfg["api"], text))
    except Exception as error:
        st.warning(f"Advice is unavailable right now: {error}")

    with st.expander("Why did we say this? (LIME Explainable AI)", expanded=True):
        try:
            explanation = cfg["explain"](load_model(cfg["model"]), text)
            if isinstance(explanation, (list, tuple)) and explanation:
                st.caption(
                    f"Red chips pushed the model toward **Scam**; green chips pushed toward **Safe** "
                    f"(showing top {len(explanation)} influential words for the predicted class)."
                )
                chips_data = []
                rows = []
                for word, weight in explanation:
                    w = float(weight)
                    # LIME explains the predicted class: positive weight supports predicted class.
                    pushes_bad = (w >= 0) if bad else (w < 0)
                    chips_data.append((word, w, pushes_bad))
                    rows.append({
                        "Word / Token": str(word),
                        "LIME Weight": round(w, 4),
                        "Supports": "Scam / Suspicious" if pushes_bad else "Safe / Legitimate",
                    })
                render_xai_chips(chips_data)
                st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
            elif isinstance(explanation, dict):
                for key, value in explanation.items():
                    st.markdown(f"**{str(key).replace('_', ' ').capitalize()}**")
                    st.write(value)
            elif explanation is not None:
                st.write(explanation)
        except Exception as error:
            st.warning(f"We couldn't generate an explanation: {error}")

    remember(kind, bad, text)


def render_url_result(result, text):
    label = str(result.get("result", "Unknown")).lower()

    if label == "phishing":
        verdict(True, "This link looks unsafe",
                "It has traits common to phishing sites. Don't open it or enter any details.")
        bad = True
    elif label == "legitimate":
        verdict(False, "This link looks safe",
                "No strong phishing signs found. Still check the address before you sign in.")
        bad = False
    else:
        verdict(True, "We couldn't classify this link", "Treat it with caution and don't open it.")
        bad = True

    phish_prob = result.get("phishing_probability")
    legit_prob = result.get("legitimate_probability")
    threshold = result.get("threshold")
    threshold_pct = f"{float(threshold) * 100:g}%" if threshold is not None else "30%"

    st.markdown(
        f"""<div class="metric-grid">
<div class="metric-tile"><div class="metric-k">Phishing risk</div><div class="metric-v" style="color:var(--danger)">{esc(phish_prob)}%</div></div>
<div class="metric-tile"><div class="metric-k">Legitimate confidence</div><div class="metric-v" style="color:var(--safe)">{esc(legit_prob)}%</div></div>
<div class="metric-tile"><div class="metric-k">Phishing alert threshold</div><div class="metric-v">{esc(threshold_pct)}</div></div>
</div>""",
        unsafe_allow_html=True,
    )

    meter("Chance this link is phishing", phish_prob, "var(--danger)")
    meter("Chance this link is legitimate", legit_prob, "var(--safe)")

    prediction = result.get("prediction")
    if prediction is None:
        prediction = 0 if bad else 1

    try:
        risk_output = result.get("risk") or assess_risk(
            prediction, content_type="URL", risk_score=phish_prob
        )
        show_risk_card(risk_output, bad)
    except Exception as error:
        st.warning(f"Risk level is unavailable right now: {error}")

    try:
        rec_list = result.get("recommendations")
        rec_output = {"advice": rec_list} if rec_list else get_recommendation(prediction, "URL", text)
        show_output("What to do next", rec_output)
    except Exception as error:
        st.warning(f"Advice is unavailable right now: {error}")

    with st.expander("Why did we say this? (SHAP Explainable AI)", expanded=True):
        try:
            xai_result = explain_url(
                text.strip(),
                model_path=URL_MODEL_PATH,
                background_path=URL_BG_PATH,
                top_n=10,
            )
            st.caption(
                "SHAP shows which character patterns in the URL pushed the model toward "
                "**Legitimate** (green, positive values) or **Phishing** (red, negative values)."
            )
            contributions = xai_result["contributions"]
            if not contributions.empty:
                chips_data = [
                    (
                        str(row["URL Pattern"]),
                        float(row["SHAP Contribution"]),
                        float(row["SHAP Contribution"]) < 0,
                    )
                    for _, row in contributions.iterrows()
                ]
                render_xai_chips(chips_data)
                st.dataframe(
                    contributions[["URL Pattern", "SHAP Contribution"]].round(5),
                    width="stretch",
                    hide_index=True,
                )
            else:
                st.write("No active character patterns were found for SHAP explanation.")

            plt.close("all")
            make_waterfall_plot(xai_result, max_display=10, show=False)
            fig = plt.gcf()
            st.pyplot(fig, width="stretch")
            plt.close(fig)
        except Exception as error:
            st.warning(f"We couldn't generate a SHAP explanation: {error}")

    remember("Link", bad, text)


# ------------------------------------------------------------------
# SHARED SECTIONS
# ------------------------------------------------------------------

PAGES = ["Home", "Scan", "How it works", "About"]


def go(target, kind=None):
    st.session_state["page"] = target
    if kind is not None:
        st.session_state["kind"] = kind


def title(text, center=False):
    cls = "section-title center" if center else "section-title"
    st.markdown(f'<div class="{cls}" style="font-size:30px;margin-top:48px">{esc(text)}</div>',
                unsafe_allow_html=True)


def scanner():
    with st.container(border=True):
        kind = st.radio("What do you want to check?", list(CHECKS), horizontal=True, key="kind")
        cfg = CHECKS[kind]
        st.markdown(f'<div class="mode-hint">{esc(cfg["hint"])}</div>', unsafe_allow_html=True)

        if cfg["api"] == "URL":
            user_input = st.text_input(cfg["prompt"], placeholder=cfg["placeholder"], key=cfg["key"])
        else:
            user_input = st.text_area(cfg["prompt"], placeholder=cfg["placeholder"],
                                      height=cfg["height"], key=cfg["key"])

        b_scan, b_sample, b_clear = st.columns([3, 1.3, 0.9])
        with b_scan:
            scan = st.button("Check now", type="primary", width="stretch")
        with b_sample:
            st.button("Try an example", width="stretch", on_click=use_sample,
                      args=(cfg["key"], cfg["samples"]))
        with b_clear:
            st.button("Clear", width="stretch", on_click=clear_input,
                      args=(cfg["key"],))
        st.markdown('<div class="fine">Don\'t paste passwords, OTPs or card numbers.</div>',
                    unsafe_allow_html=True)

    if not scan:
        return
    if not user_input.strip():
        st.warning(f"Paste a {cfg['noun']} above, then select Check now.")
        return

    try:
        with st.spinner("Analyzing with ML + Explainable AI…"):
            response = requests.post(API_URL, json={"text": user_input.strip(), "content_type": cfg["api"]},
                                     timeout=30)
            response.raise_for_status()
            result = response.json()

        st.markdown('<div class="section-title">Analysis result</div>', unsafe_allow_html=True)
        if cfg["api"] == "URL":
            render_url_result(result, user_input)
        else:
            render_text_result(kind, cfg, result, user_input.strip())

    except requests.exceptions.ConnectionError:
        st.error("We can't reach the checking service. Start the FastAPI backend, then try again.")
    except requests.exceptions.Timeout:
        st.error("The check took too long. Try again in a moment.")
    except requests.exceptions.HTTPError as error:
        detail = None
        if error.response is not None:
            try:
                detail = error.response.json().get("detail")
            except Exception:
                detail = None
        st.error(detail or f"The checking service returned an error: {error}")
    except FileNotFoundError as error:
        st.error(str(error))
    except Exception as error:
        st.error(f"Something went wrong: {error}")


def steps_section():
    title("How it works", center=True)
    data = [("Paste what you received", "Choose Email, Text message, or Link and paste the suspicious content."),
            ("AI + XAI analyzes it", "Scikit-learn models score scam risk while LIME or SHAP inspects key cues."),
            ("Act with confidence", "Get a clear verdict, risk score, tailored next steps, and explanations.")]
    for col, (n, (head, body)) in zip(st.columns(3, gap="medium"), enumerate(data, 1)):
        with col:
            st.markdown(f'<div class="fcard"><div class="step-n" style="margin-bottom:14px">{n}</div>'
                        f'<div class="ftitle">{head}</div><div class="fdesc">{body}</div></div>',
                        unsafe_allow_html=True)


def faq_section():
    title("Common questions", center=True)
    _, mid, _ = st.columns([1, 3, 1])
    with mid:
        with st.expander("How accurate is it?"):
            st.write("It is a machine-learning model, so it can be wrong. Treat the result as a strong hint, "
                     "not a guarantee, and verify with the company using a number or website you trust.")
        with st.expander("What should I do if I already clicked a suspicious link?"):
            st.write("Change the passwords of any account you used, and contact your bank right away if you "
                     "shared card or banking details. In India, call 1930 or report at cybercrime.gov.in.")
        with st.expander("What kinds of content can I check?"):
            st.write("Emails, SMS or WhatsApp messages, and website links.")
        with st.expander("Why does it explain its answer?"):
            st.write("For emails and messages we use LIME to show which words pushed the result, "
                     "and for website links we use SHAP to show which URL character patterns "
                     "influenced the prediction.")


def footer():
    st.markdown('<div style="height:48px"></div>', unsafe_allow_html=True)
    st.divider()
    a, b, c = st.columns([3, 2, 2], gap="large")
    with a:
        st.markdown('<div class="brand" style="font-size:18px">🛡️ AI Scam Intelligence Platform</div>'
                    '<div class="foot-text" style="margin-top:8px">Machine learning with Explainable AI (LIME & SHAP) '
                    'to spot scam and phishing content across emails, messages and links.</div>', unsafe_allow_html=True)
    with b:
        st.markdown('<div class="foot-title">Detection modules</div>'
                    '<div class="foot-text">Emails (LIME)<br>SMS & WhatsApp (LIME)<br>Website links (SHAP)</div>',
                    unsafe_allow_html=True)
    with c:
        st.markdown('<div class="foot-title">Appearance</div>', unsafe_allow_html=True)
        st.selectbox("Colour theme", list(THEMES), key="theme", label_visibility="collapsed")
    st.markdown('<div class="fine" style="text-align:center;margin-top:24px">'
                'Results are ML predictions, not guarantees of safety.</div>', unsafe_allow_html=True)


# ------------------------------------------------------------------
# HEADER + NAV
# ------------------------------------------------------------------

backend_online = check_backend_online()
status_html = (
    '<span class="status-pill online">● API Online</span>'
    if backend_online
    else '<span class="status-pill offline">● API Offline</span>'
)

nav_l, nav_r = st.columns([5, 4])
with nav_l:
    st.markdown(
        f'<div class="brand">🛡️ AI Scam Intelligence Platform {status_html}</div>',
        unsafe_allow_html=True,
    )
with nav_r:
    page = st.radio("Menu", PAGES, horizontal=True, label_visibility="collapsed", key="page")
st.markdown('<div class="nav-line"></div>', unsafe_allow_html=True)


# ------------------------------------------------------------------
# PAGES
# ------------------------------------------------------------------

if page == "Home":
    hero_l, hero_r = st.columns([6, 5], gap="large")
    with hero_l:
        st.markdown(
            '<div class="badge">Email • SMS/WhatsApp • URL Detection with Explainable AI</div>'
            '<div class="hero-title">Spot scams before they cost you money.</div>'
            '<div class="hero-sub">Paste a suspicious email, message or link. Get an instant risk score, '
            'LIME/SHAP reasoning behind the prediction, and tailored next steps.</div>',
            unsafe_allow_html=True,
        )
        b1, b2, _ = st.columns([2, 2, 1])
        b1.button("Start scanning", type="primary", on_click=go, args=("Scan",), width="stretch")
        b2.button("How it works", on_click=go, args=("How it works",), width="stretch")
    with hero_r:
        st.markdown(
            """<div class="preview">
<div class="pv-top">Live XAI preview</div>
<div class="bubble">http://paypal-secure-login.verify-account.xyz/signin</div>
<div class="verdict danger" style="margin:0 0 12px 0;padding:14px 16px">
<div class="v-icon" style="width:40px;height:40px;font-size:20px">!</div>
<div><div class="v-title" style="font-size:20px">This link looks unsafe</div>
<div class="v-sub" style="font-size:14px">Phishing Risk: 100% • High Risk</div></div></div>
<div class="pv-list">• Unencrypted HTTP + suspicious <code>.xyz</code> domain<br>• Brand impersonation (<code>paypal</code>) flagged by SHAP</div>
</div>""",
            unsafe_allow_html=True,
        )

    title("Three things you can check", center=True)
    feats = [
        ("📧", "Emails", "Spot fake account alerts, prize emails and phishing attempts.", "Email", "Check an Email →"),
        ("💬", "SMS and WhatsApp", "Catch KYC, delivery and lottery scams sent to your phone.", "Text message", "Check a Message →"),
        ("🌐", "Website links", "Inspect suspicious URLs with SHAP character-pattern explanations.", "Link", "Check a Link →"),
    ]
    for col, (icon, head, body, target_kind, cta_label) in zip(st.columns(3, gap="medium"), feats):
        with col:
            st.markdown(f'<div class="fcard"><div class="ficon">{icon}</div>'
                        f'<div class="ftitle">{head}</div><div class="fdesc">{body}</div></div>',
                        unsafe_allow_html=True)
            st.button(cta_label, key=f"home_cta_{target_kind}", on_click=go, args=("Scan", target_kind), width="stretch")

    steps_section()

    st.markdown('<div style="height:40px"></div>', unsafe_allow_html=True)
    with st.container(border=True):
        t, btn = st.columns([3, 1])
        with t:
            st.markdown('<div class="ftitle" style="font-size:24px">Got something suspicious right now?</div>'
                        '<div class="fdesc">Check it before you click, reply or pay.</div>',
                        unsafe_allow_html=True)
        with btn:
            st.button("Start checking", type="primary", on_click=go, args=("Scan",),
                      width="stretch", key="cta_scan")

    faq_section()

elif page == "Scan":
    st.markdown('<div class="main-title" style="font:800 38px/1.1 Bricolage Grotesque,sans-serif">'
                'Scam & Phishing Scanner</div><div class="hero-sub" style="margin-top:8px">'
                'Select Email, Text message, or Link below to get a risk score, explanation, and tailored safety advice.</div>',
                unsafe_allow_html=True)
    main, side = st.columns([5, 3], gap="large")
    with main:
        scanner()
    with side:
        active_kind = st.session_state.get("kind", "Email")
        active_tips = CHECKS.get(active_kind, CHECKS["Email"])["tips"]
        with st.container(border=True):
            st.markdown(f"**Quick safety tips ({esc(active_kind)})**")
            st.markdown("\n".join(f"- {tip}" for tip in active_tips))
        history = st.session_state.get("history", [])
        if history:
            with st.container(border=True):
                h_l, h_r = st.columns([3, 1.3])
                with h_l:
                    st.markdown("**Recent checks**")
                with h_r:
                    st.button("Clear", key="clear_hist", on_click=clear_history, width="stretch")
                for item in history:
                    flag = "🔴 Scam" if item["bad"] else "🟢 Safe"
                    st.markdown(f"{flag} · **{esc(item['kind'])}**: `{esc(item['text'])}`")

elif page == "How it works":
    steps_section()
    title("Common warning signs", center=True)
    _, mid, _ = st.columns([1, 3, 1])
    with mid:
        with st.container(border=True):
            st.markdown(
                "- Pressure to act now, such as \"your account will be blocked today\"\n"
                "- Requests for OTPs, PINs, passwords or card numbers\n"
                "- Links with odd spellings, raw IP addresses, or shortened URLs\n"
                "- Unexpected prizes, refunds or job offers requiring fees\n"
                "- Senders who don't match the company they claim to be")
    faq_section()

else:
    _, mid, _ = st.columns([1, 3, 1])
    with mid:
        st.markdown('<div class="hero-title" style="font-size:42px">About this project</div>',
                    unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown(
                "The **AI Scam Intelligence Platform** uses machine learning to spot scam and phishing content "
                "in emails, SMS/WhatsApp messages, and website links. It uses **Explainable AI** "
                "(**LIME** for emails and messages, **SHAP** for website links) to highlight which words or URL "
                "character patterns influenced each prediction, and generates tailored safety recommendations.")
            st.markdown("**Built with:** Streamlit (frontend), FastAPI (backend), Python, Scikit-learn "
                        "(LinearSVC & Logistic Regression models), LIME, and SHAP.")
        st.info("A result is a machine-learning prediction, not a guarantee. When in doubt, contact the company "
                "using a phone number or website you already trust.")

footer()
