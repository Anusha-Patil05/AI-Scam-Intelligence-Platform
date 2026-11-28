
import re
from urllib.parse import urlparse

_SUSPICIOUS_TLDS = {
    ".xyz", ".top", ".tk", ".ml", ".ga", ".cf", ".gq",
    ".click", ".loan", ".work", ".buzz", ".info", ".ru",
}

_SHORTENER_DOMAINS = {
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly",
    "is.gd", "rb.gy", "cutt.ly", "shorturl.at",
}

_BRAND_NAMES = (
    "paypal", "google", "amazon", "microsoft", "apple", "netflix",
    "sbi", "hdfc", "icici", "axis", "paytm", "phonepe", "whatsapp",
)


def _normalize_url(url_text):
    raw = url_text.strip()
    if "://" not in raw:
        return urlparse("http://" + raw), False
    return urlparse(raw), True


def _get_url_recommendation(prediction, text):
    """Generate input-specific safety recommendations for URL predictions (0=Phishing, 1=Legitimate)."""
    advice = []
    raw_url = text.strip()
    lower_url = raw_url.lower()
    parsed, has_scheme = _normalize_url(raw_url)
    host = (parsed.hostname or "").lower()
    path_and_query = f"{parsed.path}?{parsed.query}".lower()

    is_ip = bool(re.fullmatch(r"\d{1,3}(?:\.\d{1,3}){3}", host))
    is_shortener = host in _SHORTENER_DOMAINS
    matched_tld = next((tld for tld in _SUSPICIOUS_TLDS if host.endswith(tld)), None)
    matched_brands = [b for b in _BRAND_NAMES if b in host]
    has_auth_keywords = any(
        word in lower_url
        for word in ("login", "signin", "verify", "update", "secure", "account", "bank", "kyc", "password", "otp")
    )

    if prediction == 0:
        if host:
            advice.append(f"Do not open `{host}` or enter passwords, OTPs, or banking details on this site.")
        else:
            advice.append("Do not open this link or enter passwords, OTPs, or banking details.")

        if is_ip:
            advice.append(
                f"The URL points directly to raw IP address `{host}` instead of an official domain name—a strong phishing indicator."
            )

        if lower_url.startswith("http://"):
            advice.append("This link uses unencrypted HTTP rather than HTTPS, so any data submitted can be intercepted.")

        if matched_tld:
            advice.append(
                f"The domain uses the `{matched_tld}` top-level domain, which is frequently abused in phishing campaigns."
            )

        if matched_brands:
            brand_list = ", ".join(matched_brands)
            advice.append(
                f"The host `{host}` mentions `{brand_list}`—verify whether it is the official domain or a look-alike impersonation."
            )

        if not is_ip and (host.count(".") >= 3 or host.count("-") >= 2):
            advice.append(
                f"The domain `{host}` uses multiple subdomains or hyphens, a common tactic to disguise the real destination."
            )

        if is_shortener:
            advice.append(f"`{host}` is a URL shortener that hides the final destination—do not expand or trust it blindly.")

        if has_auth_keywords:
            advice.append(
                "The URL path/host contains account, login, or verification terms often used to steal credentials."
            )

        if path_and_query.endswith((".php", ".exe", ".apk")) or ".php" in parsed.path.lower():
            advice.append("The link points to a script or downloadable file path; avoid downloading or submitting forms.")

        if parsed.port:
            advice.append(f"The link specifies a non-standard port (`:{parsed.port}`), which legitimate login pages rarely use.")

        if "@" in raw_url:
            advice.append("The URL contains `@`, which can hide the true destination host.")

        advice.append("Navigate to the service manually by typing its known official website address in your browser.")
    else:
        if host:
            advice.append(f"The link `{host}` was classified as likely legitimate by the model.")
        else:
            advice.append("The link was classified as likely legitimate by the model.")

        if not has_scheme or lower_url.startswith("http://"):
            advice.append(
                "This address does not explicitly enforce HTTPS—avoid entering passwords or payment details unless the site upgrades to HTTPS."
            )
        else:
            advice.append(f"Even with HTTPS on `{host}`, confirm the exact spelling of the domain before signing in.")

        if is_shortener:
            advice.append(f"`{host}` is a shortened link; preview the expanded destination before trusting it.")

        if parsed.query:
            advice.append("This URL includes query parameters; verify you intended to pass any tracking or session details.")

        if has_auth_keywords:
            advice.append("Since the link appears related to login or account access, never share OTPs or PINs on it.")
        else:
            advice.append("Never share OTPs, passwords, or card details if the page unexpectedly asks for them.")

    return {"advice": list(dict.fromkeys(advice))}


def get_recommendation(prediction, content_type="Email", text=""):

    prediction = int(prediction)
    ctype_lower = str(content_type or "Email").strip().lower()

    if ctype_lower == "url":
        return _get_url_recommendation(prediction, text)

    is_sms = ctype_lower in {"sms", "whatsapp", "sms / whatsapp message", "text message"}
    lower_text = text.lower()
    advice = []

    urls_found = re.findall(r"(?:https?://|www\.)\S+|\b(?:bit\.ly|tinyurl\.com|t\.co|rb\.gy)/\S+", text, flags=re.IGNORECASE)
    phone_numbers = re.findall(r"(?:\+?\d[\d\-\s]{7,}\d)", text)
    short_code_match = re.search(r"\b(?:text|sms|reply)\s+\w+\s+to\s+(\d{4,6})\b", lower_text)

    has_otp_or_bank = any(phrase in lower_text for phrase in [
        "otp", "pin", "password", "bank", "kyc", "account blocked",
        "account suspended", "atm", "credit card", "debit card", "upi",
    ])
    has_prize = any(phrase in lower_text for phrase in [
        "you have won", "won ", "winner", "lottery", "prize",
        "claim your reward", "claim reward", "lucky draw", "cash prize", "free entry",
    ])
    has_job = any(phrase in lower_text for phrase in [
        "work from home", "registration fee", "job offer",
        "job vacancy", "hiring", "salary", "part-time", "part time",
    ])
    has_urgency = any(phrase in lower_text for phrase in [
        "urgent", "immediately", "within 24 hours", "today",
        "expires", "expired", "permanently closed", "suspended", "blocked", "act now",
    ])
    has_money_request = any(phrase in lower_text for phrase in [
        "processing fee", "fee of", "pay ", "payment", "rs ", "$", "₹", "transfer", "deposit",
    ])
    has_delivery = any(phrase in lower_text for phrase in [
        "parcel", "delivery", "courier", "shipment", "package", "customs", "tracking",
    ])
    has_attachment = any(phrase in lower_text for phrase in [
        "attached", "attachment", "invoice", ".pdf", ".zip", ".doc", ".exe",
    ])
    has_link_cue = bool(urls_found) or any(phrase in lower_text for phrase in [
        "click here", "click this link", "verify now", "login now", "update your account", "update immediately",
    ])

    if prediction == 1:
        if has_otp_or_bank:
            advice.append("Never share your OTP, PIN, password, or card details—legitimate banks never ask for them via messages.")
            advice.append("Contact your bank using the official number on your card or official app to check account status.")

        if has_urgency:
            advice.append("Treat urgent deadlines (such as 'within 24 hours' or 'blocked today') as pressure tactics used to stop you from verifying.")

        if has_prize:
            advice.append("Do not reply or pay any fee to claim an unexpected prize or lottery you never entered.")

        if has_money_request:
            advice.append("Never pay an upfront processing fee, registration charge, or transfer money to unlock rewards or services.")

        if has_job:
            advice.append("Verify the employer independently on their official career portal before sharing ID documents or money.")

        if has_delivery:
            advice.append("Check parcel or shipment status directly on the courier's official website instead of using message prompts.")

        if urls_found:
            sample_link = urls_found[0].rstrip(".,)")
            advice.append(f"Do not click the embedded link (`{sample_link}`); visit the official website by typing its address yourself.")
        elif has_link_cue:
            advice.append("Avoid clicking verification or login links inside unexpected messages; open the official site or app directly.")

        if phone_numbers:
            advice.append(f"Do not call the unverified number (`{phone_numbers[0].strip()}`) mentioned in this message.")
        if short_code_match:
            advice.append(f"Avoid texting or replying to promotional short code `{short_code_match.group(1)}`, which can trigger premium charges.")

        if has_attachment:
            advice.append("Do not open or download unexpected attachments or invoices from unverified senders.")

        if not advice:
            advice.extend([
                "Do not share sensitive personal, banking, or login information.",
                "Verify the sender independently through an official channel before replying.",
            ])

        if is_sms:
            advice.append("Block and report the sender number/chat in your SMS or WhatsApp app if you do not recognize them.")
        else:
            advice.append("Inspect the sender's full email address (not just the display name) and avoid replying to suspicious addresses.")
    else:
        advice.append("The content was classified as likely legitimate by the model.")

        if "otp" in lower_text or "transaction" in lower_text:
            advice.append("This looks like a transaction/OTP alert—keep the OTP strictly confidential and verify you initiated the action.")

        if urls_found:
            sample_link = urls_found[0].rstrip(".,)")
            advice.append(f"It includes a link (`{sample_link}`); still confirm the domain before signing in or entering data.")

        if has_attachment:
            advice.append("Since an attachment is mentioned, verify you were expecting the file from this sender before opening it.")

        if has_money_request or has_otp_or_bank:
            advice.append("Even when classified as safe, independently confirm any financial or account request before acting.")
        elif not any([urls_found, has_attachment, "otp" in lower_text, "transaction" in lower_text]):
            advice.append("No common scam keywords or embedded links were detected, though you should still verify unexpected requests.")

        if is_sms:
            advice.append("Confirm the sender's phone number or contact name if the message asks you to take action.")
        else:
            advice.append("Confirm the sender's email address matches the expected person or organization.")

    return {"advice": list(dict.fromkeys(advice))}
