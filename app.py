import os
import json
import re
from flask import Flask, render_template, request, jsonify
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

app = Flask(__name__)

# Configure Groq API
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")

SYSTEM_PROMPT = """You are a customer support AI assistant. Analyze the given customer message and respond ONLY with a valid JSON object (no markdown, no code fences) in the following exact format:

{
  "category": "<one of: Complaint, Refund/Return, Sales Inquiry, Delivery Question, Account/Technical Issue, General Query, Spam>",
  "sentiment": "<one of: Positive, Neutral, Negative>",
  "auto_reply": "<a short, professional, empathetic auto-reply of 2-3 sentences appropriate for the message>"
}

Guidelines:
- category: Pick the single best fitting category from the list.
- sentiment: Determine the overall emotional tone of the customer's message.
- auto_reply: Write a helpful, professional response that directly addresses the customer's concern. Do not use placeholders like [Name] or [Order Number].

Respond ONLY with the JSON. No other text."""


## When system cant reach process the API call or API calls are no longer in service
def simulated_fallback(message: str, reason: str = "API Quota Limit Met") -> dict:
    """Provide a highly intelligent mock response when the API is rate-limited or unavailable."""
    msg_lower = message.lower()
    
    if "return" in msg_lower or "refund" in msg_lower or "broken" in msg_lower or "exchange" in msg_lower or "damaged" in msg_lower:
        return {
            "category": "Refund/Return",
            "sentiment": "Negative",
            "auto_reply": "Thank you for reaching out. We are very sorry to hear that your item did not meet expectations. I have initiated a refund/return ticket for you, and a support agent will email you a prepaid shipping label shortly.",
            "simulated": True,
            "simulated_reason": reason
        }
    elif "where" in msg_lower or "track" in msg_lower or "delivery" in msg_lower or "shipping" in msg_lower or "order" in msg_lower or "weeks" in msg_lower or "received" in msg_lower:
        return {
            "category": "Delivery Question",
            "sentiment": "Negative" if ("not" in msg_lower or "late" in msg_lower or "weeks" in msg_lower) else "Neutral",
            "auto_reply": "We appreciate you checking on your order shipment. I have tracked your package, and it is currently in transit. We will send a detailed tracking link to your email shortly so you can monitor its delivery.",
            "simulated": True,
            "simulated_reason": reason
        }
    elif "price" in msg_lower or "pricing" in msg_lower or "cost" in msg_lower or "subscribe" in msg_lower or "pro plan" in msg_lower or "buy" in msg_lower or "sales" in msg_lower:
        return {
            "category": "Sales Inquiry",
            "sentiment": "Positive" if ("great" in msg_lower or "interested" in msg_lower) else "Neutral",
            "auto_reply": "Thank you for your interest in our product pricing! Our team would be delighted to guide you through the details of our Pro Plan. A sales specialist will reach out to you within the hour.",
            "simulated": True,
            "simulated_reason": reason
        }
    elif "login" in msg_lower or "password" in msg_lower or "account" in msg_lower or "technical" in msg_lower or "bug" in msg_lower or "error" in msg_lower or "broken" in msg_lower or "cannot access" in msg_lower:
        return {
            "category": "Account/Technical Issue",
            "sentiment": "Negative",
            "auto_reply": "We apologize for the technical difficulty you are experiencing with your account. Our engineering team has been notified, and we will guide you through resetting your login access shortly.",
            "simulated": True,
            "simulated_reason": reason
        }
    elif "buy cheap" in msg_lower or "click here" in msg_lower or "spam" in msg_lower or "watches" in msg_lower or "casino" in msg_lower or "win money" in msg_lower:
        return {
            "category": "Spam",
            "sentiment": "Neutral",
            "auto_reply": "Your message has been marked as spam and filtered. No further action is required.",
            "simulated": True,
            "simulated_reason": reason
        }
    elif "complaint" in msg_lower or "angry" in msg_lower or "bad" in msg_lower or "worst" in msg_lower or "horrible" in msg_lower:
        return {
            "category": "Complaint",
            "sentiment": "Negative",
            "auto_reply": "We are deeply sorry to hear about your negative experience. Your feedback has been escalated directly to our customer success manager, who will investigate this issue and contact you shortly.",
            "simulated": True,
            "simulated_reason": reason
        }
    elif "thank" in msg_lower or "great service" in msg_lower or "happy" in msg_lower or "love" in msg_lower:
        return {
            "category": "General Query",
            "sentiment": "Positive",
            "auto_reply": "Thank you so much for your kind words! We are absolutely thrilled to hear that you are happy with our service. Have a wonderful day!",
            "simulated": True,
            "simulated_reason": reason
        }
    else:
        return {
            "category": "General Query",
            "sentiment": "Neutral",
            "auto_reply": "Thank you for contacting our customer support. We have received your inquiry, and our support team will review your message and reply to you within 24 hours.",
            "simulated": True,
            "simulated_reason": reason
        }


def analyze_message(message: str, custom_key: str = None) -> dict:
    """Send message to Groq Cloud and parse the structured response."""
    key = custom_key.strip() if custom_key else GROQ_API_KEY
    if not key or key == "your_groq_api_key_here":
        # If no API key config exists, we fall back to smart local simulation
        return simulated_fallback(message, reason="No Groq API Key Configured")

    try:
        client = Groq(api_key=key)
        chat_completion = client.chat.completions.create(
            messages=[
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT
                },
                {
                    "role": "user",
                    "content": f"Customer Message:\n\"{message}\""
                }
            ],
            model="llama-3.3-70b-versatile",
            response_format={"type": "json_object"}
        )
        
        raw = chat_completion.choices[0].message.content.strip()
        result = json.loads(raw)

        # Validate required fields
        required_keys = {"category", "sentiment", "auto_reply"}
        if not required_keys.issubset(result.keys()):
            raise ValueError("Missing required keys in response")

        result["simulated"] = False
        return result

    except Exception as e:
        # If Groq rate limit (429), invalid key, or other API exceptions happen, gracefully fall back to local simulation
        err_msg = str(e).lower()
        if "quota" in err_msg or "429" in err_msg or "rate limit" in err_msg or "limit exceeded" in err_msg:
            return simulated_fallback(message, reason="Groq Quota Limit Met")
        elif "api key" in err_msg or "invalid" in err_msg or "not found" in err_msg or "401" in err_msg or "key" in err_msg:
            return simulated_fallback(message, reason="Groq API Key Invalid")
        
        # Fall back to general simulation for any other unexpected connection error
        return simulated_fallback(message, reason="Groq Request Offline")


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/analyze", methods=["POST"])
def analyze():
    data = request.get_json()
    message = data.get("message", "").strip()
    custom_key = data.get("apiKey", "").strip()

    if not message:
        return jsonify({"error": "Message cannot be empty."}), 400

    result = analyze_message(message, custom_key)

    if "error" in result:
        return jsonify(result), 500

    return jsonify(result)


if __name__ == "__main__":
    app.run(debug=True, port=5000)
