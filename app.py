"""
SentimentAI — Flask Application Entry Point
"""

import os
from flask import Flask, request, jsonify, render_template
from dotenv import load_dotenv
from src.model import SentimentModel
from src.openai_explainer import SentimentExplainer
from src.batch_processor import BatchProcessor

load_dotenv()

app = Flask(__name__)

# Initialize model and explainer (lazy-loaded on first request)
_model = None
_explainer = None


def get_model():
    global _model
    if _model is None:
        _model = SentimentModel()
    return _model


def get_explainer():
    global _explainer
    if _explainer is None:
        _explainer = SentimentExplainer(api_key=os.getenv("OPENAI_API_KEY"))
    return _explainer


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/analyze", methods=["POST"])
def analyze():
    """Single text sentiment analysis endpoint."""
    data = request.get_json()
    if not data or "text" not in data:
        return jsonify({"error": "Missing 'text' field in request body"}), 400

    text = data["text"].strip()
    if not text:
        return jsonify({"error": "Text cannot be empty"}), 400

    # Run BERT inference
    model = get_model()
    result = model.predict(text)

    # Get GPT-4o explanation (optional — skipped if no API key)
    explanation = None
    openai_key = os.getenv("OPENAI_API_KEY")
    if openai_key and openai_key != "your-openai-api-key-here":
        try:
            explainer = get_explainer()
            explanation = explainer.explain(
                text=text,
                label=result["label"],
                confidence=result["confidence"]
            )
        except Exception as e:
            explanation = f"(Explanation unavailable: {str(e)})"
    else:
        explanation = "Add your OpenAI API key to .env to enable GPT-4o explanations."

    return jsonify({
        "label": result["label"],
        "confidence": round(result["confidence"], 4),
        "scores": {
            "positive": round(result["positive"], 4),
            "negative": round(result["negative"], 4),
        },
        "explanation": explanation,
        "model": "bert-base-uncased-finetuned-sst2",
        "llm": "gpt-4o"
    })


@app.route("/api/batch", methods=["POST"])
def batch_analyze():
    """Batch CSV analysis endpoint."""
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    if not file.filename.endswith(".csv"):
        return jsonify({"error": "File must be a .csv"}), 400

    model = get_model()
    processor = BatchProcessor(model)

    try:
        results = processor.process(file)
        return jsonify({"results": results, "count": len(results)})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/health")
def health():
    return jsonify({"status": "ok", "model_loaded": _model is not None})


if __name__ == "__main__":
    port = int(os.getenv("PORT", 5000))
    debug = os.getenv("FLASK_DEBUG", "false").lower() == "true"
    print(f"🧠 SentimentAI running on http://localhost:{port}")
    app.run(host="0.0.0.0", port=port, debug=debug)
