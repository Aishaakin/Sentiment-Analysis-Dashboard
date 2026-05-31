"""
src/model.py — PyTorch BERT Sentiment Model Wrapper

Uses HuggingFace Transformers to load a fine-tuned BERT model.
Falls back to the pretrained distilbert-base-uncased-finetuned-sst-2-english
if local weights are not found (no training required for quick demo).
"""

import os
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models", "bert_sentiment")
FALLBACK_MODEL = "distilbert-base-uncased-finetuned-sst-2-english"

LABELS = ["NEGATIVE", "POSITIVE"]


class SentimentModel:
    """
    Wraps a HuggingFace sequence classification model for binary sentiment.

    Usage:
        model = SentimentModel()
        result = model.predict("This movie was fantastic!")
        # {'label': 'POSITIVE', 'confidence': 0.987, 'positive': 0.987, 'negative': 0.013}
    """

    def __init__(self, model_path: str = None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Prefer locally fine-tuned weights, fall back to HuggingFace Hub
        if model_path:
            load_from = model_path
        elif os.path.isdir(MODEL_DIR):
            load_from = MODEL_DIR
            print(f"✅ Loading fine-tuned model from {MODEL_DIR}")
        else:
            load_from = FALLBACK_MODEL
            print(f"ℹ️  Local model not found. Loading pretrained: {FALLBACK_MODEL}")

        self.tokenizer = AutoTokenizer.from_pretrained(load_from)
        self.model = AutoModelForSequenceClassification.from_pretrained(load_from)
        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def predict(self, text: str, max_length: int = 512) -> dict:
        """
        Run inference on a single text string.

        Args:
            text: Input text to classify.
            max_length: Max token length (BERT supports up to 512).

        Returns:
            dict with keys: label, confidence, positive, negative
        """
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=max_length
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        logits = self.model(**inputs).logits
        probs = F.softmax(logits, dim=-1).squeeze().tolist()

        # probs[0] = negative, probs[1] = positive
        if isinstance(probs, float):
            probs = [probs, 1 - probs]

        predicted_idx = int(torch.argmax(logits, dim=-1).item())
        label = LABELS[predicted_idx]
        confidence = probs[predicted_idx]

        return {
            "label": label,
            "confidence": confidence,
            "negative": probs[0],
            "positive": probs[1],
        }

    def predict_batch(self, texts: list[str], batch_size: int = 16) -> list[dict]:
        """Run inference on a list of texts in mini-batches."""
        results = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i: i + batch_size]
            inputs = self.tokenizer(
                batch,
                return_tensors="pt",
                truncation=True,
                padding=True,
                max_length=512
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            with torch.no_grad():
                logits = self.model(**inputs).logits

            probs = F.softmax(logits, dim=-1).tolist()
            for j, prob in enumerate(probs):
                idx = int(torch.argmax(logits[j]).item())
                results.append({
                    "label": LABELS[idx],
                    "confidence": prob[idx],
                    "negative": prob[0],
                    "positive": prob[1],
                })
        return results


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true", help="Download and cache pretrained model")
    parser.add_argument("--test", type=str, help="Test with a custom string")
    args = parser.parse_args()

    model = SentimentModel()

    if args.test:
        result = model.predict(args.test)
        print(f"\nText      : {args.test}")
        print(f"Label     : {result['label']}")
        print(f"Confidence: {result['confidence']:.2%}")
    else:
        # Quick sanity check
        tests = [
            "I absolutely love this product, it changed my life!",
            "Terrible experience, complete waste of money.",
            "It was okay, nothing special but not bad either.",
        ]
        print("\n🧪 Running sanity checks...\n")
        for t in tests:
            r = model.predict(t)
            bar = "█" * int(r["confidence"] * 20)
            print(f"  [{r['label']:8s}] {bar:<20s} {r['confidence']:.1%}  |  {t[:60]}")
