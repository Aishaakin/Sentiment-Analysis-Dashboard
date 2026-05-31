"""
src/openai_explainer.py — GPT-4o Sentiment Explanation Module

Sends the original text + BERT prediction to GPT-4o and asks for
a concise, human-readable explanation of why the model classified it that way.
"""

from openai import OpenAI


SYSTEM_PROMPT = """You are an expert NLP analyst. A BERT sentiment analysis model has classified a piece of text.
Your job is to explain WHY the model likely made that decision — in 1-2 sentences.
Focus on specific words, phrases, tone, or linguistic cues that drive the sentiment.
Be precise and insightful. Do not repeat the label. Do not say 'the model predicted'."""


class SentimentExplainer:
    """
    Uses OpenAI GPT-4o to generate natural language explanations
    for BERT sentiment predictions.

    Args:
        api_key: Your OpenAI API key. Set via OPENAI_API_KEY env var.
        model: OpenAI model to use (default: gpt-4o).
    """

    def __init__(self, api_key: str, model: str = "gpt-4o"):
        self.client = OpenAI(api_key=api_key)
        self.model = model

    def explain(self, text: str, label: str, confidence: float) -> str:
        """
        Generate an explanation for a sentiment prediction.

        Args:
            text: The original input text.
            label: 'POSITIVE' or 'NEGATIVE'
            confidence: Model confidence score (0.0 to 1.0)

        Returns:
            A 1-2 sentence natural language explanation.
        """
        user_message = (
            f'Text: "{text}"\n'
            f"Sentiment: {label} ({confidence:.1%} confidence)\n\n"
            f"Explain the linguistic cues that indicate this sentiment."
        )

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            max_tokens=120,
            temperature=0.4,
        )

        return response.choices[0].message.content.strip()

    def explain_batch(self, texts: list[str], labels: list[str], confidences: list[float]) -> list[str]:
        """Explain multiple predictions. Calls the API once per item."""
        return [
            self.explain(t, l, c)
            for t, l, c in zip(texts, labels, confidences)
        ]


if __name__ == "__main__":
    import os
    from dotenv import load_dotenv
    load_dotenv()

    key = os.getenv("OPENAI_API_KEY")
    if not key or key == "your-openai-api-key-here":
        print("⚠️  No OpenAI API key found. Set OPENAI_API_KEY in your .env file.")
    else:
        explainer = SentimentExplainer(api_key=key)
        text = "I waited 45 minutes and the food arrived cold. Never coming back."
        explanation = explainer.explain(text, "NEGATIVE", 0.962)
        print(f"Text       : {text}")
        print(f"Explanation: {explanation}")
