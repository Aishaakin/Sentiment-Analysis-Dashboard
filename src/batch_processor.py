"""
src/batch_processor.py — CSV Batch Analysis

Accepts a CSV file with a 'text' column and runs the sentiment model
on every row, returning a list of result dicts.
"""

import csv
import io


class BatchProcessor:
    def __init__(self, model):
        self.model = model

    def process(self, file_obj, text_column: str = "text") -> list[dict]:
        """
        Process a CSV file and return sentiment predictions for each row.

        Args:
            file_obj: A file-like object (from Flask request.files).
            text_column: Column name containing the text to analyze.

        Returns:
            List of dicts: [{row_number, text, label, confidence, positive, negative}]
        """
        content = file_obj.read().decode("utf-8")
        reader = csv.DictReader(io.StringIO(content))

        if text_column not in reader.fieldnames:
            available = ", ".join(reader.fieldnames)
            raise ValueError(
                f"Column '{text_column}' not found. Available columns: {available}"
            )

        rows = list(reader)
        texts = [row[text_column].strip() for row in rows]

        # Run batch inference
        predictions = self.model.predict_batch(texts)

        results = []
        for i, (row, pred) in enumerate(zip(rows, predictions)):
            results.append({
                "row": i + 1,
                "text": texts[i][:120],  # Truncate for response size
                "label": pred["label"],
                "confidence": round(pred["confidence"], 4),
                "positive": round(pred["positive"], 4),
                "negative": round(pred["negative"], 4),
            })

        return results
