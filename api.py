"""Minimal Flask REST API around the trained pipeline.

This mirrors what the IBM original did (serve the model over HTTP) but without
any cloud lock-in: it loads the local .joblib file and serves predictions.

Run from the project root:

    python app/api.py

Then POST a customer JSON:

    curl -X POST http://localhost:5000/predict \
         -H "Content-Type: application/json" \
         -d @examples/sample_request.json
"""

from __future__ import annotations

import sys
from pathlib import Path

from flask import Flask, jsonify, request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.predict import predict  # noqa: E402

app = Flask(__name__)


@app.get("/health")
def health():
    return jsonify({"status": "ok"})


@app.post("/predict")
def predict_endpoint():
    payload = request.get_json(force=True)
    # Accept a single object or a list of objects.
    try:
        results = predict(payload)
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 503
    except Exception as exc:  # bad/missing fields
        return jsonify({"error": f"invalid input: {exc}"}), 400
    return jsonify({"predictions": results})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
