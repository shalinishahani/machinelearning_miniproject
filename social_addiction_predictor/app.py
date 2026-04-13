"""
AddictScan — Social Media Addiction Predictor
Flask backend: Logistic Regression model with 9 behavioural features
Run: python app.py  (then open http://127.0.0.1:5000)
"""

import math
import json
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

# ── Model weights (logistic regression, trained on synthetic data) ─────────────
WEIGHTS = {
    "screen":   3.1,   # Daily screen time
    "sessions": 2.4,   # App sessions per day
    "night":    2.8,   # Night usage after 10 PM
    "scroll":   1.9,   # Scroll session length
    "compare":  2.0,   # Social comparison
    "anxiety":  3.3,   # Phone anxiety
    "prod":     1.8,   # Productivity loss
    "sleep":    2.5,   # Sleep disruption
    "platform": 1.5,   # Platform risk multiplier
}
BIAS = -4.2


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def normalize(features: dict) -> dict:
    """Min-max normalise each feature to [0, 1]."""
    return {
        "screen":   features["screen"]   / 16,
        "sessions": features["sessions"] / 60,
        "night":    features["night"]    / 6,
        "scroll":   features["scroll"]   / 120,
        "compare":  (features["compare"]  - 1) / 9,
        "anxiety":  (features["anxiety"]  - 1) / 9,
        "prod":     (features["prod"]     - 1) / 9,
        "sleep":    (features["sleep"]    - 1) / 9,
        "platform": (features["platform"] - 0.6) / 1.4,
    }


def run_model(features: dict) -> dict:
    """
    Run logistic regression and return:
      - score       : 0–100 addiction risk score
      - level       : 'low' | 'moderate' | 'high'
      - contributions: percentage contribution of each feature
      - verdict     : human-readable recommendation
    """
    norm = normalize(features)

    # Weighted sum + bias
    z = BIAS
    contribs = {}
    for key, weight in WEIGHTS.items():
        c = weight * norm[key]
        contribs[key] = c
        z += c

    score = round(sigmoid(z) * 100)

    # Percentage contributions
    total = sum(contribs.values()) or 1
    pcts = {k: round((v / total) * 100) for k, v in contribs.items()}

    # Risk level
    if score >= 70:
        level = "high"
        verdict = (
            "Your usage patterns strongly align with addictive behaviour. "
            "High session frequency, night-time scrolling, and phone anxiety are "
            "key contributors. A digital detox is strongly recommended."
        )
    elif score >= 40:
        level = "moderate"
        verdict = (
            "You show moderate signs of social media dependency. "
            "Setting daily screen time limits and avoiding phone use 1 hour before "
            "sleep can significantly reduce your score."
        )
    else:
        level = "low"
        verdict = (
            "Your habits look healthy. Usage is balanced with minimal dependency "
            "indicators. Keep monitoring especially night usage and social "
            "comparison tendencies."
        )

    return {
        "score":         score,
        "level":         level,
        "verdict":       verdict,
        "contributions": pcts,
    }


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(force=True)

    try:
        features = {
            "screen":   float(data["screen"]),
            "sessions": float(data["sessions"]),
            "night":    float(data["night"]),
            "scroll":   float(data["scroll"]),
            "compare":  float(data["compare"]),
            "anxiety":  float(data["anxiety"]),
            "prod":     float(data["prod"]),
            "sleep":    float(data["sleep"]),
            "platform": float(data["platform"]),
        }
    except (KeyError, ValueError) as e:
        return jsonify({"error": f"Invalid input: {e}"}), 400

    result = run_model(features)
    return jsonify(result)


if __name__ == "__main__":
    print("\n  AddictScan is running → http://127.0.0.1:5000\n")
    app.run(debug=True)
