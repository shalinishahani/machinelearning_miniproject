# AddictScan — Social Media Addiction Predictor
### Flask + Logistic Regression · Python Backend · 9 Features

---

## Project Structure

```
social_addiction_predictor/
├── app.py                  ← Flask backend (ML model lives here)
├── requirements.txt        ← Python dependencies
├── README.md
└── templates/
    └── index.html          ← Frontend UI (served by Flask)
```

---

## How to Run in VS Code

### Step 1 — Open the folder
```
File → Open Folder → select `social_addiction_predictor/`
```

### Step 2 — Open a Terminal
```
Terminal → New Terminal   (or Ctrl + `)
```

### Step 3 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 4 — Run the server
```bash
python app.py
```

### Step 5 — Open in browser
```
http://127.0.0.1:5000
```

---

## How the Model Works

| Step | Description |
|------|-------------|
| **Input** | 9 behavioural features from sliders |
| **Normalise** | Min-max scaling per feature |
| **Weighted sum** | `z = bias + Σ(wᵢ × xᵢ)` |
| **Sigmoid** | `P = 1 / (1 + e^(-z))` → score 0–100 |
| **Classify** | Low < 40 · Moderate 40–69 · High ≥ 70 |

### Feature Weights
| Feature | Weight |
|---------|--------|
| Phone anxiety | 3.3 |
| Screen time | 3.1 |
| Night usage | 2.8 |
| Sleep disruption | 2.5 |
| Sessions/day | 2.4 |
| Social comparison | 2.0 |
| Scroll depth | 1.9 |
| Productivity loss | 1.8 |
| Platform type | 1.5 |

---

## API Endpoint

**POST** `/predict`

**Request body (JSON):**
```json
{
  "screen": 8,
  "sessions": 20,
  "night": 2.5,
  "scroll": 45,
  "compare": 7,
  "anxiety": 8,
  "prod": 6,
  "sleep": 7,
  "platform": 2.0
}
```

**Response:**
```json
{
  "score": 82,
  "level": "high",
  "verdict": "Your usage patterns strongly align with addictive behaviour...",
  "contributions": {
    "anxiety": 22,
    "screen": 18,
    "night": 16,
    ...
  }
}
```
