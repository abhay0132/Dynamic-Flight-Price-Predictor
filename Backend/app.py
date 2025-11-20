from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import pandas as pd
import numpy as np
import joblib
import os

# App
app = FastAPI(title="Dynamic Flight Pricing API")

# CORS (allow react dev server)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],            # use specific origins in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Paths (app runs from Backend/ directory)
BASE_DIR = os.path.dirname(__file__)
DATA_PATH = os.path.join(BASE_DIR, "../dataset/airlines_flights_data.csv")
MODEL_PATH = os.path.join(BASE_DIR, "model.joblib")

# Load dataset to derive valid options
if not os.path.exists(DATA_PATH):
    raise RuntimeError(f"Dataset not found at {DATA_PATH}. Place airlines_flights_data.csv in dataset/")

df = pd.read_csv(DATA_PATH)

# Coerce to strings for categorical lists; dropna to avoid None showing up
def _unique_sorted(col):
    if col not in df.columns:
        return []
    return sorted([str(x) for x in df[col].dropna().unique()])

ALLOWED_AIRLINES = _unique_sorted("airline")
ALLOWED_SOURCE = _unique_sorted("source_city")
ALLOWED_DEST = _unique_sorted("destination_city")
ALLOWED_CLASS = _unique_sorted("class")
ALLOWED_STOPS = _unique_sorted("stops")
ALLOWED_DEP_TIME = _unique_sorted("departure_time")
ALLOWED_ARR_TIME = _unique_sorted("arrival_time")

# Load model
if not os.path.exists(MODEL_PATH):
    raise RuntimeError(f"Model not found at {MODEL_PATH}. Train model and save as model.joblib in Backend/")

model = joblib.load(MODEL_PATH)


# Pydantic request schema
class PredictRequest(BaseModel):
    airline: str
    source_city: str
    destination_city: str
    departure_time: str
    arrival_time: Optional[str] = None
    stops: str
    class_type: str
    duration: float
    days_left: int
    departure_hour: Optional[int] = None


@app.get("/options")
def options():
    """Return allowed dropdown options for the frontend"""
    return {
        "airlines": ALLOWED_AIRLINES,
        "sources": ALLOWED_SOURCE,
        "destinations": ALLOWED_DEST,
        "classes": ALLOWED_CLASS,
        "stops": ALLOWED_STOPS,
        "departure_times": ALLOWED_DEP_TIME,
        "arrival_times": ALLOWED_ARR_TIME,
    }


def sanitize_and_validate(d: dict):
    """Return sanitized dict or raise HTTPException(400) with message."""
    # Basic presence
    required = ["airline", "source_city", "destination_city", "departure_time", "stops", "class_type"]
    for r in required:
        if r not in d or d[r] is None or str(d[r]).strip() == "":
            raise HTTPException(status_code=400, detail=f"Missing required field: {r}")

    # Convert to strings trimmed
    for k in ["airline", "source_city", "destination_city", "departure_time", "arrival_time", "stops", "class_type"]:
        if d.get(k) is None:
            d[k] = ""
        else:
            d[k] = str(d[k]).strip()

   # Validate categorical membership
    if d["airline"] not in ALLOWED_AIRLINES:
      raise HTTPException(status_code=400, detail="Invalid airline or no flights found.")

    if d["source_city"] not in ALLOWED_SOURCE:
      raise HTTPException(status_code=400, detail="Invalid source city or no flights found.")

    if d["destination_city"] not in ALLOWED_DEST:
      raise HTTPException(status_code=400, detail="Invalid destination city or no flights found.")

    # NEW RULE: Source and destination cannot be the same
    if d["source_city"] == d["destination_city"]:
      raise HTTPException(status_code=400, detail="Source and destination cannot be the same.")

    if d["class_type"] not in ALLOWED_CLASS:
      raise HTTPException(status_code=400, detail="Invalid class type.")

    if d["stops"] not in ALLOWED_STOPS:
      raise HTTPException(status_code=400, detail="Invalid stops value.")

    if d["departure_time"] not in ALLOWED_DEP_TIME:
      raise HTTPException(status_code=400, detail="Invalid departure_time value.")

# arrival_time: if empty → default to departure_time
    if not d["arrival_time"]:
      d["arrival_time"] = d["departure_time"]
    elif d["arrival_time"] not in ALLOWED_ARR_TIME:
      raise HTTPException(status_code=400, detail="Invalid arrival_time value.")


    # Numeric sanitization and limits
    try:
        duration = float(d.get("duration", 1.0))
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid duration value.")
    if duration <= 0 or duration > 24:
        raise HTTPException(status_code=400, detail="Invalid duration: must be between 0 and 24 hours.")
    d["duration"] = float(duration)

    try:
        days_left = int(float(d.get("days_left", 0)))
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid days_left value.")
    if days_left < 0 or days_left > 365:
        raise HTTPException(status_code=400, detail="days_left must be between 0 and 365.")
    d["days_left"] = days_left

    # departure_hour default random if missing; ensure 0-23
    dh = d.get("departure_hour")
    if dh is None or dh == "":
        d["departure_hour"] = int(np.random.randint(4, 22))
    else:
        try:
            dh_i = int(dh)
        except Exception:
            raise HTTPException(status_code=400, detail="Invalid departure_hour.")
        if dh_i < 0 or dh_i > 23:
            raise HTTPException(status_code=400, detail="departure_hour must be 0-23.")
        d["departure_hour"] = dh_i

    return d


def build_input_df(d: dict):
    # Build a DataFrame consistent with the training pipeline features
    input_df = pd.DataFrame([{
        "airline": d["airline"],
        "source_city": d["source_city"],
        "destination_city": d["destination_city"],
        "departure_time": d["departure_time"],
        "arrival_time": d["arrival_time"],
        "stops": d["stops"],
        "class": d["class_type"],
        "duration": d["duration"],
        "days_left": d["days_left"],
        "departure_hour": d["departure_hour"],
    }])
    # Fill any accidental NaNs with safe defaults
    input_df = input_df.fillna({
        "duration": 1.0,
        "days_left": 30,
        "departure_hour": 10,
        "arrival_time": d["departure_time"]
    })
    return input_df


@app.post("/predict")
def predict_price(req: PredictRequest):
    payload = req.dict()
    # sanitize & validate or raise HTTPException(400,...)
    clean = sanitize_and_validate(payload)
    input_df = build_input_df(clean)

    try:
        pred = model.predict(input_df)[0]
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

    return {"predicted_price": float(pred)}


@app.post("/optimize")
def optimize_price(req: PredictRequest):
    payload = req.dict()
    clean = sanitize_and_validate(payload)
    input_df = build_input_df(clean)

    # Get baseline price safely
    try:
        base = model.predict(input_df)[0]
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

    p0 = float(base)
    capacity = 150  # example, ideally per-flight

    def demand_at_price(p):
        # simple logistic-like surrogate; replace with learned demand model if available
        k = max(50, p0 * 0.2)
        prob = 1.0 / (1.0 + np.exp((p - p0) / k))
        return capacity * prob

    multipliers = np.linspace(0.6, 1.6, 41)
    best = {"price": p0, "revenue": p0 * demand_at_price(p0)}

    for m in multipliers:
        p = p0 * m
        r = p * demand_at_price(p)
        if r > best["revenue"]:
            best = {"price": p, "revenue": r}

    return {
        "baseline_price": float(p0),
        "optimized_price": float(best["price"]),
        "expected_revenue": float(best["revenue"]),
    }
