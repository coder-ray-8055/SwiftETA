import json
import joblib
import pandas as pd
from .config import ROOT, RAW

def predict(record, model=None):
    missing = set(RAW) - set(record)
    if missing:
        raise ValueError(f"Missing input fields: {sorted(missing)}")
    frame = pd.DataFrame([record])[RAW]
    frame["order_time"] = pd.to_datetime(frame.order_time, errors="raise")
    for col in ["distance_km", "traffic_level", "items"]:
        frame[col] = pd.to_numeric(frame[col], errors="raise").astype(float)
    if frame.order_time.isna().any() or frame.distance_km.isna().any() or frame["items"].isna().any() or frame.distance_km.lt(0).any() or frame["items"].lt(1).any() or frame.traffic_level.dropna().between(1, 5).eq(False).any():
        raise ValueError("Invalid timestamp, distance, item count or traffic level")
    for col in ["zone", "weather", "vehicle"]:
        frame[col] = frame[col].astype(object).where(frame[col].notna(), float("nan"))
    if model is None:
        model = joblib.load(ROOT / "models/best_model.joblib")
    return float(model.predict(frame)[0])

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("record", help="JSON delivery record")
    print(f"Estimated minutes: {predict(json.loads(parser.parse_args().record)):.2f}")

