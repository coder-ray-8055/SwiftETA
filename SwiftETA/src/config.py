from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/raw/ds_delivery_times_v1.csv"
TARGET = "delivery_minutes"
SEED = 42
RAW = ["order_time", "distance_km", "traffic_level", "items", "zone", "weather", "vehicle"]
NUM = ["distance_km", "traffic_level", "items"]
ENGINEERED = ["hour", "rush_hour", "weekend", "dist_x_traffic"]
CAT = ["zone", "weather", "vehicle"]
