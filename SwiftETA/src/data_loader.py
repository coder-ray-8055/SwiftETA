import pandas as pd
from .config import DATA, RAW, TARGET

def load_data(path=DATA):
    data = pd.read_csv(path, parse_dates=["order_time"])
    required = {"delivery_id", TARGET, *RAW}
    if not required.issubset(data.columns):
        raise ValueError(f"Missing columns: {required - set(data.columns)}")
    return data
