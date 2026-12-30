import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from .config import RAW, NUM, CAT, ENGINEERED

def engineer(data):
    result = data[RAW].copy()
    time = pd.to_datetime(result["order_time"], errors="raise")
    result["hour"] = time.dt.hour
    result["rush_hour"] = time.dt.hour.isin([12, 13, 19, 20, 21]).astype(int)
    result["weekend"] = (time.dt.dayofweek >= 5).astype(int)
    result["dist_x_traffic"] = result.distance_km * result.traffic_level
    return result

class Features(TransformerMixin, BaseEstimator):
    def __init__(self, engineered=True):
        self.engineered = engineered

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        columns = NUM + (ENGINEERED if self.engineered else []) + CAT
        return engineer(X)[columns]
