from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from .config import NUM, CAT, ENGINEERED
from .feature_engineering import Features

def preprocess(engineered=True):
    return ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), NUM + (ENGINEERED if engineered else [])),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="unknown")), ("encode", OneHotEncoder(handle_unknown="ignore"))]), CAT),
    ])

def pipeline(model, engineered=True):
    return Pipeline([("features", Features(engineered)), ("preprocess", preprocess(engineered)), ("model", model)])
