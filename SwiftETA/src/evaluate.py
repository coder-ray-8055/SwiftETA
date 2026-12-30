import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def metrics(actual, predicted):
    return {"test_mae": mean_absolute_error(actual, predicted),
            "test_rmse": np.sqrt(mean_squared_error(actual, predicted)),
            "test_r2": r2_score(actual, predicted)}

def improvement(baseline, value):
    return 100 * (baseline - value) / baseline
