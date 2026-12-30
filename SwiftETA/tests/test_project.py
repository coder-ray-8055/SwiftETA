import hashlib
import json
import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from src.config import DATA, ROOT, RAW, TARGET, NUM, CAT
from src.data_loader import load_data
from src.feature_engineering import engineer
from src.preprocessing import pipeline
from src.evaluate import metrics, improvement
from src.predict import predict

@pytest.fixture(scope="module")
def data():
    return load_data()

def test_source(data):
    assert data.shape == (2000,9)
    assert data.delivery_id.is_unique
    assert data[TARGET].gt(0).all()
    assert set(RAW + [TARGET,"delivery_id"]) == set(data.columns)
    metadata = json.loads((ROOT/"models/model_metadata.json").read_text())
    assert hashlib.sha256(DATA.read_bytes()).hexdigest() == metadata["dataset_sha256"]

def test_features(data):
    e = engineer(data)
    assert e.rush_hour.sum() == 1105
    assert e.weekend.sum() == 583
    assert np.allclose(e.dist_x_traffic,data.distance_km*data.traffic_level,equal_nan=True)
    assert np.array_equal(e.hour,data.order_time.dt.hour)
    assert np.array_equal(e.weekend,data.order_time.dt.dayofweek.ge(5))
    assert np.array_equal(e.rush_hour,data.order_time.dt.hour.isin([12,13,19,20,21]))
    pd.testing.assert_frame_equal(e,engineer(data[RAW]))

def test_split(data):
    a,b = train_test_split(data,test_size=.2,random_state=42)
    c,d = train_test_split(data,test_size=.2,random_state=42)
    assert (len(a),len(b)) == (1600,400)
    assert not set(a.index)&set(b.index)
    assert a.index.equals(c.index) and b.index.equals(d.index)

def test_preprocessing(data):
    train,test = train_test_split(data,test_size=.2,random_state=42)
    model = pipeline(LinearRegression()).fit(train[RAW],train[TARGET])
    pre=model["preprocess"]
    assert np.allclose(pre.named_transformers_["num"].statistics_,engineer(train)[NUM+["hour","rush_hour","weekend","dist_x_traffic"]].median())
    cat=pre.named_transformers_["cat"]
    assert "unknown" in cat["encode"].categories_[1]
    assert not any("delivery_id" in n or TARGET in n for n in pre.get_feature_names_out())
    record=test[RAW].iloc[[0]].copy()
    record["zone"]="unseen zone"
    record["weather"]=np.nan
    record["traffic_level"]=np.nan
    assert np.isfinite(model.predict(record)).all()

def test_metrics():
    m=metrics([1,2,3],[1,2,5])
    assert m["test_mae"]==pytest.approx(2/3)
    assert m["test_rmse"]==pytest.approx(np.sqrt(4/3))
    assert m["test_r2"]==pytest.approx(-1)
    assert improvement(8,4)==50

def test_reference(data):
    checks=json.loads((ROOT/"reports/results/official_checks.json").read_text())
    assert all(checks.values())
    cv=pd.read_csv(ROOT/"reports/results/cross_validation_results.csv")
    assert cv.shape[0]==5
    assert cv[[f"fold_{i}" for i in range(1,6)]].notna().all().all()
    a,b=train_test_split(data,test_size=.2,random_state=42)
    p=pd.read_csv(ROOT/"reports/results/predictions.csv")
    assert np.allclose(p.loc[p.model=="Baseline","predicted"],a[TARGET].mean())
    assert set(p.delivery_id)==set(b.delivery_id)

def test_reload_and_inference(data):
    model=joblib.load(ROOT/"models/best_model.joblib")
    p=pd.read_csv(ROOT/"reports/results/predictions.csv")
    selected=json.loads((ROOT/"models/model_metadata.json").read_text())["model"]
    p=p[p.model==selected]
    rows=data.set_index("delivery_id").loc[p.delivery_id,RAW]
    assert np.allclose(model.predict(rows),p.predicted)
    record=rows.iloc[0].to_dict()
    assert np.isfinite(predict(record,model))
    assert np.isfinite(predict(dict(record,weather=None,traffic_level=None,zone="new"),model))
    with pytest.raises(ValueError):
        predict(dict(record,distance_km=-1),model)
    with pytest.raises(ValueError):
        predict({},model)
