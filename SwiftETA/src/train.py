import hashlib
import json
import platform
import importlib.metadata as md
import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.inspection import permutation_importance
from .config import ROOT, DATA, RAW, TARGET, SEED, ENGINEERED, NUM
from .data_loader import load_data
from .feature_engineering import engineer
from .preprocessing import pipeline
from .evaluate import metrics, improvement

def run():
    d = load_data()
    out = ROOT / "reports/results"
    X_train, X_test, y_train, y_test = train_test_split(d[RAW], d[TARGET], test_size=.2, random_state=SEED)
    folds = list(KFold(n_splits=5).split(X_train))
    experiments = {"Baseline": pipeline(DummyRegressor(strategy="mean")),
                   "Linear original": pipeline(LinearRegression(), False),
                   "Linear engineered": pipeline(LinearRegression()),
                   "Forest original": pipeline(RandomForestRegressor(n_estimators=200, random_state=SEED), False),
                   "Forest engineered": pipeline(RandomForestRegressor(n_estimators=200, random_state=SEED))}
    cv_rows = []
    for name, model in experiments.items():
        scores = -cross_val_score(model, X_train, y_train, cv=folds, scoring="neg_mean_absolute_error")
        cv_rows.append({"model": name, **{f"fold_{i+1}": s for i,s in enumerate(scores)}, "cv_mae": scores.mean(), "cv_std": scores.std()})
    cv = pd.DataFrame(cv_rows).set_index("model")
    cv.to_csv(out / "cross_validation_results.csv")
    comparison = []
    for family in ["Linear", "Forest"]:
        a, b = cv.loc[family+" original"], cv.loc[family+" engineered"]
        comparison.append({"family": family, "original_mae": a.cv_mae, "original_std": a.cv_std, "engineered_mae": b.cv_mae, "engineered_std": b.cv_std, "absolute_improvement": a.cv_mae-b.cv_mae, "percentage_improvement": improvement(a.cv_mae,b.cv_mae)})
    features = pd.DataFrame(comparison)
    features.to_csv(out/"feature_comparison.csv", index=False)
    selected = cv.loc[["Linear engineered","Forest engineered"]].cv_mae.idxmin()
    (out/"selection.json").write_text(json.dumps({"selected": selected, "reason": "Lowest training CV MAE among official engineered models; selected before test evaluation."}, indent=2))
    rows, predictions = [], []
    for name in ["Baseline","Linear engineered","Forest engineered"]:
        model = experiments[name].fit(X_train,y_train)
        p = model.predict(X_test)
        if name == "Baseline":
            assert np.allclose(p, y_train.mean())
            baseline = metrics(y_test,p)["test_mae"]
        rows.append({"model":name, "cv_mae":cv.loc[name,"cv_mae"], "cv_std":cv.loc[name,"cv_std"], **metrics(y_test,p), "baseline_improvement_pct": improvement(baseline,metrics(y_test,p)["test_mae"])})
        predictions.append(pd.DataFrame({"delivery_id":d.loc[X_test.index,"delivery_id"],"actual":y_test,"predicted":p,"residual":y_test-p,"absolute_error":abs(y_test-p),"model":name}))
    result = pd.DataFrame(rows)
    result.to_csv(out/"model_comparison.csv",index=False)
    pred = pd.concat(predictions)
    pred.to_csv(out/"predictions.csv",index=False)
    best = experiments[selected]
    joblib.dump(best, ROOT/"models/best_model.joblib")
    assert np.allclose(joblib.load(ROOT/"models/best_model.joblib").predict(X_test),best.predict(X_test))
    # Permutation importance uses a validation subset of training rows only.
    xa, xb, ya, yb = train_test_split(X_train,y_train,test_size=.2,random_state=SEED)
    forest = pipeline(RandomForestRegressor(n_estimators=200,random_state=SEED)).fit(xa,ya)
    importance = permutation_importance(forest,xb,yb,scoring="neg_mean_absolute_error",n_repeats=5,random_state=SEED)
    imp = pd.DataFrame({"feature":RAW,"importance":importance.importances_mean,"std":importance.importances_std}).sort_values("importance",ascending=False)
    imp.to_csv(out/"feature_importance.csv",index=False)
    linear = experiments["Linear engineered"]
    coef = pd.DataFrame({"feature":linear["preprocess"].get_feature_names_out(),"coefficient":linear["model"].coef_})
    coef.to_csv(out/"coefficients.csv",index=False)
    e = engineer(d)
    reference = result.set_index("model").test_mae
    checks = {"rush_hour":int(e.rush_hour.sum())==1105,"weekend":int(e.weekend.sum())==583,"interaction":bool(np.allclose(e.dist_x_traffic,d.distance_km*d.traffic_level,equal_nan=True)),
              "leakage_heuristic":all(abs(e[c].corr(d[TARGET]))<=.95 and "minutes" not in c for c in NUM+ENGINEERED),
              "baseline":abs(reference["Baseline"]-8.56)<.01,"linear":abs(reference["Linear engineered"]-4.8)<.03,"forest":abs(reference["Forest engineered"]-5.17)<.15}
    (out/"official_checks.json").write_text(json.dumps({k: bool(v) for k, v in checks.items()},indent=2))
    metadata = {"model":selected,"parameters":best["model"].get_params(),"inputs":RAW,"engineered":ENGINEERED,"seed":SEED,"training_rows":len(X_train),"dataset_sha256":hashlib.sha256(DATA.read_bytes()).hexdigest(),"metrics":result.loc[result.model==selected].iloc[0].to_dict(),"python":platform.python_version(),"versions":{p:md.version(p) for p in ["pandas","numpy","scikit-learn","joblib","matplotlib","seaborn"]}}
    (ROOT/"models/model_metadata.json").write_text(json.dumps(metadata,indent=2))
    return d, X_train, X_test, y_train, y_test, cv, features, result, pred, imp, coef, checks, selected

if __name__ == "__main__":
    from .reporting import generate
    generate(run())

