import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from .config import ROOT, TARGET
from .feature_engineering import engineer
from .predict import predict

COLORS = ["#6366F1","#06B6D4","#F59E0B"]
sns.set_theme(style="whitegrid", palette=COLORS, rc={"figure.facecolor":"#F8FAFC","axes.facecolor":"#F8FAFC","text.color":"#0F172A","axes.labelcolor":"#0F172A"})
FIG = ROOT / "reports/figures"

def save(fig,name):
    fig.tight_layout()
    fig.savefig(FIG/name, dpi=180,bbox_inches="tight")
    plt.close(fig)

def generate(bundle):
    d,xtr,xte,ytr,yte,cv,features,result,pred,imp,coef,checks,selected = bundle
    t = engineer(xtr).assign(delivery_minutes=ytr,weekday=xtr.order_time.dt.day_name())
    output = ROOT/"reports/results"
    quality = pd.DataFrame({"dtype":d.dtypes.astype(str),"missing":d.isna().sum(),"missing_pct":100*d.isna().mean()})
    quality.to_csv(output/"data_quality.csv")
    t.describe().to_csv(output/"training_statistics.csv")
    fig, axes = plt.subplots(2,3,figsize=(15,9))
    sns.histplot(t[TARGET],ax=axes[0,0],bins=24)
    axes[0,0].set_title("Training delivery duration (min)")
    quality.missing.plot.bar(ax=axes[0,1],color=COLORS[1]); axes[0,1].set_title("Missing values (all rows)")
    sns.scatterplot(data=t,x="distance_km",y=TARGET,alpha=.35,ax=axes[0,2]); axes[0,2].set_title("Distance vs duration (min)")
    t.groupby("hour")[TARGET].mean().plot(ax=axes[1,0],marker="o"); axes[1,0].set_title("Hourly average (min)")
    sns.boxplot(data=t.assign(weather=t.weather.fillna("unknown")),x="weather",y=TARGET,ax=axes[1,1]); axes[1,1].tick_params(axis="x",rotation=35); axes[1,1].set_title("Weather vs duration")
    sns.boxplot(data=t,x="traffic_level",y=TARGET,ax=axes[1,2]); axes[1,2].set_title("Traffic vs duration")
    save(fig,"eda_overview.png")
    fig,axes=plt.subplots(2,3,figsize=(15,9))
    for col,ax in zip(["vehicle","zone","weekday","rush_hour","weekend"],axes.flat):
        t.groupby(col)[TARGET].mean().sort_values().plot.barh(ax=ax,color=COLORS[0]); ax.set_xlabel("Mean duration (min)"); ax.set_title(col.replace("_"," ").title())
    sns.heatmap(t.select_dtypes("number").corr(),cmap="vlag",center=0,ax=axes[1,2],annot=True,fmt=".1f",annot_kws={"size":7})
    save(fig,"eda_segments.png")
    fig,axes=plt.subplots(1,3,figsize=(15,5))
    features.set_index("family")[["original_mae","engineered_mae"]].plot.bar(ax=axes[0]); axes[0].set_title("Feature sets: CV MAE")
    cv.cv_mae.plot.barh(xerr=cv.cv_std,ax=axes[1],color=COLORS[1]); axes[1].set_title("CV MAE +/- SD (min)")
    result.set_index("model").test_mae.plot.barh(ax=axes[2],color=COLORS); axes[2].set_title("Final test MAE (min)")
    save(fig,"model_comparison.png")
    p=pred[pred.model==selected].copy()
    fig,axes=plt.subplots(1,3,figsize=(15,5))
    sns.scatterplot(data=p,x="actual",y="predicted",ax=axes[0]); lo=min(p.actual.min(),p.predicted.min()); hi=max(p.actual.max(),p.predicted.max()); axes[0].plot([lo,hi],[lo,hi],"--",color="#0F172A"); axes[0].set_title("Actual vs predicted (min)")
    sns.histplot(p.residual,ax=axes[1]); axes[1].set_title("Residual distribution (min)")
    sns.scatterplot(data=p,x="predicted",y="residual",ax=axes[2]); axes[2].axhline(0,color="#0F172A"); axes[2].set_title("Residual vs prediction")
    save(fig,"diagnostics.png")
    p=p.join(xte)
    p["distance_range"]=pd.cut(p.distance_km,[0,2,4,6,14],include_lowest=True)
    groups=[]
    fig,axes=plt.subplots(2,2,figsize=(12,9))
    for col,ax in zip(["distance_range","traffic_level","weather","vehicle"],axes.flat):
        group=p.groupby(col,observed=True,dropna=False).absolute_error.agg(["mean","size"])
        group.index=group.index.map(str)
        group["mean"].plot.barh(ax=ax,color=COLORS[0]); ax.set_title(f"MAE by {col} (min)"); ax.set_xlabel("MAE (min)")
        for i,(v,n) in enumerate(zip(group["mean"],group["size"])): ax.text(v,i,f" n={n}",va="center",fontsize=8)
        ax.set_xlim(0,group["mean"].max()*1.35)
        groups.append(group.reset_index().rename(columns={col:"group"}).assign(feature=col))
    pd.concat(groups).to_csv(output/"subgroup_errors.csv",index=False)
    save(fig,"subgroup_errors.png")
    fig,axes=plt.subplots(1,2,figsize=(14,7))
    imp.set_index("feature").importance.sort_values().plot.barh(ax=axes[0],color=COLORS[1]); axes[0].set_title("Forest permutation importance (training validation)")
    coef.set_index("feature").coefficient.sort_values().plot.barh(ax=axes[1],color=COLORS[0]); axes[1].set_title("Linear coefficients (minutes per unit)")
    save(fig,"explainability.png")
    for name,subtitle in [("banner.png","Food delivery duration | regression and feature engineering"),("pipeline_architecture.png","Raw order  >  Deterministic features  >  Fold-fitted imputation and encoding  >  Regressor")]:
        fig,ax=plt.subplots(figsize=(12,2.2)); fig.patch.set_facecolor("#0F172A"); ax.axis("off")
        ax.text(.03,.65,"SwiftETA",fontsize=40,color="#F8FAFC",weight="bold",transform=ax.transAxes)
        ax.text(.03,.25,subtitle,fontsize=13,color="#06B6D4",transform=ax.transAxes)
        fig.savefig(ROOT/"assets"/name,dpi=180,bbox_inches="tight",facecolor=fig.get_facecolor()); plt.close(fig)
    p.nlargest(10,"absolute_error")[["delivery_id","actual","predicted","absolute_error"]].to_csv(output/"largest_errors.csv",index=False)
    sample={"order_time":"2026-07-06 10:00","distance_km":3.5,"traffic_level":2,"items":2,"zone":"Riverside","weather":"Clear","vehicle":"Motorbike"}
    examples=[predict(sample),predict(dict(sample,order_time="2026-07-06 19:00")),predict(dict(sample,weather=None,traffic_level=None))]
    pd.DataFrame({"scenario":["normal","rush hour","missing weather and traffic"],"estimate_minutes":examples}).to_csv(output/"sample_predictions.csv",index=False)
    hourly=t.groupby("hour")[TARGET].mean()
    weather=t.groupby("weather")[TARGET].mean()
    text=f"""# Business insights

The fictional dataset contains {len(d):,} deliveries, with {len(xtr):,} training and {len(xte):,} held-out rows. Weather is missing in {d.weather.isna().sum()} records and traffic in {d.traffic_level.isna().sum()}. There are {d.duplicated().sum()} duplicate records and {d.delivery_id.nunique()} unique IDs.

Training distance and duration correlation is {t.distance_km.corr(t[TARGET]):.2f}. The highest average hourly duration is {hourly.max():.2f} minutes at hour {hourly.idxmax()}; the lowest is {hourly.min():.2f} at hour {hourly.idxmin()}. Weather averages range from {weather.min():.2f} ({weather.idxmin()}) to {weather.max():.2f} minutes ({weather.idxmax()}).

The selected model is **{selected}**, chosen by training CV. Its test MAE is {result.set_index("model").loc[selected,"test_mae"]:.2f} minutes, which describes mean absolute prediction error. The baseline improvement is {result.set_index("model").loc[selected,"baseline_improvement_pct"]:.2f}%.

Use the estimates to communicate approximate arrival times. Investigate larger subgroup errors with adequate sample sizes before operational changes. The results show associations in fictional data. Traffic and weather are assumed available at order time. Random splitting evaluates held-out records from this dataset; future chronological performance is unknown. Full one-hot encoding and correlated distance/traffic terms limit isolated coefficient interpretation. Permutation scores can be influenced by correlated inputs.
"""
    (ROOT/"reports/business_insights.md").write_text(text,encoding="utf-8")
    (ROOT/"reports/validation.md").write_text("# Validation\n\n"+"\n".join(f"- {k}: {'PASS' if v else 'FAIL'}" for k,v in checks.items())+"\n\nTraining-only CV, disjoint random split, fold-fitted preprocessing, excluded target and identifier, and model reload equivalence verified. PDF guide extraction unavailable; starter notebook and START-HERE were inspected.\n",encoding="utf-8")
    print(result.to_string(index=False)); print(cv.to_string()); print(features.to_string(index=False)); print(checks); print("Example estimates",examples)
