import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns, json
from scipy import stats
from common import *
style()
raw = pd.read_csv(ROOT/"data/raw/data.csv")
log = {"raw_shape": list(raw.shape)}
# ---- cleaning ----
empty = [c for c in raw.columns if raw[c].isna().all()]
log["empty_columns"] = empty
df = raw.drop(columns=empty)
log["missing_values"] = int(df.isna().sum().sum()); log["duplicate_rows"] = int(df.duplicated().sum())
log["duplicate_ids"] = int(df.id.duplicated().sum())
log["dtypes_numeric"] = bool(all(pd.api.types.is_numeric_dtype(df[c]) for c in df.columns if c!="diagnosis"))
df["target"] = (df.diagnosis=="M").astype(int)
feats = [c for c in df.columns if c not in ("id","diagnosis","target")]
df = df.rename(columns=lambda c: c.replace(" ","_"))
feats = [c.replace(" ","_") for c in feats]
# physical plausibility
log["nonpositive_values"] = int((df[feats]<=0).sum().sum())
log["zero_concavity"] = int((df[["concavity_mean","concave_points_mean"]]==0).any(axis=1).sum())
log["class_counts"] = df.diagnosis.value_counts().to_dict()
# outliers (IQR 1.5) per feature
q1,q3 = df[feats].quantile(.25), df[feats].quantile(.75); iqr=q3-q1
out = ((df[feats]<q1-1.5*iqr)|(df[feats]>q3+1.5*iqr))
log["rows_with_any_outlier"] = int(out.any(axis=1).sum())
log["outlier_cells"] = int(out.values.sum()); log["outlier_cells_pct"] = round(100*out.values.mean(),2)
o = out.sum().sort_values(ascending=False); o.to_csv(TAB/"outliers_per_feature.csv")
# outliers by class: are they malignant?
log["outlier_rows_malignant_share"] = round(float(df.loc[out.any(axis=1),"target"].mean()),3)
# skewness
sk = df[feats].skew().sort_values(ascending=False); sk.to_csv(TAB/"skewness.csv")
log["n_skew_gt1"] = int((sk.abs()>1).sum())
# consistency checks: radius/perimeter/area geometry
log["corr_radius_area_mean"] = round(df.radius_mean.corr(df.area_mean),3)
# duplicate-rounding / 4 significant digits ignored
# ---- correlation with target ----
cor = df[feats+["target"]].corr()["target"].drop("target").sort_values(key=abs, ascending=False)
cor.to_csv(TAB/"corr_with_target.csv")
log["top_corr_target"] = cor.head(8).round(3).to_dict()
# effect sizes + Mann-Whitney

rows=[]
for f in feats:
    a,b = df.loc[df.target==0,f], df.loc[df.target==1,f]
    u,p = stats.mannwhitneyu(a,b)
    sd = np.sqrt((a.var()+b.var())/2)
    rows.append((f, a.median(), b.median(), (b.mean()-a.mean())/sd, p))
eff = pd.DataFrame(rows, columns=["feature","median_benign","median_malignant","cohens_d","p_value"]).sort_values("cohens_d",key=abs,ascending=False)
eff.to_csv(TAB/"effect_sizes.csv", index=False)
log["n_sig_features_p001"] = int((eff.p_value<0.001).sum())

# multicollinearity
C = df[feats].corr().abs(); iu = np.triu_indices_from(C,1)
pairs = pd.DataFrame({"a":C.index[iu[0]],"b":C.columns[iu[1]],"r":C.values[iu]}).sort_values("r",ascending=False)
pairs.to_csv(TAB/"corr_pairs.csv", index=False)
log["pairs_r_gt_0.9"] = int((pairs.r>0.9).sum()); log["pairs_r_gt_0.95"]=int((pairs.r>0.95).sum())
log["top_pairs"] = pairs.head(6).round(3).values.tolist()
df.to_csv(ROOT/"data/processed/clean.csv", index=False)
json.dump(feats, open(ROOT/"data/processed/features.json","w"))

# ---- figures ----
# Fig 1 class balance + missingness overview
fig,ax = plt.subplots(1,2,figsize=(8,3),gridspec_kw={"width_ratios":[1,1.3]})
cnt = df.diagnosis.value_counts().reindex(["B","M"])
bars = ax[0].bar(["Benign","Malignant"], cnt.values, color=[BENIGN,MALIGN], width=.55)
for b,v in zip(bars,cnt.values): ax[0].text(b.get_x()+b.get_width()/2, v+6, f"{v}  ({v/len(df):.0%})", ha="center", fontsize=9)
ax[0].set_ylim(0,420); ax[0].set_title("Class balance (n = 569)"); ax[0].set_ylabel("Patients"); ax[0].grid(axis="x",visible=False)
top = eff.head(10).iloc[::-1]
ax[1].barh(top.feature.str.replace("_"," "), top.cohens_d.abs(), color=MALIGN, height=.6)
ax[1].set_title("Strongest class separation (|Cohen's d|)"); ax[1].set_xlabel("Standardised mean difference"); ax[1].grid(axis="y",visible=False)
fig.tight_layout(); fig.savefig(FIG/"fig01_balance_effect.png"); plt.close()

# Fig 2 distributions of 6 key features
keys = ["concave_points_worst","perimeter_worst","radius_worst","area_worst","concave_points_mean","texture_mean"]
fig,axs = plt.subplots(2,3,figsize=(9,5))
for a,k in zip(axs.ravel(),keys):
    for t,c,l in [(0,BENIGN,"Benign"),(1,MALIGN,"Malignant")]:
        sns.kdeplot(df.loc[df.target==t,k], ax=a, color=c, fill=True, alpha=.35, lw=1.6, label=l, cut=0)
    a.set_title(k.replace("_"," ")); a.set_xlabel(""); a.set_ylabel(""); a.set_yticks([])
axs[0,0].legend(frameon=False)
fig.tight_layout(); fig.savefig(FIG/"fig02_distributions.png"); plt.close()
# Fig 3 correlation heatmap of the 10 "mean" features + target

m = [c for c in feats if c.endswith("_mean")]
cm = df[m+["target"]].corr()
fig,a = plt.subplots(figsize=(6.4,5.4))
sns.heatmap(cm, cmap=sns.diverging_palette(250,30,as_cmap=True,center="light"), vmin=-1,vmax=1, annot=True, fmt=".2f", annot_kws={"size":6.5}, cbar_kws={"shrink":.7}, ax=a, linewidths=.4, linecolor="white")
a.set_xticklabels([t.get_text().replace("_mean","").replace("_"," ") for t in a.get_xticklabels()], rotation=45, ha="right")
a.set_yticklabels([t.get_text().replace("_mean","").replace("_"," ") for t in a.get_yticklabels()], rotation=0)
a.set_title("Correlation of the 10 'mean' features and diagnosis"); a.grid(False)
fig.tight_layout(); fig.savefig(FIG/"fig03_corr_heatmap.png"); plt.close()

# Fig 4 outlier + skew summary
fig,ax = plt.subplots(1,2,figsize=(9,3.6))
o10=o.head(10).iloc[::-1]; ax[0].barh(o10.index.str.replace("_"," "), o10.values, color="#8a8a8a", height=.6)
ax[0].set_title("IQR outliers per feature (top 10)"); ax[0].set_xlabel("Rows flagged"); ax[0].grid(axis="y",visible=False)
s10=sk.head(10).iloc[::-1]; ax[1].barh(s10.index.str.replace("_"," "), s10.values, color="#8a8a8a", height=.6)
ax[1].axvline(1,color=MALIGN,lw=1,ls="--"); ax[1].set_title("Skewness (top 10; dashed = 1)"); ax[1].grid(axis="y",visible=False)
fig.tight_layout(); fig.savefig(FIG/"fig04_outliers_skew.png"); plt.close()

# Fig 5 boxplots of 6 key features by class (outliers shown)
fig,axs = plt.subplots(1,4,figsize=(9,3))
for a,k in zip(axs,["radius_mean","concave_points_mean","texture_mean","smoothness_mean"]):
    sns.boxplot(data=df,x="diagnosis",y=k,order=["B","M"],palette=[BENIGN,MALIGN],ax=a,width=.55,fliersize=2.5,linewidth=1)
    a.set_title(k.replace("_"," "),fontsize=9); a.set_xlabel(""); a.set_ylabel(""); a.set_xticklabels(["Benign","Malignant"])
fig.tight_layout(); fig.savefig(FIG/"fig05_boxplots.png"); plt.close()
json.dump(log, open(ROOT/"reports/tables/data_quality_log.json","w"), indent=1, default=str)
print(json.dumps(log, indent=1, default=str)); print(eff.head(8).round(3)); print(o.head(6))
