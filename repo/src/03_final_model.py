import sys, json, warnings, joblib, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
warnings.filterwarnings("ignore")
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold, cross_val_predict, learning_curve
from sklearn.metrics import *
from sklearn.inspection import permutation_importance
from sklearn.calibration import calibration_curve
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.utils import resample
from scipy.stats import spearmanr
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
sys.path.insert(0,"."); from common import *
style()
fitted = joblib.load(ROOT/"models/all_candidates.joblib")
tr = pd.read_csv(ROOT/"data/processed/train.csv"); te = pd.read_csv(ROOT/"data/processed/test.csv")
feats = json.load(open(ROOT/"data/processed/features.json"))
Xtr,ytr,Xte,yte = tr[feats],tr.target,te[feats],te.target
FINAL = "LR-L2 (corr-filtered)"
model = fitted[FINAL].best_estimator_; joblib.dump(model, ROOT/"models/final_model.joblib")
keep = [feats[i] for i in model.named_steps["corr"].keep_]
clf = model.named_steps["clf"]; sc = model.named_steps["scale"]
out = {"final":FINAL,"C":float(clf.C),"n_features":len(keep),"features":keep}
nice = lambda s: s.replace("_"," ")
# ---------- test performance ----------
p = model.predict_proba(Xte)[:,1]; pred=(p>=.5).astype(int)
tn,fp,fn,tp = confusion_matrix(yte,pred).ravel()
out["test"] = dict(tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp),acc=accuracy_score(yte,pred),f1=f1_score(yte,pred),recall=recall_score(yte,pred),
    precision=precision_score(yte,pred),auc=roc_auc_score(yte,p),ap=average_precision_score(yte,p),brier=brier_score_loss(yte,p),mcc=matthews_corrcoef(yte,pred),
    specificity=tn/(tn+fp))
ptr = model.predict(Xtr); out["train_f1"]=f1_score(ytr,ptr)
# bootstrap CI on test
rng=np.random.RandomState(SEED); bs=[]
for _ in range(2000):
    i = rng.randint(0,len(yte),len(yte))
    if yte.iloc[i].nunique()<2: continue
    bs.append([f1_score(yte.iloc[i],pred[i]), recall_score(yte.iloc[i],pred[i]), precision_score(yte.iloc[i],pred[i])])
bs=np.array(bs); out["test_ci"]={k:[float(np.percentile(bs[:,j],2.5)),float(np.percentile(bs[:,j],97.5))] for j,k in enumerate(["f1","recall","precision"])}
# ---------- OOF predictions on ALL data (error analysis, 569 cases) ----------
full = pd.concat([tr,te]).reset_index(drop=True); Xa,ya = full[feats],full.target
oof = np.zeros(len(full)); 
for seed in range(5):
    oof += cross_val_predict(model, Xa, ya, cv=StratifiedKFold(10,shuffle=True,random_state=seed), method="predict_proba")[:,1]/5
full["diagnosis"]=np.where(full.target==1,"M","B"); full["oof_p"]=oof; fp_=(oof>=.5).astype(int)
out["oof"]=dict(f1=f1_score(ya,fp_),recall=recall_score(ya,fp_),precision=precision_score(ya,fp_),auc=roc_auc_score(ya,oof),
   fn=int(((fp_==0)&(ya==1)).sum()),fp=int(((fp_==1)&(ya==0)).sum()),acc=accuracy_score(ya,fp_))
# threshold table (OOF)
th=[]
for t in [.05,.1,.2,.3,.4,.5,.6,.7,.8]:
    pr=(oof>=t).astype(int); tn_,fp2,fn2,tp2=confusion_matrix(ya,pr).ravel()
    th.append(dict(threshold=t,recall=tp2/(tp2+fn2),precision=tp2/(tp2+fp2),specificity=tn_/(tn_+fp2),fn=int(fn2),fp=int(fp2),f1=f1_score(ya,pr)))
th=pd.DataFrame(th); th.to_csv(TAB/"threshold_table.csv",index=False); print(th.round(3))
# errors: profile
Z = (full[keep]-full[keep].mean())/full[keep].std()
full["err"]=np.where((fp_==1)&(ya==0),"FP",np.where((fp_==0)&(ya==1),"FN",np.where(ya==1,"TP","TN")))
err = full[full.err.isin(["FP","FN"])][["id","diagnosis","oof_p","err"]+keep].sort_values("err"); err.to_csv(TAB/"misclassified_cases.csv",index=False)
prof = Z.groupby(full.err).mean().T; prof.to_csv(TAB/"error_profile_z.csv"); print(err[["id","err","oof_p","radius_mean","concave_points_worst","texture_mean","concavity_worst"]].round(3)); print(prof.round(2))
out["n_err"]=int(len(err)); out["err_prob_summary"]=err.groupby("err").oof_p.describe().round(3).to_dict()
# uncertain band
band = ((oof>.2)&(oof<.8)); out["uncertain_band"]=dict(n=int(band.sum()),errors=int((band&(full.err.isin(["FP","FN"]))).sum()),all_errors=int(len(err)))
# ---------- coefficients + bootstrap CI ----------
Xk = model.named_steps["corr"].transform(Xtr); Zs = sc.transform(Xk)  # not used further
coef = pd.Series(clf.coef_[0], index=keep)
B=[]; rng=np.random.RandomState(SEED)
from sklearn.base import clone
for b in range(300):
    i = rng.randint(0,len(Xtr),len(Xtr)); mb = Pipeline([("s",StandardScaler()),("c",LogisticRegression(C=clf.C,max_iter=5000))]).fit(Xtr[keep].iloc[i], ytr.iloc[i]); B.append(mb.named_steps["c"].coef_[0])
B=np.array(B); ci=pd.DataFrame({"coef":coef,"lo":np.percentile(B,2.5,0),"hi":np.percentile(B,97.5,0),"odds":np.exp(coef),"sign_stable":(np.sign(B)==np.sign(coef.values)).mean(0)})
ci=ci.reindex(coef.abs().sort_values(ascending=False).index); ci.to_csv(TAB/"final_coefficients.csv"); print(ci.round(3))
out["intercept"]=float(clf.intercept_[0])
# ---------- permutation importance in 3 models ----------
pi={}
for nm,col in [(FINAL,"Logistic regression"),("Random forest","Random forest"),("Gradient boosting","Gradient boosting")]:
    m=fitted[nm].best_estimator_
    r=permutation_importance(m,Xte,yte,scoring="roc_auc",n_repeats=100,random_state=SEED,n_jobs=-1)
    pi[col]=pd.Series(r.importances_mean,index=feats)
    pi[col+"_sd"]=pd.Series(r.importances_std,index=feats)
pi=pd.DataFrame(pi); pi.to_csv(TAB/"permutation_importance.csv")
# impurity importance RF for rank correlation
rf=fitted["Random forest"].best_estimator_.named_steps["clf"].feature_importances_
lrfull=fitted["LR-L2 (all 30)"].best_estimator_.named_steps["clf"].coef_[0]
out["rank_corr_LR_RF"]=float(spearmanr(np.abs(lrfull),rf)[0])
# top-5 overlap in perm importance
top=lambda c:set(pi[c].sort_values(ascending=False).head(5).index)
out["top5_overlap_LR_RF"]=len(top("Logistic regression")&top("Random forest"))
out["top5_perm"]={c:list(pi[c].sort_values(ascending=False).head(5).index) for c in ["Logistic regression","Random forest","Gradient boosting"]}
# single decision tree rules
dt=fitted["Decision tree"].best_estimator_; out["tree_rules"]=export_text(dt.named_steps["clf"],feature_names=feats)
# ---------- learning curve ----------
ts,trs,cvs=learning_curve(model,Xtr,ytr,cv=StratifiedKFold(5,shuffle=True,random_state=SEED),train_sizes=np.linspace(.15,1,8),scoring="f1",random_state=SEED)
lc=dict(n=ts.tolist(),train=trs.mean(1).tolist(),cv=cvs.mean(1).tolist(),cv_sd=cvs.std(1).tolist()); out["learning_curve"]=lc
# calibration
fr,mp=calibration_curve(ya,oof,n_bins=8,strategy="quantile")
# ---------- figures ----------
comp=pd.read_csv(TAB/"model_comparison.csv")
fig,ax=plt.subplots(figsize=(7.2,3.6)); c2=comp.iloc[::-1].reset_index(drop=True)
ax.errorbar(c2.cv_f1,range(len(c2)),xerr=c2.cv_f1_sd,fmt="o",color=BENIGN,ms=7,capsize=3,lw=1.4,label="Nested CV F1 (mean ± SD)",mec="white")
ax.scatter(c2.test_f1,range(len(c2)),marker="D",color=MALIGN,s=40,zorder=3,label="Hold-out test F1",edgecolor="white")
ax.axvline(.95,color="#888",ls="--",lw=1); ax.text(.9505,len(c2)-.45,"target 0.95",fontsize=8,color=MUTED)
ax.set_yticks(range(len(c2))); ax.set_yticklabels(c2.model); ax.set_xlim(.85,1.0); ax.set_xlabel("F1 score"); ax.grid(axis="y",visible=False)
ax.legend(frameon=False,loc="lower left",fontsize=8); ax.set_title("Candidate models: accuracy vs. the F1 > 0.95 target")
fig.tight_layout(); fig.savefig(FIG/"fig06_model_comparison.png"); plt.close()
# coefficients
c3=ci.iloc[::-1]; fig,ax=plt.subplots(figsize=(7,5.2))
cols=[MALIGN if v>0 else BENIGN for v in c3.coef]
ax.hlines(range(len(c3)),c3.lo,c3.hi,color="#aaa",lw=2); ax.scatter(c3.coef,range(len(c3)),c=cols,s=45,zorder=3,edgecolor="white")
ax.axvline(0,color="#555",lw=1); ax.set_yticks(range(len(c3))); ax.set_yticklabels([nice(i) for i in c3.index],fontsize=8.5)
ax.set_xlabel("Standardised coefficient (log-odds per +1 SD), 95% bootstrap interval"); ax.grid(axis="y",visible=False)
ax.set_title("What pushes the prediction towards malignant (orange) or benign (blue)")
fig.tight_layout(); fig.savefig(FIG/"fig07_coefficients.png"); plt.close()
# permutation importance 3 models
fig,axs=plt.subplots(1,3,figsize=(10,3.8),sharex=False)
for a,c in zip(axs,["Logistic regression","Random forest","Gradient boosting"]):
    s=pi[c].sort_values(ascending=False).head(8).iloc[::-1]; a.barh([nice(i) for i in s.index],s.values,color=BENIGN,height=.6,xerr=pi[c+"_sd"][s.index].values,error_kw=dict(lw=.8,ecolor="#888"))
    a.set_title(c,fontsize=10); a.set_xlabel("Drop in AUC when shuffled"); a.grid(axis="y",visible=False); a.tick_params(axis="y",labelsize=7.5)
fig.tight_layout(); fig.savefig(FIG/"fig08_perm_importance.png"); plt.close()
# confusion + ROC
fig,ax=plt.subplots(1,2,figsize=(8,3.4),gridspec_kw={"width_ratios":[1,1.1]})
cm=np.array([[tn,fp],[fn,tp]]); ax[0].imshow(cm,cmap="Blues",vmin=0,vmax=80); ax[0].grid(False)
for i in range(2):
    for j in range(2): ax[0].text(j,i,cm[i,j],ha="center",va="center",fontsize=18,color="white" if cm[i,j]>40 else INK)
ax[0].set_xticks([0,1]); ax[0].set_xticklabels(["Pred. benign","Pred. malignant"]); ax[0].set_yticks([0,1]); ax[0].set_yticklabels(["True benign","True malignant"]); ax[0].set_title("Hold-out test set (n = %d)"%len(yte))
f_,t_,_=roc_curve(yte,p); fo,to,_=roc_curve(ya,oof)
ax[1].plot(f_,t_,color=MALIGN,lw=2,label=f"Hold-out test (AUC {out['test']['auc']:.3f})"); ax[1].plot(fo,to,color=BENIGN,lw=2,label=f"Cross-validated, all 569 (AUC {out['oof']['auc']:.3f})")
ax[1].plot([0,1],[0,1],color="#aaa",ls="--",lw=1); ax[1].set_xlabel("False positive rate"); ax[1].set_ylabel("True positive rate"); ax[1].legend(frameon=False,fontsize=8,loc="lower right"); ax[1].set_title("ROC curve")
fig.tight_layout(); fig.savefig(FIG/"fig09_confusion_roc.png"); plt.close()
# error analysis: probability strip + threshold tradeoff
fig,ax=plt.subplots(1,2,figsize=(9.4,3.6))
rng=np.random.RandomState(1); jit=rng.uniform(-.28,.28,len(full))
for t,c,l in [(0,BENIGN,"Benign"),(1,MALIGN,"Malignant")]:
    m=ya==t; ax[0].scatter(oof[m],t+jit[m],s=10,color=c,alpha=.45,label=l,edgecolor="none")
e=full.err.isin(["FP","FN"]); ax[0].scatter(oof[e],ya[e]+jit[e],s=42,facecolor="none",edgecolor=INK,lw=1.2,label="Misclassified")
ax[0].axvline(.5,color="#555",ls="--",lw=1); ax[0].set_yticks([0,1]); ax[0].set_yticklabels(["Benign","Malignant"]); ax[0].set_xlabel("Predicted probability of malignancy (cross-validated)"); ax[0].legend(frameon=False,fontsize=8,loc="center left",bbox_to_anchor=(0.02,.5)); ax[0].set_title("Where the errors sit"); ax[0].grid(axis="y",visible=False)
ax[1].plot(th.threshold,th.recall,color=MALIGN,lw=2,marker="o",ms=4,label="Recall (malignant found)"); ax[1].plot(th.threshold,th.specificity,color=BENIGN,lw=2,marker="o",ms=4,label="Specificity (benign cleared)")
ax[1].set_xlabel("Decision threshold"); ax[1].set_ylim(.72,1.005); ax[1].legend(frameon=False,fontsize=8,loc="lower center"); ax[1].set_title("Threshold trade-off")
fig.tight_layout(); fig.savefig(FIG/"fig10_errors_threshold.png"); plt.close()
# learning curve + calibration
fig,ax=plt.subplots(1,2,figsize=(9,3.4))
ax[0].plot(lc["n"],lc["train"],color=MALIGN,lw=2,marker="o",ms=4,label="Training F1"); ax[0].plot(lc["n"],lc["cv"],color=BENIGN,lw=2,marker="o",ms=4,label="Validation F1")
ax[0].fill_between(lc["n"],np.array(lc["cv"])-np.array(lc["cv_sd"]),np.array(lc["cv"])+np.array(lc["cv_sd"]),color=BENIGN,alpha=.15)
ax[0].set_xlabel("Training patients"); ax[0].set_ylabel("F1"); ax[0].legend(frameon=False,fontsize=8); ax[0].set_title("Learning curve (overfitting check)")
ax[1].plot([0,1],[0,1],color="#aaa",ls="--",lw=1); ax[1].plot(mp,fr,color=BENIGN,lw=2,marker="o",ms=5); ax[1].set_xlabel("Predicted probability"); ax[1].set_ylabel("Observed share malignant"); ax[1].set_title("Calibration (cross-validated)")
fig.tight_layout(); fig.savefig(FIG/"fig11_learning_calibration.png"); plt.close()
# ---------- dashboard export ----------
mean=sc.mean_; scale=sc.scale_
stats_={k:{"mean":float(mean[i]),"sd":float(scale[i]),"coef":float(coef[k]),"min":float(full[k].min()),"max":float(full[k].max()),
  "med_b":float(full.loc[full.target==0,k].median()),"med_m":float(full.loc[full.target==1,k].median()),
  "p5":float(full[k].quantile(.05)),"p95":float(full[k].quantile(.95))} for i,k in enumerate(keep)}
cases=[]
for r in te.assign(p=p).itertuples():
    pass
tec=te.copy(); tec["p"]=p
for _,r in tec.iterrows():
    z={k:(r[k]-stats_[k]["mean"])/stats_[k]["sd"] for k in keep}
    cases.append({"id":int(r["id"]),"y":int(r["target"]),"p":round(float(r["p"]),4),"x":{k:float(r[k]) for k in keep}})
imp=pi["Logistic regression"].sort_values(ascending=False)
dash={"model":"Logistic regression (L2, correlation-filtered)","intercept":out["intercept"],"features":keep,"stats":stats_,"cases":cases,
 "metrics":{"test":out["test"],"oof":out["oof"],"ci":out["test_ci"]},"threshold_table":th.round(4).to_dict("records"),
 "model_comparison":comp[["model","cv_f1","cv_f1_sd","cv_auc","test_f1","test_recall","test_precision"]].round(4).to_dict("records"),
 "coef":ci[["coef","lo","hi"]].round(4).reset_index().rename(columns={"index":"feature"}).to_dict("records"),
 "oof_errors":err[["id","diagnosis","oof_p","err"]].round(3).to_dict("records")}
json.dump(dash,open(ROOT/"dashboard/dashboard_data.json","w"))
json.dump(out,open(ROOT/"reports/tables/final_results.json","w"),indent=1,default=float)
print(json.dumps({k:v for k,v in out.items() if k not in("tree_rules","learning_curve")},indent=1,default=float)); print(out["tree_rules"])
