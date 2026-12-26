import sys, json, warnings, joblib, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
warnings.filterwarnings("ignore")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold, RepeatedStratifiedKFold, GridSearchCV, cross_validate, cross_val_predict, learning_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import (f1_score, recall_score, precision_score, roc_auc_score, confusion_matrix,
    roc_curve, precision_recall_curve, average_precision_score, brier_score_loss)
from sklearn.inspection import permutation_importance
from sklearn.calibration import calibration_curve
sys.path.insert(0, "."); from common import *
style()
df = pd.read_csv(ROOT/"data/processed/clean.csv"); feats = json.load(open(ROOT/"data/processed/features.json"))
X, y = df[feats], df.target
Xtr, Xte, ytr, yte, idtr, idte = train_test_split(X, y, df.id, test_size=.2, stratify=y, random_state=SEED)
res = {"n_train": len(Xtr), "n_test": len(Xte), "test_malignant": int(yte.sum()), "train_malignant": int(ytr.sum())}

def pipe(model, corr=False):
    steps = [("scale", StandardScaler())]
    if corr: steps.insert(0, ("corr", CorrFilter(.90)))
    if corr: steps = [("corr", CorrFilter(.90)), ("scale", StandardScaler())]
    return Pipeline(steps+[("clf", model)])
cands = {
 "LR-L2 (all 30)":      (pipe(LogisticRegression(max_iter=5000, random_state=SEED)), {"clf__C":[.01,.03,.1,.3,1,3,10]}),
 "LR-L1 (sparse)":      (pipe(LogisticRegression(penalty="l1", solver="liblinear", max_iter=5000, random_state=SEED)), {"clf__C":[.03,.05,.1,.2,.3,.5,1,3]}),
 "LR-L2 (corr-filtered)": (pipe(LogisticRegression(max_iter=5000, random_state=SEED), corr=True), {"clf__C":[.01,.03,.1,.3,1,3,10]}),
 "Decision tree":       (pipe(DecisionTreeClassifier(random_state=SEED)), {"clf__max_depth":[2,3,4,5],"clf__min_samples_leaf":[5,10,20]}),
 "Random forest":       (pipe(RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1)), {"clf__max_depth":[4,8,None],"clf__min_samples_leaf":[1,3]}),
 "Gradient boosting":   (pipe(GradientBoostingClassifier(random_state=SEED)), {"clf__n_estimators":[100,200],"clf__max_depth":[2,3],"clf__learning_rate":[.05,.1]}),
 "SVM (RBF)":           (pipe(SVC(probability=True, random_state=SEED)), {"clf__C":[1,3,10],"clf__gamma":["scale",.01]}),
}
inner = StratifiedKFold(5, shuffle=True, random_state=SEED)
outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
sc = {"f1":"f1","recall":"recall","precision":"precision","auc":"roc_auc"}
rows=[]; fitted={}
for name,(p,g) in cands.items():
    gs = GridSearchCV(p, g, cv=inner, scoring="f1", n_jobs=-1)
    nested = cross_validate(gs, Xtr, ytr, cv=outer, scoring=sc, n_jobs=1)
    gs.fit(Xtr, ytr); fitted[name]=gs
    pr = gs.predict(Xte); pp = gs.predict_proba(Xte)[:,1]
    rows.append({"model":name,"cv_f1":nested["test_f1"].mean(),"cv_f1_sd":nested["test_f1"].std(),"cv_recall":nested["test_recall"].mean(),
      "cv_precision":nested["test_precision"].mean(),"cv_auc":nested["test_auc"].mean(),"best_params":str(gs.best_params_),
      "test_f1":f1_score(yte,pr),"test_recall":recall_score(yte,pr),"test_precision":precision_score(yte,pr),"test_auc":roc_auc_score(yte,pp)})
    print(name, round(rows[-1]["cv_f1"],4), round(rows[-1]["test_f1"],4), gs.best_params_, flush=True)
comp = pd.DataFrame(rows); comp.to_csv(TAB/"model_comparison.csv", index=False)
# n features used by the sparse models
l1 = fitted["LR-L1 (sparse)"].best_estimator_; res["l1_nonzero"] = int((l1.named_steps["clf"].coef_!=0).sum())
cf = fitted["LR-L2 (corr-filtered)"].best_estimator_; res["corr_filtered_n"] = len(cf.named_steps["corr"].keep_)
res["corr_filtered_features"] = [feats[i] for i in cf.named_steps["corr"].keep_]
joblib.dump(fitted, ROOT/"models/all_candidates.joblib")
print(comp[["model","cv_f1","cv_f1_sd","cv_auc","test_f1","test_recall","test_precision"]].round(4).to_string())
json.dump(res, open(ROOT/"reports/tables/train_log.json","w"), indent=1)
Xtr.assign(id=idtr,target=ytr).to_csv(ROOT/"data/processed/train.csv",index=False); Xte.assign(id=idte,target=yte).to_csv(ROOT/"data/processed/test.csv",index=False)
