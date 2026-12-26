"""Shared helpers: paths, plotting style, custom transformer."""
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT/"reports/figures"; TAB = ROOT/"reports/tables"
SEED = 42
BENIGN, MALIGN = "#257de0", "#f47230"   # validated categorical slots 1 and 2
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"

def style():
    import matplotlib as mpl
    mpl.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.edgecolor":"#999",
        "axes.labelcolor":INK,"text.color":INK,"xtick.color":MUTED,"ytick.color":MUTED,
        "axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,"grid.color":GRID,
        "grid.linewidth":0.6,"axes.axisbelow":True,"figure.dpi":150,"savefig.dpi":200,
        "savefig.bbox":"tight","axes.titlesize":11,"axes.titleweight":"bold","axes.titlelocation":"left"})

class CorrFilter(BaseEstimator, TransformerMixin):
    """Drops one of each pair of features with |Pearson r| > threshold (fit on training data only)."""
    def __init__(self, threshold=0.90): self.threshold = threshold
    def fit(self, X, y=None):
        X = pd.DataFrame(X); c = X.corr().abs().values; n = c.shape[0]; drop=set()
        for i in range(n):
            if i in drop: continue
            for j in range(i+1, n):
                if j not in drop and c[i, j] > self.threshold: drop.add(j)
        self.keep_ = [i for i in range(n) if i not in drop]; return self
    def transform(self, X): return np.asarray(X)[:, self.keep_]
