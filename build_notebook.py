"""Builds rice_classification.ipynb from the cell list below (run once; the .ipynb is the deliverable)."""
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# Mini-Project: Binary Classification of Rice Varieties (Cammeo vs. Osmancik)

**Mihir Rayadurgam · Roll No. X3MIR324**

This notebook trains, tunes and compares four families of binary classifiers on the UCI *Rice (Cammeo and Osmancik)* dataset (id 545):

1. **Logistic regression** (maximum likelihood, no penalty), including a study of how coefficients behave under strong multicollinearity
2. **Gaussian discriminant analysis**: LDA (shared covariance) vs. QDA (per-class covariance), with hand-computed training log-likelihoods
3. **Support vector machines**: linear and RBF kernels tuned by 5-fold grid-search cross-validation
4. **Decision trees**: unpruned vs. depth-pruned, Gini importances, and the effect of standardisation

**Protocol (applies to every experiment).**
* 80/20 **stratified** train/test split with `random_state = 42`.
* **All** model selection, tuning and diagnostics use the training set only, through 5-fold stratified CV (shuffled, seed 42).
  Standardisation sits *inside* each `Pipeline`, so the scaler is re-fitted on each CV training fold and nothing leaks from the validation folds.
* The test set is used **once**, in Section 7, to build the final evaluation table.
""")

md("## 0. Setup")
code(r"""
import io
import json
import urllib.request
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from scipy.io import arff
from scipy.special import expit

import sklearn
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold, cross_validate, learning_curve,
                                     train_test_split)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

%matplotlib inline
pd.set_option("display.precision", 4)
pd.set_option("display.width", 140)
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({"figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight"})

SEED = 42
np.random.seed(SEED)
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)   # the single CV scheme used throughout

FIG_DIR, RES_DIR = Path("figures"), Path("results")
FIG_DIR.mkdir(exist_ok=True); RES_DIR.mkdir(exist_ok=True)
RESULTS = {}                       # scalar results, dumped to results/results.json at the end

def savefig(fig, name):
    fig.savefig(FIG_DIR / f"{name}.png")

def save_table(df, name):
    df.to_csv(RES_DIR / f"{name}.csv")
    return df

CLASS_NAMES = ["Osmancik (0)", "Cammeo (1)"]
PALETTE = {0: "#1f77b4", 1: "#d62728"}
print("scikit-learn", sklearn.__version__, "| numpy", np.__version__, "| pandas", pd.__version__)
""")

md(r"""
## 1. Data

The ARFF file is read from `data/`. If it is missing, it is downloaded from the UCI repository. The label is encoded as **Cammeo = 1, Osmancik = 0**.
""")
code(r"""
DATA_PATH = Path("data/Rice_Cammeo_Osmancik.arff")
URL = "https://archive.ics.uci.edu/static/public/545/rice+cammeo+and+osmancik.zip"
if not DATA_PATH.exists():
    DATA_PATH.parent.mkdir(exist_ok=True)
    with urllib.request.urlopen(URL) as r:
        zipfile.ZipFile(io.BytesIO(r.read())).extractall(DATA_PATH.parent)

raw, _ = arff.loadarff(DATA_PATH)
df = pd.DataFrame(raw)
df["Class"] = df["Class"].str.decode("utf-8")
FEATURES = ["Area", "Perimeter", "Major_Axis_Length", "Minor_Axis_Length",
            "Eccentricity", "Convex_Area", "Extent"]
X = df[FEATURES].to_numpy(dtype=float)
y = (df["Class"] == "Cammeo").astype(int).to_numpy()

assert X.shape == (3810, 7) and y.sum() == 1630 and (y == 0).sum() == 2180
assert not df.isna().any().any()
print(df["Class"].value_counts().to_string())
df.describe().T
""")

md("### 1.1 Train/test split (stratified 80/20, seed 42)")
code(r"""
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=SEED)
n_train = len(y_train)
print(f"train: {X_train.shape}, Cammeo fraction {y_train.mean():.4f}")
print(f"test : {X_test.shape}, Cammeo fraction {y_test.mean():.4f}")
RESULTS.update(n_train=int(n_train), n_test=int(len(y_test)),
               train_pos=int(y_train.sum()), test_pos=int(y_test.sum()))

# A scaler fitted on the full training set, used only for *descriptive* analyses of fitted parameters
# (coefficients, covariances). Every CV estimate below re-fits its scaler per fold inside a Pipeline.
scaler = StandardScaler().fit(X_train)
Xs_train = scaler.transform(X_train)
train_df = pd.DataFrame(X_train, columns=FEATURES).assign(y=y_train)
""")

md(r"""
### 1.2 Exploratory analysis (training set only)

The brief says that correlations between features will matter, so we measure them before fitting anything. The variance inflation factor $\mathrm{VIF}_j = [R^{-1}]_{jj}$ (where $R$ is the correlation matrix) is the factor by which collinearity inflates the variance of a linear-model coefficient.
""")
code(r"""
corr = train_df[FEATURES].corr()
vif = pd.Series(np.diag(np.linalg.inv(corr.to_numpy())), index=FEATURES, name="VIF")
fisher = {}
for f in FEATURES:          # univariate separability: standardised mean difference (Cohen's d)
    a, b = train_df.loc[train_df.y == 1, f], train_df.loc[train_df.y == 0, f]
    sp = np.sqrt(((len(a) - 1) * a.var() + (len(b) - 1) * b.var()) / (len(a) + len(b) - 2))
    fisher[f] = (a.mean() - b.mean()) / sp
eda = pd.DataFrame({"VIF": vif, "Cohen_d (Cammeo-Osmancik)": pd.Series(fisher)})
save_table(eda, "eda_vif_effectsize")
display(eda)

fig, ax = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={"width_ratios": [1.15, 1]})
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, ax=ax[0],
            xticklabels=[f.replace("_", " ") for f in FEATURES], yticklabels=[f.replace("_", " ") for f in FEATURES],
            cbar_kws={"shrink": .8})
ax[0].set_title("Pearson correlation (training set)")
sub = train_df.sample(1200, random_state=SEED)
for k in (0, 1):
    s = sub[sub.y == k]
    ax[1].scatter(s.Major_Axis_Length, s.Minor_Axis_Length, s=7, alpha=.5, c=PALETTE[k], label=CLASS_NAMES[k])
ax[1].set_xlabel("Major axis length (px)"); ax[1].set_ylabel("Minor axis length (px)")
ax[1].set_title("Two most informative axes: partial class overlap"); ax[1].legend()
plt.tight_layout(); savefig(fig, "fig01_eda"); plt.show()
RESULTS["corr_area_convex"] = float(corr.loc["Area", "Convex_Area"])
RESULTS["max_vif"] = float(vif.max())
""")

md(r"""
**Observations.** `Area` and `Convex_Area` are almost the same variable ($r \approx 0.999$). `Perimeter` and `Major_Axis_Length` are also very strongly correlated with both of them ($r \geq 0.90$). Their VIFs range from the hundreds to over a thousand, far above the usual warning level of 10. `Extent` is almost uncorrelated with everything else, and it has only a small class-mean difference. In the scatter plot, a mostly linear boundary in (major axis, minor axis) space separates the classes well, but there is a clear overlap region. We therefore expect a Bayes error of a few percent, so no model should get close to 100% on held-out data.
""")

# ---------------------------------------------------------------- Logistic regression
md(r"""
## 2. Logistic regression

The model is $p(y=1\mid x) = \sigma(w_0 + w^\top x)$, fitted by **unpenalised maximum likelihood**. In scikit-learn 1.10, `alpha=0` switches off the penalty. Features are standardised, so each coefficient is the change in log-odds for a one-standard-deviation change in that feature *with all other features held fixed*.

Standard errors come from the observed Fisher information, $\widehat{\mathrm{Cov}}(\hat w) = (\tilde X^\top W \tilde X)^{-1}$, with $W = \mathrm{diag}(\hat p_i(1-\hat p_i))$ and $\tilde X$ the design matrix including the intercept column.
""")
code(r"""
def make_lr():
    return make_pipeline(StandardScaler(), LogisticRegression(alpha=0.0, max_iter=20000, tol=1e-10))

def lr_inference(Xs, y, model):
    # Wald standard errors / z / p from the observed Fisher information of a fitted unpenalised LR.
    Xd = np.column_stack([np.ones(len(Xs)), Xs])
    beta = np.r_[model.intercept_, model.coef_.ravel()]
    p = expit(Xd @ beta)
    cov = np.linalg.inv(Xd.T @ (Xd * (p * (1 - p))[:, None]))
    se = np.sqrt(np.diag(cov))
    return beta, se, cov

lr = make_lr().fit(X_train, y_train)
beta, se, cov_beta = lr_inference(Xs_train, y_train, lr[-1])
z = beta / se
coef_tab = pd.DataFrame({"coef": beta[1:], "std_err": se[1:], "z": z[1:],
                         "p_value": 2 * stats.norm.sf(np.abs(z[1:])),
                         "odds_ratio_per_SD": np.exp(beta[1:]), "VIF": vif.values},
                        index=FEATURES)
coef_tab["|coef| rank"] = coef_tab["coef"].abs().rank(ascending=False).astype(int)
coef_tab = coef_tab.sort_values("|coef| rank")
save_table(coef_tab, "lr_coefficients")
print(f"intercept = {beta[0]:.4f} (SE {se[0]:.4f})")
display(coef_tab)

lr_cv = cross_validate(make_lr(), X_train, y_train, cv=CV, scoring=["accuracy", "neg_log_loss"])
print(f"5-fold CV accuracy = {lr_cv['test_accuracy'].mean():.4f} +/- {lr_cv['test_accuracy'].std():.4f}, "
      f"CV log-loss = {-lr_cv['test_neg_log_loss'].mean():.4f}")
RESULTS["lr_intercept"] = float(beta[0])
RESULTS["lr_corr_beta_area_convex"] = float(cov_beta[1, 6] / np.sqrt(cov_beta[1, 1] * cov_beta[6, 6]))
""")

md(r"""
### 2.1 Collinearity: are the coefficients interpretable, and what happens if one feature of a pair is dropped?

We refit the model after removing one member of each highly correlated pair. We also bootstrap the training set (300 resamples) to see how much the individual coefficients vary compared with their sum.
""")
code(r"""
def design(Xraw, feats):
    # Column subset of the raw features, plus the derived feature Solidity = Area / Convex_Area if requested.
    D = pd.DataFrame(Xraw, columns=FEATURES)
    D["Solidity"] = D["Area"] / D["Convex_Area"]
    return D[feats].to_numpy()

# Geometric identity behind the collinearity: a grain is roughly an ellipse, so Area ~ (pi/4) * major * minor
ell = np.pi / 4 * train_df.Major_Axis_Length * train_df.Minor_Axis_Length
RESULTS["corr_area_ellipse"] = float(np.corrcoef(train_df.Area, ell)[0, 1])
print(f"corr(Area, pi/4 * major * minor) = {RESULTS['corr_area_ellipse']:.4f}")

LOW_VIF = ["Major_Axis_Length", "Minor_Axis_Length", "Extent"]
variants = {
    "All 7 features": FEATURES,
    "drop Convex_Area": [f for f in FEATURES if f != "Convex_Area"],
    "drop Area": [f for f in FEATURES if f != "Area"],
    "Convex_Area -> Solidity": [f if f != "Convex_Area" else "Solidity" for f in FEATURES],
    "low-VIF subset (3)": LOW_VIF,
}
rows, coef_cols = [], {}
for name, feats in variants.items():
    Xv = design(X_train, feats)
    m = make_lr().fit(Xv, y_train)
    b, s, _ = lr_inference(StandardScaler().fit_transform(Xv), y_train, m[-1])
    coef_cols[name] = pd.Series(b[1:], index=feats).round(3).astype(str) + " (" + pd.Series(s[1:], index=feats).round(2).astype(str) + ")"
    cvr = cross_validate(make_lr(), Xv, y_train, cv=CV, scoring=["accuracy", "neg_log_loss"])
    rows.append({"model": name, "n_features": len(feats),
                 "CV_accuracy": cvr["test_accuracy"].mean(), "CV_acc_sd": cvr["test_accuracy"].std(),
                 "CV_log_loss": -cvr["test_neg_log_loss"].mean(),
                 "max_VIF": np.diag(np.linalg.inv(np.corrcoef(Xv, rowvar=False))).max()})
drop_coefs = pd.DataFrame(coef_cols).reindex(FEATURES + ["Solidity"]).fillna("dropped")
Xsol = design(X_train, variants["Convex_Area -> Solidity"])
vif_sol = pd.Series(np.diag(np.linalg.inv(np.corrcoef(Xsol, rowvar=False))), index=variants["Convex_Area -> Solidity"])
RESULTS["vif_solidity"] = float(vif_sol["Solidity"])
print(f"VIF of Solidity in the reparameterised model = {RESULTS['vif_solidity']:.2f}")
drop_summary = pd.DataFrame(rows).set_index("model")
save_table(drop_coefs, "lr_drop_coefficients"); save_table(drop_summary, "lr_drop_summary")
print("Coefficient (standard error) for each feature subset:")
display(drop_coefs); display(drop_summary)
""")
code(r"""
rng = np.random.default_rng(SEED)
boot = []
for _ in range(300):
    i = rng.integers(0, n_train, n_train)
    boot.append(make_lr().fit(X_train[i], y_train[i])[-1].coef_.ravel())
boot = pd.DataFrame(boot, columns=FEATURES)
ia, ic = "Area", "Convex_Area"
boot_summary = pd.DataFrame({"boot_mean": boot.mean(), "boot_sd": boot.std(),
                             "P(sign = full-data sign)": (np.sign(boot) == np.sign(coef_tab.loc[FEATURES, "coef"].values)).mean()})
boot_summary.loc["Area + Convex_Area"] = [(boot[ia] + boot[ic]).mean(), (boot[ia] + boot[ic]).std(), np.nan]
save_table(boot_summary, "lr_bootstrap")
display(boot_summary)
RESULTS["boot_corr_area_convex"] = float(np.corrcoef(boot[ia], boot[ic])[0, 1])

fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
ax[0].scatter(boot[ia], boot[ic], s=10, alpha=.6)
ax[0].set_xlabel(r"$w_{\mathrm{Area}}$"); ax[0].set_ylabel(r"$w_{\mathrm{Convex\ Area}}$")
ax[0].set_title(f"Bootstrap LR coefficients (r = {RESULTS['boot_corr_area_convex']:.3f})")
ax[0].axline((0, 0), slope=-1, ls="--", c="grey", lw=1, label="w_A + w_CA = 0")
ax[0].legend()
coef_long = []
for k, v in variants.items():
    w = make_lr().fit(design(X_train, v), y_train)[-1].coef_.ravel()
    coef_long += [{"variant": k, "feature": f.replace("_", " "), "coef": c} for f, c in zip(v, w)]
sns.barplot(pd.DataFrame(coef_long), y="feature", x="coef", hue="variant", ax=ax[1],
            order=[f.replace("_", " ") for f in FEATURES + ["Solidity"]])
ax[1].axvline(0, c="k", lw=.8); ax[1].set_title("Standardised LR coefficients by feature subset")
ax[1].legend(fontsize=8, loc="lower left")
plt.tight_layout(); savefig(fig, "fig02_lr_collinearity"); plt.show()
""")
md(r"""
**Interpretation.**
* **Full model.** The two largest coefficients are $w_{\text{Convex}} \approx +16.6$ and $w_{\text{Area}} \approx -10.7$, with opposite signs, even though both features have almost identical, strongly *positive* univariate associations with Cammeo (Cohen's $d \approx 2.3$). Their standard errors (≈3) are about 35 times larger than that of the uncorrelated `Extent`, which is consistent with VIFs above 1,000.
* **Why the signs look stable but mean little.** The signs do not flip across the bootstrap resamples, so the opposite-sign pattern is a real feature of the likelihood. It is not a statement about size, though. With features this collinear, the model can only learn the *contrast* between the two, $w_{\text{Area}}\,\text{Area} + w_{\text{Convex}}\,\text{Convex} = (w_{\text{Area}}+w_{\text{Convex}})\,\text{Area} + w_{\text{Convex}}\,(\text{Convex} - \text{Area})$. That is, it learns a size term plus a *concavity* term. The **"Convex_Area → Solidity"** row confirms this: if the pair is reparameterised as `Area` and `Solidity = Area/Convex_Area` (VIF ≈ 2), the `Area` coefficient becomes *positive*. Solidity takes a modest negative coefficient (Cammeo grains are slightly less convex), and the fit is equivalent.
* **Dropping one feature of the pair is not enough.** Removing `Convex_Area` flips `Area` to a small positive value (+0.74, SE 2.2) and also flips `Perimeter`. Removing `Area` leaves `Convex_Area` at +10 and makes *both* axis lengths negative. The reason is a geometric identity: a grain is close to an ellipse, so $\text{Area}\approx \tfrac{\pi}{4}\,\text{Major}\times\text{Minor}$ (correlation 0.9993), and eccentricity is itself a function of the two axes. With only one duplicate removed, the remaining features are still collinear (max VIF > 300), and the coefficients redistribute among them.
* **A non-redundant subset is interpretable.** The model with {major axis, minor axis, extent} has VIF ≤ 1.3. Its coefficients are clean: grain *length* dominates, while width and extent contribute almost nothing. Its CV accuracy is *equal or slightly better* (0.932 vs. 0.931).

Collinearity damages **interpretability and parameter variance, not prediction**. CV accuracy (0.931–0.933) and log-loss barely move across the variants. Ranking features by $|w_j|$ in the full model therefore measures collinearity rather than importance.
""")

# ---------------------------------------------------------------- GDA
md(r"""
## 3. Gaussian discriminant analysis (LDA and QDA)

Class-conditional model: $x \mid y=k \sim \mathcal N(\mu_k, \Sigma_k)$ with prior $\pi_k$. The maximum-likelihood estimates are
$\hat\pi_k = n_k/n$, $\hat\mu_k = \bar x_k$, and
* **QDA:** $\hat\Sigma_k = \frac1{n_k}\sum_{i:y_i=k}(x_i-\hat\mu_k)(x_i-\hat\mu_k)^\top$
* **LDA:** $\hat\Sigma = \sum_k \frac{n_k}{n}\hat\Sigma_k$ (pooled MLE).

The **joint training log-likelihood** is $\ell = \sum_i \big[\log\hat\pi_{y_i} + \log\mathcal N(x_i;\hat\mu_{y_i},\hat\Sigma_{y_i})\big]$. It is computed by hand below on the standardised features. Standardisation is an affine map with a constant Jacobian, so it shifts both models' $\ell$ by the same constant and leaves their difference unchanged.
""")
code(r"""
def fit_gda(X, y, shared):
    # MLE fit of Gaussian class-conditionals. Returns priors, means, covariances (biased / MLE).
    prm = {"pi": {}, "mu": {}, "Sigma": {}}
    for k in (0, 1):
        Xk = X[y == k]
        prm["pi"][k], prm["mu"][k] = len(Xk) / len(X), Xk.mean(0)
        prm["Sigma"][k] = np.cov(Xk, rowvar=False, bias=True)
    if shared:
        pooled = sum(prm["pi"][k] * prm["Sigma"][k] for k in (0, 1))
        prm["Sigma"] = {0: pooled, 1: pooled}
    return prm

def class_log_joint(X, prm):
    # n x 2 matrix of log pi_k + log N(x; mu_k, Sigma_k)
    return np.column_stack([np.log(prm["pi"][k]) + stats.multivariate_normal(prm["mu"][k], prm["Sigma"][k]).logpdf(X)
                            for k in (0, 1)])

def gda_loglik(X, y, prm):
    L = class_log_joint(X, prm)
    joint = L[np.arange(len(y)), y].sum()                                      # log p(x, y)
    cond = (L[np.arange(len(y)), y] - np.logaddexp(L[:, 0], L[:, 1])).sum()     # log p(y | x)
    return joint, cond

p = X_train.shape[1]
gda_rows, gda_params = [], {}
for name, shared, k_par in [("LDA", True, 1 + 2 * p + p * (p + 1) // 2), ("QDA", False, 1 + 2 * p + p * (p + 1))]:
    prm = fit_gda(Xs_train, y_train, shared); gda_params[name] = prm
    joint, cond = gda_loglik(Xs_train, y_train, prm)
    # held-out joint log-likelihood per sample, 5-fold CV (scaler re-fitted per fold)
    cv_ll = []
    for tr, va in CV.split(X_train, y_train):
        sc = StandardScaler().fit(X_train[tr])
        pr = fit_gda(sc.transform(X_train[tr]), y_train[tr], shared)
        cv_ll.append(gda_loglik(sc.transform(X_train[va]), y_train[va], pr)[0] / len(va))
    gda_rows.append({"model": name, "n_params": k_par, "train_joint_loglik": joint,
                     "train_loglik_per_sample": joint / n_train, "train_conditional_loglik": cond,
                     "AIC": 2 * k_par - 2 * joint, "BIC": np.log(n_train) * k_par - 2 * joint,
                     "CV_heldout_loglik_per_sample": np.mean(cv_ll)})
gda_tab = pd.DataFrame(gda_rows).set_index("model")

# sanity check: our MLE classifier agrees with scikit-learn's implementations
for name, Est in [("LDA", LinearDiscriminantAnalysis), ("QDA", QuadraticDiscriminantAnalysis)]:
    ours = class_log_joint(Xs_train, gda_params[name]).argmax(1)
    sk = Est().fit(Xs_train, y_train).predict(Xs_train)
    gda_tab.loc[name, "agreement_with_sklearn"] = (ours == sk).mean()
    cvs = cross_validate(make_pipeline(StandardScaler(), Est()), X_train, y_train, cv=CV)["test_score"]
    gda_tab.loc[name, "CV_accuracy"], gda_tab.loc[name, "CV_acc_sd"] = cvs.mean(), cvs.std()

lrt = 2 * (gda_tab.loc["QDA", "train_joint_loglik"] - gda_tab.loc["LDA", "train_joint_loglik"])
df_lrt = gda_tab.loc["QDA", "n_params"] - gda_tab.loc["LDA", "n_params"]
RESULTS.update(gda_lrt=float(lrt), gda_lrt_df=int(df_lrt), gda_lrt_p=float(stats.chi2.sf(lrt, df_lrt)))
save_table(gda_tab, "gda_loglik")
display(gda_tab)
print(f"Likelihood-ratio statistic 2*(l_QDA - l_LDA) = {lrt:.1f} on {df_lrt} df, p = {RESULTS['gda_lrt_p']:.2e}")
""")

md(r"""
### 3.1 Is a shared covariance matrix justified?

We compare the two class covariance matrices (in standardised units) element by element, and test their equality with **Box's M test**.
""")
code(r"""
S0, S1 = gda_params["QDA"]["Sigma"][0], gda_params["QDA"]["Sigma"][1]
n0, n1 = (y_train == 0).sum(), (y_train == 1).sum()

def box_m(Xs, y):
    # Box's M test for equality of covariance matrices (chi-square approximation).
    groups = [Xs[y == k] for k in np.unique(y)]
    p, g = Xs.shape[1], len(groups)
    ns = np.array([len(G) for G in groups]); N = ns.sum()
    Sk = [np.cov(G, rowvar=False) for G in groups]
    Sp = sum((n - 1) * S for n, S in zip(ns, Sk)) / (N - g)
    M = (N - g) * np.linalg.slogdet(Sp)[1] - sum((n - 1) * np.linalg.slogdet(S)[1] for n, S in zip(ns, Sk))
    c = (2 * p**2 + 3 * p - 1) / (6 * (p + 1) * (g - 1)) * (np.sum(1 / (ns - 1)) - 1 / (N - g))
    chi2, dof = M * (1 - c), p * (p + 1) * (g - 1) / 2
    return M, chi2, dof, stats.chi2.sf(chi2, dof)

M, chi2_bm, dof_bm, p_bm = box_m(Xs_train, y_train)
d0, d1 = np.sqrt(np.diag(S0)), np.sqrt(np.diag(S1))
cov_cmp = pd.DataFrame({"SD Osmancik": d0, "SD Cammeo": d1, "variance ratio (C/O)": (d1 / d0) ** 2}, index=FEATURES)
save_table(cov_cmp, "gda_cov_compare")
display(cov_cmp)
R0, R1 = S0 / np.outer(d0, d0), S1 / np.outer(d1, d1)
RESULTS.update(boxm_M=float(M), boxm_chi2=float(chi2_bm), boxm_df=int(dof_bm), boxm_p=float(p_bm),
               logdet_S0=float(np.linalg.slogdet(S0)[1]), logdet_S1=float(np.linalg.slogdet(S1)[1]),
               max_abs_corr_diff=float(np.abs(R1 - R0).max()),
               rel_frob_cov_diff=float(np.linalg.norm(S1 - S0) / np.linalg.norm((S0 + S1) / 2)))
print(f"Box's M = {M:.1f}, chi2 = {chi2_bm:.1f} on {dof_bm:.0f} df, p = {p_bm:.2e}")
print(f"log|Sigma_Osmancik| = {RESULTS['logdet_S0']:.2f}, log|Sigma_Cammeo| = {RESULTS['logdet_S1']:.2f}")
print(f"relative Frobenius difference ||S1 - S0|| / ||mean S|| = {RESULTS['rel_frob_cov_diff']:.3f}; "
      f"max |corr difference| = {RESULTS['max_abs_corr_diff']:.3f}")

lab = [f.replace("_Length", "").replace("_", " ") for f in FEATURES]
fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
vmax = max(np.abs(S0).max(), np.abs(S1).max())
for a, S, t in [(ax[0], S0, "Osmancik"), (ax[1], S1, "Cammeo")]:
    sns.heatmap(S, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-vmax, vmax=vmax, ax=a, cbar=False,
                xticklabels=lab, yticklabels=lab, annot_kws={"size": 8})
    a.set_title(rf"$\hat\Sigma$ {t} (standardised units)")
sns.heatmap(S1 - S0, annot=True, fmt=".2f", cmap="PuOr_r", center=0, ax=ax[2], cbar=False,
            xticklabels=lab, yticklabels=lab, annot_kws={"size": 8})
ax[2].set_title(r"Difference $\hat\Sigma_{Cammeo} - \hat\Sigma_{Osmancik}$")
plt.tight_layout(); savefig(fig, "fig03_covariances"); plt.show()
""")

md(r"""
### 3.2 How Gaussian are the class-conditional features?

The plots show per-class histograms with the fitted MLE normal density overlaid. The table gives sample skewness, excess kurtosis and the D'Agostino–Pearson $K^2$ normality test for each feature and class. With roughly 1,300–1,750 points per class this test will flag even small deviations, so the size of the skewness and kurtosis is the more useful guide.
""")
code(r"""
fig, axes = plt.subplots(2, 4, figsize=(17, 7.5)); axes = axes.ravel()
norm_rows = []
for j, f in enumerate(FEATURES):
    a = axes[j]
    for k in (0, 1):
        v = X_train[y_train == k, j]
        a.hist(v, bins=40, density=True, alpha=.45, color=PALETTE[k], label=CLASS_NAMES[k])
        grid = np.linspace(v.min(), v.max(), 300)
        a.plot(grid, stats.norm.pdf(grid, v.mean(), v.std()), c=PALETTE[k], lw=2)
        norm_rows.append({"feature": f, "class": CLASS_NAMES[k], "skew": stats.skew(v),
                          "excess_kurtosis": stats.kurtosis(v), "K2_pvalue": stats.normaltest(v).pvalue})
    a.set_title(f.replace("_", " ")); a.set_yticks([])
axes[0].legend(fontsize=8)
# last panel: normal Q-Q plot of the worst-behaved feature/class combination
norm_tab = pd.DataFrame(norm_rows).set_index(["feature", "class"])
worst = (norm_tab["skew"].abs() + norm_tab["excess_kurtosis"].abs()).idxmax()
v = X_train[y_train == (1 if "Cammeo" in worst[1] else 0), FEATURES.index(worst[0])]
stats.probplot((v - v.mean()) / v.std(), dist="norm", plot=axes[7])
axes[7].set_title(f"Q-Q: {worst[0].replace('_', ' ')}, {worst[1]}")
axes[7].get_lines()[0].set_markersize(2)
plt.suptitle("Per-class histograms with fitted Gaussian densities (training set)", y=1.0)
plt.tight_layout(); savefig(fig, "fig04_gaussian_hist"); plt.show()
save_table(norm_tab, "gda_normality")
display(norm_tab.unstack("class").round(3))
""")
md(r"""
**Discussion.**
* **Training log-likelihood.** QDA's training log-likelihood is far above LDA's (≈5,218 vs. ≈2,440). Part of this is guaranteed: the models are nested, since LDA is QDA with $\Sigma_0=\Sigma_1$, and QDA has 28 more parameters. The size of the gap goes well beyond that, though. The likelihood-ratio statistic is ≈5,555 on 28 df, Box's M test also rejects equal covariances, and both AIC and BIC strongly prefer QDA. The *held-out* (CV) per-sample log-likelihood is also about twice as high for QDA, so this is not overfitting. The log-likelihoods are positive because the covariance matrices are nearly singular ($\log|\hat\Sigma_k| \approx -24.5$): the area-type features lie close to a low-dimensional subspace, so the densities are very concentrated.
* **What differs between the covariances.** The *correlation* structure is almost the same in the two classes (largest absolute difference ≈ 0.12). The difference is in **scale**. Cammeo has 20–50% more variance in the size features, while Osmancik has about twice the variance in `Eccentricity`. Each class's density is narrow along the near-degenerate directions, so small mismatches in scale there cost a great deal of likelihood. That is why LDA loses so much likelihood even though the two matrices look broadly similar.
* **Is a shared covariance justified?** As a *density model*, no. As a *classifier*, yes. LDA's CV accuracy (0.930) is slightly **higher** than QDA's (0.926), and its test performance is also better (Section 7). The Bayes boundary is nearly linear. The 28 extra covariance parameters mainly change the class densities in directions that do not move the decision boundary, while adding variance to it. A better generative fit is not the same as a better discriminative rule.
* **The Gaussian assumption, feature by feature.** It is good for the size features `Area`, `Convex_Area`, `Perimeter` and `Major_Axis_Length` (|skew| < 0.3, |excess kurtosis| < 0.5). The $K^2$ test still rejects some of these for Osmancik, which is expected at $n\approx1{,}750$. `Minor_Axis_Length` is close to Gaussian, with a slightly heavy left tail for Osmancik. The assumption fails clearly for **`Eccentricity`**, which is bounded above by 1, left-skewed (−0.55 for Cammeo) and heavy-tailed (excess kurtosis 1.2), and for **`Extent`**, which is a bounded ratio that is right-skewed and markedly *platykurtic* (excess kurtosis ≈ −1.07). Its histogram is visibly **bimodal**, with peaks near 0.60 and 0.78 in both classes, a shape that a single Gaussian cannot represent. These deviations are visible in the histograms. They help explain why QDA's more flexible density gains so little in accuracy: the misfit lies in the tails and in `Extent`, which carries almost no class information anyway.
""")

# ---------------------------------------------------------------- SVM
md(r"""
## 4. Support vector machines

Soft-margin SVM: $\min_{w,b}\ \tfrac12\lVert w\rVert^2 + C\sum_i \max(0, 1 - y_i f(x_i))$. The RBF kernel is $k(x,x') = \exp(-\gamma\lVert x-x'\rVert^2)$ with kernel width $\sigma = 1/\sqrt{2\gamma}$.
Both kernels are tuned by **grid search with 5-fold stratified CV** on the training set, with scaling inside the pipeline:
* linear: $C \in \{10^{-3}, 10^{-2.5}, \dots, 10^{3}\}$ (13 values)
* RBF: $C \in \{10^{-2}, \dots, 10^{3}\}$ × $\gamma \in \{10^{-4}, \dots, 10^{1}\}$ (11 × 11 log-spaced values)
""")
code(r"""
C_lin = np.logspace(-3, 3, 13)
C_rbf, G_rbf = np.logspace(-2, 3, 11), np.logspace(-4, 1, 11)

gs_lin = GridSearchCV(make_pipeline(StandardScaler(), SVC(kernel="linear")), {"svc__C": C_lin},
                      cv=CV, scoring="accuracy", n_jobs=-1, return_train_score=True).fit(X_train, y_train)
gs_rbf = GridSearchCV(make_pipeline(StandardScaler(), SVC(kernel="rbf")), {"svc__C": C_rbf, "svc__gamma": G_rbf},
                      cv=CV, scoring="accuracy", n_jobs=-1, return_train_score=True).fit(X_train, y_train)

svm_rows = []
for name, gs in [("Linear SVM", gs_lin), ("RBF SVM", gs_rbf)]:
    est = gs.best_estimator_[-1]
    i = gs.best_index_
    g = gs.best_params_.get("svc__gamma", np.nan)
    svm_rows.append({"model": name, "best_C": gs.best_params_["svc__C"], "best_gamma": g,
                     "kernel_width_sigma": 1 / np.sqrt(2 * g) if g == g else np.nan,
                     "CV_accuracy": gs.best_score_, "CV_acc_sd": gs.cv_results_["std_test_score"][i],
                     "train_accuracy (CV folds)": gs.cv_results_["mean_train_score"][i],
                     "n_SV_Osmancik": est.n_support_[0], "n_SV_Cammeo": est.n_support_[1],
                     "n_SV_total": est.n_support_.sum(), "SV_fraction": est.n_support_.sum() / n_train,
                     "n_bounded_SV (alpha=C)": int(np.isclose(np.abs(est.dual_coef_), est.C).sum())})
svm_tab = pd.DataFrame(svm_rows).set_index("model")
save_table(svm_tab, "svm_summary")
display(svm_tab.T)
""")
code(r"""
# support-vector count across the grid (refit on the full training set at each C)
sv_frac_lin = [make_pipeline(StandardScaler(), SVC(kernel="linear", C=c)).fit(X_train, y_train)[-1].n_support_.sum() / n_train
               for c in C_lin]
best_C_rbf = gs_rbf.best_params_["svc__C"]
sv_frac_rbf = [make_pipeline(StandardScaler(), SVC(kernel="rbf", C=best_C_rbf, gamma=g)).fit(X_train, y_train)[-1].n_support_.sum() / n_train
               for g in G_rbf]
cvres_lin = pd.DataFrame(gs_lin.cv_results_)
cvres_rbf = pd.DataFrame(gs_rbf.cv_results_)
save_table(cvres_lin[["param_svc__C", "mean_train_score", "mean_test_score", "std_test_score"]], "svm_linear_grid")
heat = cvres_rbf.pivot(index="param_svc__C", columns="param_svc__gamma", values="mean_test_score")
save_table(heat, "svm_rbf_grid")

fig, ax = plt.subplots(1, 3, figsize=(18, 4.8))
ax[0].semilogx(C_lin, cvres_lin.mean_train_score, "o-", label="train (CV folds)")
ax[0].semilogx(C_lin, cvres_lin.mean_test_score, "s-", label="validation (5-fold CV)")
ax[0].fill_between(C_lin, cvres_lin.mean_test_score - cvres_lin.std_test_score,
                   cvres_lin.mean_test_score + cvres_lin.std_test_score, alpha=.2, color="C1")
ax[0].axvline(gs_lin.best_params_["svc__C"], ls="--", c="grey")
ax2 = ax[0].twinx(); ax2.semilogx(C_lin, sv_frac_lin, "^:", c="C2", label="SV fraction"); ax2.set_ylabel("SV fraction", color="C2")
ax2.grid(False)
ax[0].set_xlabel("C"); ax[0].set_ylabel("accuracy"); ax[0].set_title("Linear SVM: accuracy and SV fraction vs C")
ax[0].legend(loc="center right", fontsize=8)
sns.heatmap(heat, annot=True, fmt=".3f", cmap="viridis", ax=ax[1], annot_kws={"size": 6.5}, vmin=.85,
            xticklabels=[f"{g:.0e}" for g in G_rbf], yticklabels=[f"{c:.0e}" for c in C_rbf], cbar=False)
ax[1].set_xlabel(r"$\gamma$"); ax[1].set_ylabel("C"); ax[1].set_title("RBF SVM: 5-fold CV accuracy")
ax[1].invert_yaxis()
tr_rbf = cvres_rbf[cvres_rbf.param_svc__C == best_C_rbf]
ax[2].semilogx(G_rbf, tr_rbf.mean_train_score, "o-", label="train (CV folds)")
ax[2].semilogx(G_rbf, tr_rbf.mean_test_score, "s-", label="validation (5-fold CV)")
ax[2].axvline(gs_rbf.best_params_["svc__gamma"], ls="--", c="grey")
ax3 = ax[2].twinx(); ax3.semilogx(G_rbf, sv_frac_rbf, "^:", c="C2"); ax3.set_ylabel("SV fraction", color="C2"); ax3.grid(False)
ax[2].set_xlabel(r"$\gamma$ (larger = narrower kernel)"); ax[2].set_ylabel("accuracy")
ax[2].set_title(f"RBF SVM at C = {best_C_rbf:.3g}: over-fitting as $\\gamma$ grows"); ax[2].legend(fontsize=8)
plt.tight_layout(); savefig(fig, "fig05_svm"); plt.show()
""")
md(r"""
**Discussion.** The linear and RBF SVMs reach practically the same CV accuracy. The best RBF model pairs a *large* $C$ with a *small* $\gamma$. A wide kernel like this is almost linear over the region the data occupy, so the cross-validation on its own has found that the extra capacity of the kernel is not needed. Each kernel keeps about 18% of the training points as support vectors. This high fraction is expected for overlapping classes, because every margin violator and every misclassified point becomes a support vector. A useful heuristic is that the SV fraction is roughly bounded below by twice the error rate, and most of these support vectors are *bounded* ($\alpha_i = C$). In the heat map, accuracy drops sharply when $\gamma$ becomes large: the kernel becomes very local, the training accuracy approaches 1, the validation accuracy falls, and the fraction of support vectors climbs sharply (to about 70% at $\\gamma=10$). Small $C$ with small $\gamma$ under-fits. The best region is a diagonal ridge where $C$ and $\gamma$ trade off against each other.
""")

# ---------------------------------------------------------------- Decision tree
md(r"""
## 5. Decision tree

The splits are chosen greedily with the Gini criterion. We first grow the **unpruned** tree, then prune by restricting `max_depth` to values from 1 to 20. Training accuracy and **validation accuracy (5-fold CV)** are plotted on the same axes. We select the depth with the best CV accuracy, breaking ties in favour of the shallower tree, from depths ≤ 5 as the brief requires.
""")
code(r"""
make_tree = lambda d=None: make_pipeline(StandardScaler(), DecisionTreeClassifier(max_depth=d, random_state=SEED))
full_tree = make_tree().fit(X_train, y_train)
full_cv = cross_validate(make_tree(), X_train, y_train, cv=CV, return_train_score=True)
RESULTS.update(unpruned_depth=int(full_tree[-1].get_depth()), unpruned_leaves=int(full_tree[-1].get_n_leaves()),
               unpruned_train_acc=float(full_tree.score(X_train, y_train)),
               unpruned_cv_acc=float(full_cv["test_score"].mean()), unpruned_cv_sd=float(full_cv["test_score"].std()))
print(f"Unpruned tree: depth {RESULTS['unpruned_depth']}, {RESULTS['unpruned_leaves']} leaves, "
      f"train acc {RESULTS['unpruned_train_acc']:.4f}, CV acc {RESULTS['unpruned_cv_acc']:.4f} +/- {RESULTS['unpruned_cv_sd']:.4f}")

depths = np.arange(1, 21)
dep_rows = []
for d in depths:
    r = cross_validate(make_tree(d), X_train, y_train, cv=CV, return_train_score=True)
    dep_rows.append({"max_depth": d, "train_acc": r["train_score"].mean(), "val_acc": r["test_score"].mean(),
                     "val_sd": r["test_score"].std(), "full_train_acc": make_tree(d).fit(X_train, y_train).score(X_train, y_train),
                     "n_leaves": make_tree(d).fit(X_train, y_train)[-1].get_n_leaves()})
dep_tab = pd.DataFrame(dep_rows).set_index("max_depth")
save_table(dep_tab, "tree_depth")
best_overall = int(dep_tab.val_acc.idxmax())
BEST_DEPTH = int(dep_tab.loc[:5, "val_acc"].round(6).idxmax())      # idxmax returns first (=shallowest) tie
RESULTS.update(tree_best_depth_overall=best_overall, tree_best_depth=BEST_DEPTH,
               tree_best_cv=float(dep_tab.loc[BEST_DEPTH, "val_acc"]), tree_best_cv_sd=float(dep_tab.loc[BEST_DEPTH, "val_sd"]))
print(f"best depth over 1..20 = {best_overall}; selected depth (<=5) = {BEST_DEPTH}")
display(dep_tab.round(4))

fig, ax = plt.subplots(figsize=(9, 4.8))
ax.plot(depths, dep_tab.train_acc, "o-", label="training accuracy (mean over CV training folds)")
ax.plot(depths, dep_tab.val_acc, "s-", label="validation accuracy (5-fold CV)")
ax.fill_between(depths, dep_tab.val_acc - dep_tab.val_sd, dep_tab.val_acc + dep_tab.val_sd, alpha=.2, color="C1")
ax.axhline(RESULTS["unpruned_cv_acc"], ls=":", c="C3", label=f"unpruned tree CV acc (depth {RESULTS['unpruned_depth']})")
ax.axvline(BEST_DEPTH, ls="--", c="grey", label=f"selected depth = {BEST_DEPTH}")
ax.set_xticks(depths); ax.set_xlabel("max_depth"); ax.set_ylabel("accuracy")
ax.set_title("Decision tree: training vs validation accuracy"); ax.legend(fontsize=8)
plt.tight_layout(); savefig(fig, "fig06_tree_depth"); plt.show()
""")

md(r"""
### 5.1 Is the tree affected by standardisation?

A split $x_j \le t$ only depends on the **ordering** of the values of $x_j$. Standardising is a strictly increasing affine map applied to each feature separately, $x_j \mapsto (x_j-m_j)/s_j$, so it keeps every ordering. The candidate partitions, their Gini impurities, and therefore the fitted tree are the same, with each threshold moved by the same map. We check this numerically.
""")
code(r"""
tree_raw = DecisionTreeClassifier(random_state=SEED).fit(X_train, y_train)
tree_std = DecisionTreeClassifier(random_state=SEED).fit(Xs_train, y_train)
internal = tree_raw.tree_.feature >= 0
same_feat = np.array_equal(tree_raw.tree_.feature, tree_std.tree_.feature)
mapped_thr = tree_std.tree_.threshold[internal] * scaler.scale_[tree_std.tree_.feature[internal]] + scaler.mean_[tree_std.tree_.feature[internal]]
# sklearn places thresholds at mid-points between adjacent values; the mid-point is preserved by affine maps
thr_close = np.allclose(mapped_thr, tree_raw.tree_.threshold[internal], rtol=1e-6)
X_probe = np.random.default_rng(SEED).uniform(X_train.min(0), X_train.max(0), size=(20000, 7))  # synthetic unseen inputs
same_pred = (tree_raw.predict(X_probe) == tree_std.predict(scaler.transform(X_probe))).all()
same_imp = np.allclose(tree_raw.feature_importances_, tree_std.feature_importances_)
RESULTS.update(tree_std_same_structure=bool(same_feat), tree_std_same_thresholds=bool(thr_close),
               tree_std_same_predictions=bool(same_pred), tree_std_same_importances=bool(same_imp))
print(f"identical split features: {same_feat}\nthresholds map exactly through the scaler: {thr_close}\n"
      f"identical predictions on unseen inputs: {same_pred}\nidentical Gini importances: {same_imp}")
""")

md(r"""
### 5.2 Final pruned tree and Gini importances

Because the tree is unaffected by standardisation, we draw the selected tree fitted on the **raw** features so the thresholds are in pixel units. The depth-3 tree is also shown to illustrate what the extra splits do.
""")
code(r"""
pruned_raw = DecisionTreeClassifier(max_depth=BEST_DEPTH, random_state=SEED).fit(X_train, y_train)
d3_raw = DecisionTreeClassifier(max_depth=3, random_state=SEED).fit(X_train, y_train)
print(export_text(pruned_raw, feature_names=FEATURES, decimals=4))

fig, ax = plt.subplots(1, 2, figsize=(20, 6.5), gridspec_kw={"width_ratios": [1, 2.4]})
plot_tree(pruned_raw, feature_names=FEATURES, class_names=["Osmancik", "Cammeo"], filled=True, rounded=True,
          impurity=True, proportion=False, ax=ax[0], fontsize=10)
ax[0].set_title(f"Selected pruned tree (max_depth = {BEST_DEPTH})")
plot_tree(d3_raw, feature_names=FEATURES, class_names=["Osmancik", "Cammeo"], filled=True, rounded=True,
          impurity=True, ax=ax[1], fontsize=8)
ax[1].set_title("Depth-3 tree for comparison (raw feature units)")
plt.tight_layout(); savefig(fig, "fig07_tree"); plt.show()
""")
code(r"""
full_lr_rank = coef_tab["coef"].abs()
red_feats = LOW_VIF
red_lr = make_lr().fit(design(X_train, red_feats), y_train)
red_coef = pd.Series(np.abs(red_lr[-1].coef_.ravel()), index=red_feats).reindex(FEATURES)
imp = pd.DataFrame({
    f"Gini imp. (depth {BEST_DEPTH})": pruned_raw.feature_importances_,
    "Gini imp. (depth 3)": d3_raw.feature_importances_,
    "Gini imp. (unpruned)": tree_raw.feature_importances_,
    "|LR coef| (all 7)": full_lr_rank.reindex(FEATURES).values,
    "|LR coef| (low-VIF 3)": red_coef.values,
}, index=FEATURES)
ranks = imp.rank(ascending=False, method="min")
imp_tab = (imp.round(4).astype(str) + "  (#" + ranks.fillna(0).astype(int).astype(str) + ")").where(imp.notna(), "not used")
save_table(imp, "importance_compare")
display(imp_tab)
rho_full = stats.spearmanr(imp["Gini imp. (unpruned)"], imp["|LR coef| (all 7)"]).statistic
RESULTS.update(spearman_unpruned_vs_lr_full=float(rho_full))
rho = {"|LR coef| (all 7)": rho_full}
print("Spearman rank correlation, unpruned-tree Gini importance vs |LR coef|:", {k: round(v, 3) for k, v in rho.items()})

fig, ax = plt.subplots(1, 2, figsize=(14, 4.2))
(imp.iloc[:, :3] / imp.iloc[:, :3].sum()).plot.barh(ax=ax[0]); ax[0].invert_yaxis(); ax[0].set_title("Gini (impurity-decrease) importances")
(imp.iloc[:, 3:]).plot.barh(ax=ax[1], color=["C3", "C4"]); ax[1].invert_yaxis(); ax[1].set_title("|standardised LR coefficient|")
for a in ax: a.set_yticklabels([f.replace("_", " ") for f in FEATURES])
plt.tight_layout(); savefig(fig, "fig08_importance"); plt.show()
""")
md(r"""
**Discussion.**
* **Overfitting.** The unpruned tree (depth 20, 216 leaves) has 100% training accuracy but the worst CV accuracy (≈0.896). As depth grows, training accuracy rises monotonically towards 1 and validation accuracy *falls* almost monotonically. This is the textbook high-variance regime: below the top level, splits mostly carve up the overlap region, where labels are close to random given the features.
* **Depth selection.** CV prefers a **single split** (`Major_Axis_Length` ≤ 191.8 px), at 0.928 ± 0.006. Depths 1–3 have the same CV accuracy within noise. Depth 2 makes *exactly the same predictions* as depth 1, because each of its splits keeps the parent's majority class in both children. Depth 3 relabels only one 40-grain leaf, which is an exact 20/20 tie, so its training accuracy does not change either. The extra splits make the leaves purer without improving predictions, so parsimony picks depth 1.
* **Standardisation.** As argued above and verified numerically, standardisation has no effect on the tree.
* **Gini importances vs. LR coefficients.** The tree ranks `Major_Axis_Length` first by a wide margin: importance 1.0 at depth 1 and 0.81 unpruned. Trees choose *one* representative from a group of correlated features, and the others get little credit because they add almost no extra impurity reduction. In the unpruned tree, `Extent` ranks third, even though it has almost no class signal ($d=-0.24$). This is a known bias of impurity-based importance: deep, noise-fitting splits on a continuous, uncorrelated feature accumulate small impurity decreases. The full LR ranking is led by `Convex_Area` and `Area`, which reflects collinearity, so the two rankings are *anti*-correlated (Spearman ≈ −0.46). The non-redundant LR model, however, agrees with the tree on the main point: **grain length is the dominant feature**, and width and extent matter little.
""")

# ---------------------------------------------------------------- Boundaries + learning curves
md(r"""
## 6. Decision boundaries and bias–variance (training set only)

To *see* each method's inductive bias, we refit every model on the first two principal components of the standardised features and plot its decision regions. PC1 is essentially grain size and PC2 grain shape. Learning curves (5-fold CV) then show how each model's training and validation accuracy change with the number of training samples.
""")
code(r"""
pca = make_pipeline(StandardScaler(), PCA(n_components=2, random_state=SEED)).fit(X_train)
Z = pca.transform(X_train)
RESULTS["pca2_explained_var"] = float(pca[-1].explained_variance_ratio_.sum())
best_lin_C = gs_lin.best_params_["svc__C"]; best_rbf = (gs_rbf.best_params_["svc__C"], gs_rbf.best_params_["svc__gamma"])
models2d = {
    "Logistic regression": LogisticRegression(alpha=0.0, max_iter=20000),
    "LDA": LinearDiscriminantAnalysis(), "QDA": QuadraticDiscriminantAnalysis(),
    f"Linear SVM (C={best_lin_C:g})": SVC(kernel="linear", C=best_lin_C),
    f"RBF SVM (C={best_rbf[0]:.3g}, γ={best_rbf[1]:g})": SVC(kernel="rbf", C=best_rbf[0], gamma=best_rbf[1]),
    "RBF SVM, γ=10 (over-fit)": SVC(kernel="rbf", C=best_rbf[0], gamma=10),
    f"Tree (depth {BEST_DEPTH})": DecisionTreeClassifier(max_depth=BEST_DEPTH, random_state=SEED),
    "Tree (unpruned)": DecisionTreeClassifier(random_state=SEED),
}
xx, yy = np.meshgrid(np.linspace(Z[:, 0].min() - .5, Z[:, 0].max() + .5, 400), np.linspace(Z[:, 1].min() - .5, Z[:, 1].max() + .5, 400))
fig, axes = plt.subplots(2, 4, figsize=(20, 9)); axes = axes.ravel()
sel = np.random.default_rng(SEED).choice(n_train, 900, replace=False)
for a, (name, m) in zip(axes, models2d.items()):
    m.fit(Z, y_train)
    cv2 = cross_validate(m, Z, y_train, cv=CV)["test_score"].mean()
    a.contourf(xx, yy, m.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape), alpha=.25, cmap="coolwarm", levels=[-.5, .5, 1.5])
    a.scatter(Z[sel, 0], Z[sel, 1], c=[PALETTE[k] for k in y_train[sel]], s=6, alpha=.6)
    a.set_title(f"{name}\ntrain {m.score(Z, y_train):.3f} | CV {cv2:.3f}", fontsize=10)
    a.set_xlabel("PC1 (size)"); a.set_ylabel("PC2 (shape)")
plt.suptitle(f"Decision regions in the first two principal components ({RESULTS['pca2_explained_var']:.1%} of variance)", y=1.0)
plt.tight_layout(); savefig(fig, "fig09_boundaries"); plt.show()
""")
code(r"""
lc_models = {
    "Logistic regression": make_lr(),
    "QDA": make_pipeline(StandardScaler(), QuadraticDiscriminantAnalysis()),
    "RBF SVM (tuned)": gs_rbf.best_estimator_,
    f"Tree (depth {BEST_DEPTH})": make_tree(BEST_DEPTH),
    "Tree (unpruned)": make_tree(),
}
sizes = np.linspace(0.08, 1.0, 10)
fig, axes = plt.subplots(1, len(lc_models), figsize=(20, 3.9), sharey=True)
lc_rows = []
for a, (name, m) in zip(axes, lc_models.items()):
    ns, tr, va = learning_curve(m, X_train, y_train, train_sizes=sizes, cv=CV, n_jobs=-1, shuffle=True, random_state=SEED)
    a.plot(ns, tr.mean(1), "o-", label="train"); a.plot(ns, va.mean(1), "s-", label="validation")
    a.fill_between(ns, va.mean(1) - va.std(1), va.mean(1) + va.std(1), alpha=.2, color="C1")
    a.set_title(name, fontsize=10); a.set_xlabel("# training samples")
    lc_rows.append({"model": name, "gap_at_full_size": tr.mean(1)[-1] - va.mean(1)[-1], "val_at_full": va.mean(1)[-1], "val_at_smallest": va.mean(1)[0]})
axes[0].set_ylabel("accuracy"); axes[0].legend(); axes[0].set_ylim(.85, 1.005)
plt.tight_layout(); savefig(fig, "fig10_learning_curves"); plt.show()
lc_tab = save_table(pd.DataFrame(lc_rows).set_index("model"), "learning_curves")
display(lc_tab)
""")

# ---------------------------------------------------------------- Final evaluation
md(r"""
## 7. Final evaluation on the held-out test set (used once)

Every model below has its hyperparameters **already fixed** from training-set CV. Each one is refit on the full training set and evaluated on the test set **in this single cell**. Nothing earlier in the notebook used test labels. 95% confidence intervals for test accuracy come from 5,000 bootstrap resamples of the test set. The McNemar exact test compares each model's test errors with those of the logistic regression.
""")
code(r"""
final_models = {
    "Logistic regression (MLE, 7 feat.)": make_lr(),
    "Logistic regression (MLE, 3 feat. low-VIF)": make_lr(),
    "LDA": make_pipeline(StandardScaler(), LinearDiscriminantAnalysis()),
    "QDA": make_pipeline(StandardScaler(), QuadraticDiscriminantAnalysis()),
    f"Linear SVM (C={best_lin_C:g})": gs_lin.best_estimator_,
    f"RBF SVM (C={best_rbf[0]:.3g}, gamma={best_rbf[1]:g})": gs_rbf.best_estimator_,
    "Decision tree (unpruned)": make_tree(),
    f"Decision tree (max_depth={BEST_DEPTH})": make_tree(BEST_DEPTH),
}
feat_idx = {name: ([FEATURES.index(f) for f in LOW_VIF] if "low-VIF" in name else list(range(7))) for name in final_models}

cv_acc, preds, scores = {}, {}, {}
for name, m in final_models.items():
    Xi = X_train[:, feat_idx[name]]
    cv_acc[name] = cross_validate(m, Xi, y_train, cv=CV)["test_score"]
    m.fit(Xi, y_train)                                      # refit on all training data (grid-search models are already refit)

# ======================= TEST SET: touched only here =======================
rng = np.random.default_rng(SEED)
boot_idx = rng.integers(0, len(y_test), (5000, len(y_test)))
rows = []
for name, m in final_models.items():
    Xt = X_test[:, feat_idx[name]]
    yhat = m.predict(Xt)
    s = m.decision_function(Xt) if hasattr(m, "decision_function") else m.predict_proba(Xt)[:, 1]
    preds[name], scores[name] = yhat, s
    correct = (yhat == y_test)
    boot_acc = correct[boot_idx].mean(1)
    rows.append({"model": name,
                 "CV acc (train)": f"{cv_acc[name].mean():.4f} ± {cv_acc[name].std():.4f}",
                 "Test accuracy": accuracy_score(y_test, yhat),
                 "95% CI": f"[{np.percentile(boot_acc, 2.5):.3f}, {np.percentile(boot_acc, 97.5):.3f}]",
                 "Balanced acc.": balanced_accuracy_score(y_test, yhat),
                 "Precision (Cammeo)": precision_score(y_test, yhat), "Recall (Cammeo)": recall_score(y_test, yhat),
                 "F1 (Cammeo)": f1_score(y_test, yhat), "ROC AUC": roc_auc_score(y_test, s),
                 "Train accuracy": m.score(X_train[:, feat_idx[name]], y_train)})
ref = preds["Logistic regression (MLE, 7 feat.)"] == y_test
for r in rows:
    c = preds[r["model"]] == y_test
    b, cc = int((ref & ~c).sum()), int((~ref & c).sum())
    r["McNemar p vs LR"] = 1.0 if b + cc == 0 else stats.binomtest(min(b, cc), b + cc, 0.5).pvalue
final_tab = pd.DataFrame(rows).set_index("model")
save_table(final_tab, "final_test_results")
final_tab.style.format(precision=4).highlight_max(subset=["Test accuracy", "ROC AUC", "F1 (Cammeo)"], color="#d4f4dd")
""")
code(r"""
fig = plt.figure(figsize=(16, 5.4))
ax0 = fig.add_axes([0.04, 0.1, 0.36, 0.8])
for name, s in scores.items():
    fpr, tpr, _ = roc_curve(y_test, s)
    ax0.plot(fpr, tpr, lw=1.4, label=f"{name} (AUC {roc_auc_score(y_test, s):.3f})")
ax0.plot([0, 1], [0, 1], "k:", lw=.8); ax0.set_xlabel("false positive rate"); ax0.set_ylabel("true positive rate (Cammeo)")
ax0.set_title("ROC curves on the test set (zoomed)"); ax0.legend(fontsize=7, loc="lower right")
ax0.set_xlim(-.01, .4); ax0.set_ylim(.6, 1.01)
gs_ = fig.add_gridspec(2, 4, left=.47, right=.99, top=.88, bottom=.08, wspace=.45, hspace=.75)
for i, (name, p_) in enumerate(preds.items()):
    cm = confusion_matrix(y_test, p_)
    a = fig.add_subplot(gs_[i // 4, i % 4])
    sns.heatmap(cm, annot=True, fmt="d", cbar=False, cmap="Blues", ax=a, xticklabels=["O", "C"], yticklabels=["O", "C"])
    a.set_title(name.replace(" (", "\n("), fontsize=7.5); a.set_xlabel("pred", fontsize=7); a.set_ylabel("true", fontsize=7)
savefig(fig, "fig11_test_roc_cm"); plt.show()
""")

md(r"""
## 8. Summary

* **The problem is almost linear, and all linear-boundary models are statistically tied.** Test accuracy is 92.4–93.8% for LR (7 features), LDA, QDA, linear SVM and RBF SVM, with AUC 0.977–0.978 for all of them. Their bootstrap 95% CIs (about ±1.8 pp) overlap heavily, and no McNemar test against LR is significant at 5%. LDA has the highest test accuracy (93.8%, p = 0.057 vs. LR). In CV, the linear SVM was best (93.5%), which shows that differences of a few tenths of a point are noise. The tuned RBF SVM chose a wide kernel ($\gamma=0.01$), so it is effectively linear.
* **Capacity beyond linear mostly adds variance.** The unpruned tree is the clearest case: 100% on train and 88.5% on test, significantly worse than LR (McNemar p ≈ 2×10⁻⁵, well below the Bonferroni threshold). The same pattern appears in the RBF SVM at large $\gamma$ (CV accuracy falls to 0.88 while training accuracy reaches 1.0) and, mildly, in QDA. The learning curves show a train/validation gap of about 0.1–0.2 pp for the linear models and LDA/QDA, against about 10 pp for the unpruned tree.
* **High bias can also cost accuracy.** The depth-1 stump uses only grain length and reaches 91.6% on test, 1.2 points below LR, because it ignores the shape information the linear models combine. Its McNemar p = 0.02 is not significant after a Bonferroni correction for the 7 comparisons (threshold 0.007), so the gap is suggestive rather than conclusive.
* **Collinearity matters for interpretation more than for prediction.** The full-model LR coefficients for the area features are not individually interpretable, so ranking features by $|w|$ in that model is misleading. Gini importances pick one representative from each correlated group. The 3-feature low-VIF model is fully interpretable and ties in CV, but it is significantly worse on the test set (91.2%, p = 0.004, still significant after a Bonferroni correction). This suggests that dropping `Eccentricity` and the area features throws away a small but real amount of shape signal. Interpretability through feature removal is not free.
""")
code(r"""
RESULTS["versions"] = {"python": __import__("sys").version.split()[0], "sklearn": sklearn.__version__, "numpy": np.__version__,
                       "pandas": pd.__version__, "scipy": __import__("scipy").__version__,
                       "matplotlib": __import__("matplotlib").__version__, "seaborn": sns.__version__}
RESULTS["svm"] = svm_tab.reset_index().to_dict(orient="records")
with open(RES_DIR / "results.json", "w") as fh:
    json.dump(RESULTS, fh, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print(json.dumps({k: v for k, v in RESULTS.items() if k not in ("svm",)}, indent=1, default=str))
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}}
nbf.write(nb, "rice_classification.ipynb")
print("wrote rice_classification.ipynb with", len(cells), "cells")
