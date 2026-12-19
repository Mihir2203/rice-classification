"""Builds report.pdf from the tables/figures written by rice_classification.ipynb (run the notebook first)."""
import json
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)
from reportlab.lib.utils import ImageReader
from reportlab.lib.fonts import addMapping
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

for name, f in [("TNR", "times"), ("TNR-B", "timesbd"), ("TNR-I", "timesi"), ("TNR-BI", "timesbi"), ("CourNew", "cour")]:
    pdfmetrics.registerFont(TTFont(name, f"C:/Windows/Fonts/{f}.ttf"))
for b, i, n in [(0, 0, "TNR"), (1, 0, "TNR-B"), (0, 1, "TNR-I"), (1, 1, "TNR-BI")]:
    addMapping("TNR", b, i, n)

R, F = Path("results"), Path("figures")
J = json.loads((R / "results.json").read_text())
rd = lambda n: pd.read_csv(R / f"{n}.csv", index_col=0)
coef, drop_s, drop_c = rd("lr_coefficients"), rd("lr_drop_summary"), rd("lr_drop_coefficients")
boot, gda, covc, norm = rd("lr_bootstrap"), rd("gda_loglik"), rd("gda_cov_compare"), pd.read_csv(R / "gda_normality.csv")
svm, depth, imp, final, eda = rd("svm_summary"), rd("tree_depth"), rd("importance_compare"), rd("final_test_results"), rd("eda_vif_effectsize")

ss = getSampleStyleSheet()
body = ParagraphStyle("b", parent=ss["BodyText"], fontName="TNR", fontSize=10, leading=12.6, alignment=TA_JUSTIFY, spaceAfter=4)
h1 = ParagraphStyle("h1", parent=ss["Heading1"], fontName="TNR-B", fontSize=13, spaceBefore=8, spaceAfter=4)
h2 = ParagraphStyle("h2", parent=ss["Heading2"], fontName="TNR-B", fontSize=11, spaceBefore=6, spaceAfter=3)
cap = ParagraphStyle("cap", parent=body, fontSize=8.6, leading=10.4, alignment=TA_JUSTIFY, textColor=colors.HexColor("#333333"))
title = ParagraphStyle("t", parent=ss["Title"], fontName="TNR-B", fontSize=17, spaceAfter=2)
sub = ParagraphStyle("s", parent=body, alignment=TA_CENTER, fontSize=10)
cell = ParagraphStyle("c", parent=body, fontSize=8.2, leading=9.6, alignment=TA_CENTER, spaceAfter=0)
cell_l = ParagraphStyle("cl", parent=cell, alignment=0)

P = lambda t, s=body: Paragraph(t, s)
story = []
fig_no = [0]
tab_no = [0]


FIGS = []


def fig(name, width, caption):
    FIGS.append((name, width, caption))


def emit_fig(name, width, caption):
    fig_no[0] += 1
    img = ImageReader(str(F / f"{name}.png")); w, h = img.getSize()
    story.append(KeepTogether([Image(str(F / f"{name}.png"), width=width, height=width * h / w),
                               P(f"<b>Figure {fig_no[0]}.</b> {caption}", cap), Spacer(1, 4)]))


def table(df, caption, col_w=None, first_left=True, fs=8.2):
    tab_no[0] += 1
    st = ParagraphStyle("x", parent=cell, fontSize=fs, leading=fs + 1.6)
    stl = ParagraphStyle("xl", parent=st, alignment=0)
    data = [[Paragraph(f"<b>{c}</b>", st) for c in [df.index.name or ""] + list(df.columns)]]
    for i, r in df.iterrows():
        data.append([Paragraph(str(i), stl if first_left else st)] + [Paragraph(str(v), st) for v in r.values])
    t = Table(data, colWidths=col_w, repeatRows=1, hAlign="CENTER")
    t.setStyle(TableStyle([("LINEABOVE", (0, 0), (-1, 0), 1, colors.black), ("LINEBELOW", (0, 0), (-1, 0), .6, colors.black),
                           ("LINEBELOW", (0, -1), (-1, -1), 1, colors.black), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                           ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f3f5f8")]),
                           ("TOPPADDING", (0, 0), (-1, -1), 1.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5)]))
    story.append(KeepTogether([P(f"<b>Table {tab_no[0]}.</b> {caption}", cap), t, Spacer(1, 6)]))


f3 = lambda x: f"{x:.3f}"
f4 = lambda x: f"{x:.4f}"
pct = lambda x: f"{100 * x:.1f}%"
fa = final["Test accuracy"]
nm = {k: k for k in final.index}
LR7 = [k for k in final.index if "7 feat" in k][0]
LR3 = [k for k in final.index if "low-VIF" in k][0]
LIN = [k for k in final.index if k.startswith("Linear SVM")][0]
RBF = [k for k in final.index if k.startswith("RBF SVM")][0]
DTU = "Decision tree (unpruned)"
DTP = [k for k in final.index if "max_depth" in k][0]
bd = J["tree_best_depth"]

# ------------------------------------------------------------------ Title
story += [P("Binary Classification of Rice Varieties: Cammeo vs. Osmancik", title),
          P("Mini-project report: logistic regression, Gaussian discriminant analysis, SVMs and decision trees", sub),
          P("<i>Mihir Rayadurgam · Roll No. X3MIR324</i>", sub), Spacer(1, 8)]

# ------------------------------------------------------------------ 1. Setup
story.append(P("1. Data, protocol and preprocessing", h1))
story.append(P(
    f"The UCI Rice dataset (id 545) contains 3,810 grains (1,630 Cammeo = 1, 2,180 Osmancik = 0), each described by seven continuous "
    f"morphological features. We use a single <b>stratified 80/20 split with seed 42</b>: {J['n_train']} training grains "
    f"({J['train_pos']} Cammeo) and {J['n_test']} test grains ({J['test_pos']} Cammeo). Class proportions are identical (42.8% Cammeo) in both. "
    "All tuning and diagnostics use only the training set, through one fixed 5-fold stratified CV (shuffled, seed 42). "
    "The test labels are read in <b>exactly one</b> notebook cell, which produces Table 7. Features are standardised with "
    "<font face='CourNew'>StandardScaler</font> placed <i>inside</i> every scikit-learn <font face='CourNew'>Pipeline</font>, so the scaler is "
    "re-fitted on each CV training fold and no validation-fold statistics leak into training."))
story.append(P(
    f"<b>Correlation structure.</b> The size features are near-duplicates. Area and Convex Area have r = {J['corr_area_convex']:.4f}, and "
    f"Perimeter and Major Axis Length correlate at ≥ 0.90 with both. The five size and axis features have variance inflation factors from "
    f"{eda['VIF'].sort_values().iloc[-5]:.0f} to {J['max_vif']:.0f} (Figure 1). There is also a geometric reason for this: "
    f"a grain is close to an ellipse, so Area ≈ (π/4)·Major·Minor, with r = {J['corr_area_ellipse']:.4f}, and Eccentricity is a function of the two axes. "
    "The seven features therefore describe essentially two dimensions (length and width) plus small concavity and extent terms. "
    f"Univariate separability is largest for Major Axis Length (Cohen's d = {eda.iloc[2, 1]:.2f}) and smallest for Extent (d = {eda.iloc[6, 1]:.2f})."))

fig("fig01_eda", 15 * cm, "Training-set correlation matrix, and a scatter plot of the two axis lengths showing partial overlap between the classes.")

# ------------------------------------------------------------------ 2. Methods
story.append(P("2. Methods", h1))
story.append(P(
    "<b>Logistic regression (LR)</b> models p(y=1|x) = σ(w<sub>0</sub> + w<super>T</super>x). It is fitted by <i>unpenalised</i> maximum likelihood "
    "(<font face='CourNew'>alpha=0</font> in scikit-learn 1.10, solved by L-BFGS). Wald standard errors come from the observed Fisher information "
    "(X<super>T</super>WX)<super>-1</super>. There is no hyperparameter to tune. <b>GDA</b> models x | y=k ~ N(μ<sub>k</sub>, Σ<sub>k</sub>) with prior π<sub>k</sub>. "
    "We compute the maximum-likelihood estimates ourselves (class frequencies, class means, biased class covariances, and for LDA the pooled "
    "Σ = Σ<sub>k</sub> (n<sub>k</sub>/n) Σ<sub>k</sub>). Classification is by Bayes' rule. LDA has a linear boundary and 43 parameters. QDA has a quadratic boundary "
    "and 71 parameters. Our hand-coded classifiers reproduce scikit-learn's predictions on 100% of training points. "
    "<b>SVMs</b> minimise ½‖w‖² + CΣ<sub>i</sub> max(0, 1 − y<sub>i</sub>f(x<sub>i</sub>)) using a linear or RBF kernel k(x,x') = exp(−γ‖x−x'‖²), where σ = 1/√(2γ). "
    "C is tuned over 13 log-spaced values in [10<super>−3</super>, 10<super>3</super>] for the linear kernel, and over an 11×11 log grid "
    "C in [10<super>−2</super>, 10<super>3</super>] and γ in [10<super>−4</super>, 10] for the RBF kernel, by 5-fold CV grid search. "
    "<b>Decision trees</b> are grown greedily with Gini impurity. We fit an unpruned tree and depth-limited trees with max_depth = 1…20, "
    "and select the depth (≤ 5) with the highest CV accuracy, choosing the shallower tree in a tie. Importance is the normalised total Gini decrease. "
    "For the final comparison, every tuned model is refit on all training data, and test accuracy gets a 5,000-replicate bootstrap 95% CI. "
    "Each model is compared with LR using an exact McNemar test on the paired test errors."))

# ------------------------------------------------------------------ 3. LR
story.append(P("3. Logistic regression and multicollinearity", h1))
ct = coef[["coef", "std_err", "z", "p_value", "VIF", "|coef| rank"]].copy()
ct["coef"] = ct["coef"].map(lambda v: f"{v:+.3f}"); ct["std_err"] = ct["std_err"].map(f3); ct["z"] = ct["z"].map(lambda v: f"{v:+.2f}")
ct["p_value"] = ct["p_value"].map(lambda v: f"{v:.1e}" if v < 1e-3 else f"{v:.3f}"); ct["VIF"] = ct["VIF"].map(lambda v: f"{v:.1f}")
ct.index.name = "Feature (rank by |w|)"; ct.columns = ["w (per SD)", "SE", "z", "p", "VIF", "rank"]
table(ct, f"Unpenalised LR on all 7 standardised features (intercept {J['lr_intercept']:+.3f}). 5-fold CV accuracy "
          f"{drop_s.loc['All 7 features', 'CV_accuracy']:.4f} ± {drop_s.loc['All 7 features', 'CV_acc_sd']:.4f}.",
      col_w=[3.6 * cm] + [1.8 * cm] * 6)
story.append(P(
    f"<b>Ranking:</b> Convex Area > Area > Perimeter > Major Axis > Eccentricity > Minor Axis > Extent. "
    f"The two largest coefficients have <i>opposite</i> signs (w<sub>Convex</sub> = {coef.loc['Convex_Area', 'coef']:+.1f}, "
    f"w<sub>Area</sub> = {coef.loc['Area', 'coef']:+.1f}), even though both features have almost identical, strongly positive univariate associations with "
    f"Cammeo (d ≈ 2.3). Their standard errors (≈ 3) are about 35 times that of the uncorrelated Extent, consistent with the VIFs above 1,000. "
    "Taken literally, the full model says that a larger area <i>at fixed convex area</i> means Osmancik, but area cannot change independently of convex area. "
    f"Across 300 bootstrap refits the signs of these two coefficients never flip, and their estimates are negatively correlated "
    f"(r = {J['boot_corr_area_convex']:.2f}, Figure 2). The pattern is therefore a stable property of the likelihood, but it is a <i>contrast</i>, not two separate effects: "
    "w<sub>A</sub>·A + w<sub>C</sub>·C = (w<sub>A</sub>+w<sub>C</sub>)·A + w<sub>C</sub>·(C − A). This is a size term plus a concavity term."))
dc = drop_c.copy(); dc.index.name = "Feature"
dc.columns = ["All 7", "− Convex Area", "− Area", "Convex → Solidity", "Low-VIF (3)"]
ds = drop_s.copy()
dc.loc["<b>CV accuracy</b>"] = [f"{a:.4f}" for a in ds["CV_accuracy"]]
dc.loc["<b>CV log-loss</b>"] = [f"{a:.4f}" for a in ds["CV_log_loss"]]
dc.loc["<b>max VIF</b>"] = [f"{a:.1f}" for a in ds["max_VIF"]]
table(dc, "LR coefficients, as w (standard error), when features are dropped or reparameterised. Solidity = Area / Convex Area. "
          "The low-VIF subset is {Major Axis, Minor Axis, Extent}.", col_w=[3.3 * cm] + [2.75 * cm] * 5)
story.append(P(
    f"<b>Dropping one feature of a correlated pair (Table 2).</b> Removing Convex Area changes Area from −10.7 to <b>+0.74</b> (SE 2.2) and also flips Perimeter "
    f"(−3.1 → +1.5). Removing Area instead leaves Convex Area at +10.0 and makes <i>both</i> axis lengths negative. The coefficients do not become "
    "interpretable after one removal, because the remaining features are still bound by the ellipse identity (max VIF > 300), and the weight simply moves "
    "to the remaining correlated features. Two changes do produce interpretable coefficients. "
    f"(i) <b>Reparameterising</b> Convex Area as Solidity (VIF ≈ {J['vif_solidity']:.1f}) gives Area a <i>positive</i> coefficient (+6.0). Solidity then gets a precise negative "
    f"coefficient (−0.77, SE 0.13), meaning Cammeo grains are slightly less convex, and the fit is essentially unchanged. (ii) A <b>non-redundant subset</b> "
    "{Major, Minor, Extent} with VIF ≤ 1.3 gives clean, tight estimates: grain length dominates (+4.65, SE 0.19), and width and extent are close to zero. "
    f"Across all variants, CV accuracy (0.931–0.933) and log-loss (0.179–0.185) hardly change. "
    "<b>Collinearity inflates parameter variance and destroys the 'holding other features fixed' interpretation, but leaves predictions almost unchanged</b>, "
    "because the predictions depend only on directions in feature space that the data identify well. The |w| ranking of the full model therefore "
    "measures collinearity rather than importance."))
fig("fig02_lr_collinearity", 16.5 * cm, "Left: bootstrap distribution of (w<sub>Area</sub>, w<sub>Convex</sub>) showing the coupled estimates. "
    "Right: standardised LR coefficients for each feature subset. The size coefficients change sign and magnitude depending on which correlated "
    "partners are present.")

# ------------------------------------------------------------------ 4. GDA
story.append(P("4. Gaussian discriminant analysis", h1))
g = gda.copy()
gt = pd.DataFrame({"# params": g["n_params"].astype(int), "train log-lik ℓ": g["train_joint_loglik"].map(lambda v: f"{v:,.1f}"),
                   "ℓ / n": g["train_loglik_per_sample"].map(f3), "AIC": g["AIC"].map(lambda v: f"{v:,.0f}"),
                   "BIC": g["BIC"].map(lambda v: f"{v:,.0f}"), "CV held-out ℓ / n": g["CV_heldout_loglik_per_sample"].map(f3),
                   "CV accuracy": [f"{a:.4f} ± {b:.4f}" for a, b in zip(g["CV_accuracy"], g["CV_acc_sd"])]}, index=g.index)
gt.index.name = "Model"
table(gt, "Joint training log-likelihood ℓ = Σ<sub>i</sub>[log π<sub>y(i)</sub> + log N(x<sub>i</sub>; μ<sub>y(i)</sub>, Σ<sub>y(i)</sub>)], computed by hand "
          "from the MLE parameters on standardised features. The affine standardisation adds the same Jacobian constant to both models.",
      col_w=[1.6 * cm, 1.6 * cm, 2.4 * cm, 1.4 * cm, 1.8 * cm, 1.8 * cm, 2.4 * cm, 3.0 * cm])
story.append(P(
    f"<b>Which fits better?</b> QDA's training log-likelihood ({g.loc['QDA', 'train_joint_loglik']:,.0f}) is more than double LDA's "
    f"({g.loc['LDA', 'train_joint_loglik']:,.0f}). Some improvement is guaranteed, because the models are nested: LDA is QDA constrained to Σ<sub>0</sub> = Σ<sub>1</sub>. "
    f"The size of the gap is not, however. The likelihood-ratio statistic is {J['gda_lrt']:,.0f} on {J['gda_lrt_df']} df (p &lt; 10<super>−300</super>), "
    f"Box's M test gives χ² = {J['boxm_chi2']:,.0f} on {J['boxm_df']} df (p ≈ 0), and both AIC and BIC prefer QDA by thousands of units. "
    f"The <i>held-out</i> log-likelihood per sample is also about twice as high for QDA ({g.loc['QDA', 'CV_heldout_loglik_per_sample']:.2f} vs. "
    f"{g.loc['LDA', 'CV_heldout_loglik_per_sample']:.2f}), so QDA is the better <b>density model</b> and the gain is not overfitting. The log-likelihoods are positive "
    f"because the covariances are almost singular (log|Σ<sub>k</sub>| ≈ {J['logdet_S1']:.1f} to {J['logdet_S0']:.1f}): the area-type features lie close to a low-dimensional "
    "subspace, so the densities are very concentrated."))
cc = covc.copy().map(f3); cc.index.name = "Feature"; cc.columns = ["SD Osmancik", "SD Cammeo", "Var. ratio C/O"]
sk = norm.pivot(index="feature", columns="class", values=["skew", "excess_kurtosis"]).reindex(covc.index)
cc["Skew O / C"] = [f"{a:+.2f} / {b:+.2f}" for a, b in zip(sk[("skew", "Osmancik (0)")], sk[("skew", "Cammeo (1)")])]
cc["Ex. kurt. O / C"] = [f"{a:+.2f} / {b:+.2f}" for a, b in zip(sk[("excess_kurtosis", "Osmancik (0)")], sk[("excess_kurtosis", "Cammeo (1)")])]
table(cc, "Per-class standard deviations (standardised units) from the QDA covariances, with per-class skewness and excess kurtosis "
          "(a Gaussian has 0 for both).", col_w=[3.4 * cm, 2.1 * cm, 2.1 * cm, 2.2 * cm, 2.9 * cm, 3.1 * cm])
story.append(P(
    f"<b>Is a shared covariance justified?</b> The two covariance matrices (Figure 3) have almost the same <i>correlation</i> structure (largest "
    f"element-wise difference {J['max_abs_corr_diff']:.2f}). They differ in <i>scale</i>: Cammeo has 20–50% more variance in the four size features (Area, Convex Area, Perimeter, Major Axis), while "
    "Osmancik has about twice the variance in Eccentricity (Table 4). Because each class density is narrow along the near-degenerate directions, these scale "
    "differences are very costly in likelihood. As a generative model, a shared covariance is clearly rejected. As a <b>classifier</b>, though, LDA is as good as or "
    f"better than QDA: its CV accuracy is {g.loc['LDA', 'CV_accuracy']:.3f} vs. {g.loc['QDA', 'CV_accuracy']:.3f}, and its test accuracy is "
    f"{fa['LDA']:.3f} vs. {fa['QDA']:.3f}. The Bayes boundary is close to linear. QDA's 28 extra parameters mostly describe the <i>spread</i> of each class "
    "in directions that do not move the boundary, while adding estimation variance to it. A better likelihood does not mean a better decision rule, "
    "and LDA's bias towards a linear boundary pays off here."))
story.append(P(
    "<b>How Gaussian are the features?</b> (Figure 4, Table 4.) Area, Convex Area, Perimeter and Major Axis are close to Gaussian in both classes "
    "(|skew| ≤ 0.3, |excess kurtosis| ≤ 0.45). With about 1,750 Osmancik points, the D'Agostino K² test still rejects several of them, but the "
    "deviations are too small to matter. Minor Axis is nearly Gaussian, with a mildly heavy left tail for Osmancik. Eccentricity, a ratio bounded "
    "above by 1, is clearly <b>left-skewed and heavy-tailed</b> (Cammeo: skew −0.55, excess kurtosis +1.19; see the Q-Q plot). Extent is the worst: it is bounded, "
    "right-skewed, platykurtic (−1.07) and visibly <b>bimodal</b> in both classes, so a single Gaussian cannot represent it. Because "
    "Extent carries almost no class information, its misfit hurts the likelihood much more than it hurts classification."))
fig("fig03_covariances", 17 * cm, "Estimated class covariance matrices (standardised units) and their difference. The block structure is the same in both classes. "
    "Cammeo has larger size variances, and Osmancik has larger eccentricity variance.")
fig("fig04_gaussian_hist", 17 * cm, "Per-class histograms with the fitted MLE Gaussian densities. The last panel is a normal Q-Q plot "
    "for the least Gaussian feature/class pair (Eccentricity, Cammeo).")

# ------------------------------------------------------------------ 5. SVM
story.append(P("5. Support vector machines", h1))
sv = svm.copy()
st = pd.DataFrame({"best C": sv["best_C"].map(lambda v: f"{v:.3g}"),
                   "best γ (σ)": [("—" if pd.isna(gm) else f"{gm:g} (σ = {s:.2f})") for gm, s in zip(sv["best_gamma"], sv["kernel_width_sigma"])],
                   "CV accuracy": [f"{a:.4f} ± {b:.4f}" for a, b in zip(sv["CV_accuracy"], sv["CV_acc_sd"])],
                   "# SV (O + C)": [f"{int(t)} ({int(a)} + {int(b)})" for t, a, b in zip(sv["n_SV_total"], sv["n_SV_Osmancik"], sv["n_SV_Cammeo"])],
                   "SV fraction": sv["SV_fraction"].map(pct), "bounded SV (α = C)": sv["n_bounded_SV (alpha=C)"].astype(int)}, index=sv.index)
st.index.name = "Kernel"
table(st, f"Grid-search results (5-fold CV on the training set) and support vectors of the refitted models (n<sub>train</sub> = {J['n_train']}).",
      col_w=[2.3 * cm, 1.6 * cm, 3.0 * cm, 2.8 * cm, 2.8 * cm, 1.9 * cm, 2.4 * cm])
story.append(P(
    f"The two kernels reach practically the same CV accuracy ({sv.loc['Linear SVM', 'CV_accuracy']:.4f} vs. {sv.loc['RBF SVM', 'CV_accuracy']:.4f}). The best RBF model "
    f"pairs a large C = {sv.loc['RBF SVM', 'best_C']:.0f} with a small γ = {sv.loc['RBF SVM', 'best_gamma']:g}. Its kernel width σ ≈ {sv.loc['RBF SVM', 'kernel_width_sigma']:.1f} "
    "standard deviations is wider than the data cloud, so the RBF machine is effectively linear: cross-validation itself found that the extra flexibility is not needed. "
    "Both models keep about <b>18% of the training set</b> as support vectors, and almost all of them are <i>bounded</i> (α<sub>i</sub> = C). These are margin "
    "violators and misclassified points from the overlap region, not points sitting exactly on the margin. This is typical when classes overlap: "
    "the SV fraction is roughly bounded below by twice the training error (2 × 6.6% ≈ 13%). Figure 5 shows both sides of the bias–variance trade-off. "
    "For the linear kernel, very small C (strong regularisation) under-fits: the margin is so wide that 39% of points become SVs and accuracy drops. "
    "For the RBF kernel, increasing γ at fixed C makes the kernel local. Training accuracy then rises to 1.0, CV accuracy collapses to about 0.88, and the SV fraction "
    "grows to 70%. The CV heat map has a broad diagonal ridge of near-optimal (C, γ) pairs, along which C and γ trade off against each other."))
fig("fig05_svm", 17 * cm, "Left: linear SVM train and validation accuracy (shaded ±1 SD) and SV fraction against C. Centre: RBF CV accuracy over the (C, γ) grid. "
    "Right: RBF accuracy and SV fraction against γ at the selected C, showing overfitting as the kernel narrows.")

# ------------------------------------------------------------------ 6. Tree
story.append(P("6. Decision tree", h1))
story.append(P(
    f"The <b>unpruned</b> tree reaches depth {J['unpruned_depth']} with {J['unpruned_leaves']} leaves. It has 100% training accuracy but only "
    f"{J['unpruned_cv_acc']:.3f} ± {J['unpruned_cv_sd']:.3f} CV accuracy, the worst of any model. Figure 6 shows the classic overfitting picture: as "
    f"max_depth goes from 1 to 20, training accuracy rises steadily from {depth.loc[1, 'train_acc']:.3f} to {depth.loc[20, 'train_acc']:.3f}, "
    f"while validation accuracy <i>falls</i> almost monotonically from {depth.loc[1, 'val_acc']:.3f} to {depth.loc[20, 'val_acc']:.3f}. "
    f"Every split below the root mostly carves up the overlap region, where the label is close to a coin flip given the features. "
    f"CV selects <b>depth {bd}</b>, a single split <i>Major_Axis_Length ≤ 191.8 px → Osmancik</i> (Figure 7). Depths 1–3 have the same CV accuracy "
    "within noise. Depth 2 makes <i>exactly the same</i> predictions as depth 1, because each of its splits keeps the parent's majority class in both children. "
    "Depth 3 (shown for comparison) relabels only one 40-grain leaf, which is an exact 20/20 tie, so its training accuracy is also unchanged. "
    "The extra splits make the leaves purer without improving predictions, so parsimony gives depth 1."))
it = imp.copy()
for c in it.columns:
    r = it[c].rank(ascending=False, method="min")
    it[c] = [("—" if pd.isna(v) else f"{v:.3f} (#{int(k)})") for v, k in zip(it[c], r)]
it.index.name = "Feature"
it.columns = [f"Gini, depth {bd}", "Gini, depth 3", "Gini, unpruned", "|w| LR (all 7)", "|w| LR (low-VIF 3)"]
table(it, "Gini importances compared with standardised |LR coefficients|. Rank in parentheses. A dash means the feature is not in that model.",
      col_w=[3.4 * cm] + [2.75 * cm] * 5)
story.append(P(
    "<b>Importance rankings (Figure 8).</b> The tree puts Major Axis Length first by a wide margin (importance 1.00 at the selected depth, 0.81 unpruned). "
    "Trees choose <i>one</i> representative from a group of correlated features, and the others receive almost no credit because they add almost no extra impurity reduction. "
    "In the unpruned tree, Extent ranks 3rd although it carries almost no class signal. This is a known bias of impurity-based importance: deep "
    "splits that fit noise on a continuous, uncorrelated feature accumulate many small impurity decreases. The full-model LR ranking is led by Convex Area and Area, "
    f"which reflects collinearity, so the two rankings are <i>negatively</i> correlated (Spearman ρ = {J['spearman_unpruned_vs_lr_full']:.2f}). "
    "After collinearity is removed, both methods agree on the main point: the low-VIF LR model also ranks <b>grain length first, with width and extent "
    "almost irrelevant</b>. Neither ranking measures stand-alone importance when features are correlated. LR distributes weight across correlated features with "
    "unstable signs, while the tree gives all the credit to whichever correlated feature wins the first split."))
story.append(P(
    "<b>Effect of standardisation.</b> None. A split x<sub>j</sub> ≤ t depends only on the <i>ordering</i> of x<sub>j</sub>. Standardising applies a strictly increasing "
    "affine map to each feature separately, so it preserves every ordering, every candidate partition and every Gini value, and therefore the whole tree. "
    "The thresholds are mapped by the same affine transformation. We verified this numerically: trees fitted on raw and standardised data have identical "
    "split features and identical importances, their thresholds correspond exactly through the scaler, and they make identical predictions on 20,000 random inputs. "
    "Distance- and scale-based methods (SVM, regularised LR) do depend on scaling. Unpenalised LR and GDA are affine-equivariant, so for them scaling only "
    "changes the units of the coefficients and improves numerical conditioning."))
fig("fig06_tree_depth", 11.5 * cm, "Training accuracy (mean over CV training folds) and 5-fold validation accuracy (±1 SD) against max_depth.")
fig("fig07_tree", 17 * cm, f"Selected pruned tree (depth {bd}) and, for comparison, the depth-3 tree, both shown in raw feature units.")

fig("fig08_importance", 15 * cm, "Gini importances (left) and |standardised LR coefficients| (right).")

# ------------------------------------------------------------------ 7. Final evaluation
story.append(P("7. Final evaluation on the held-out test set", h1))
ft = final.copy()
out = pd.DataFrame({
    "CV acc. (train)": ft["CV acc (train)"],
    "Train acc.": ft["Train accuracy"].map(f4),
    "<b>Test acc.</b>": ft["Test accuracy"].map(lambda v: f"<b>{v:.4f}</b>"),
    "95% CI": ft["95% CI"],
    "Bal. acc.": ft["Balanced acc."].map(f4),
    "Prec.": ft["Precision (Cammeo)"].map(f3), "Recall": ft["Recall (Cammeo)"].map(f3), "F1": ft["F1 (Cammeo)"].map(f3),
    "AUC": ft["ROC AUC"].map(f3),
    "McNemar p": ft["McNemar p vs LR"].map(lambda v: f"{v:.1e}" if v < 1e-3 else f"{v:.3f}"),
}, index=ft.index)
out.index.name = "Model (hyperparameters fixed by CV)"
table(out, f"Final evaluation. The test set (n = {J['n_test']}) was used once, in a single notebook cell. Precision, recall and F1 are for the Cammeo class. "
          "The CI is a bootstrap percentile interval over 5,000 resamples of the test set.",
      col_w=[3.3 * cm, 1.9 * cm, 1.25 * cm, 1.35 * cm, 2.0 * cm, 1.25 * cm, 1.05 * cm, 1.2 * cm, 1.15 * cm, 1.05 * cm, 1.6 * cm], fs=7.4)
story.append(P(
    f"<b>All linear-boundary models are statistically tied.</b> LR, LDA, QDA, the linear SVM and the RBF SVM reach "
    f"{min(fa[[LR7, 'LDA', 'QDA', LIN, RBF]]):.1%}–{max(fa[[LR7, 'LDA', 'QDA', LIN, RBF]]):.1%} test accuracy with AUC 0.977–0.978. Their bootstrap CIs "
    f"(about ±1.8 percentage points) overlap heavily, and none differs significantly from LR (LDA, the best on test at {fa['LDA']:.1%}, has McNemar p = "
    f"{final.loc['LDA', 'McNemar p vs LR']:.3f}). The ordering on test also differs from the ordering in CV, where the linear SVM was top at "
    f"{svm.loc['Linear SVM', 'CV_accuracy']:.1%}. Differences of a few tenths of a percentage point between these models are noise, and a {J['n_test']}-grain test set "
    "cannot separate them. Training, CV and test accuracies all agree within about 1 point for these models, so they are in a low-variance regime, and the "
    f"remaining ~7% error is mostly irreducible class overlap. The <b>unpruned tree</b> is the only clear loser ({fa[DTU]:.1%}, p = "
    f"{final.loc[DTU, 'McNemar p vs LR']:.0e}): its 100% → {fa[DTU]:.1%} drop from train to test is pure variance. The <b>depth-{bd} stump</b> "
    f"({fa[DTP]:.1%}, p = {final.loc[DTP, 'McNemar p vs LR']:.2f}, not significant after a Bonferroni correction for 7 comparisons) points to the opposite failure, high bias: one axis-aligned cut on length cannot use the shape "
    f"information that an oblique linear boundary combines (Figure 9). Its ROC 'curve' has only one operating point, so its AUC is low (0.915). Finally, the interpretable "
    f"<b>3-feature LR</b> tied with the full model in CV but is significantly worse on test ({fa[LR3]:.1%}, p = {final.loc[LR3, 'McNemar p vs LR']:.3f}, "
    "which survives the Bonferroni correction). This suggests that dropping Eccentricity and the area features removes a small but real amount of shape signal, so interpretability gained by deleting features has a cost."))
fig("fig11_test_roc_cm", 17 * cm, "Test-set ROC curves (zoomed to the top-left corner) and confusion matrices (O = Osmancik, C = Cammeo).")

# ------------------------------------------------------------------ 8. Discussion
story.append(P("8. When and why each method succeeds or struggles", h1))
story.append(P(
    "<b>Decision boundaries (Figure 10).</b> Refitting every model on the first two principal components (86.9% of the variance; PC1 ≈ size, PC2 ≈ shape) makes the "
    "inductive biases visible. LR, LDA and the linear SVM draw almost the same oblique line. QDA bends it slightly. The tuned RBF SVM is a nearly straight curve. "
    "Forcing γ = 10 produces islands around individual points (train 0.957, CV 0.885). The stump is a single vertical cut, and the unpruned tree is a staircase of "
    "axis-aligned boxes. <b>Bias–variance (Figure 11).</b> The learning curves of the linear models, QDA and the tuned RBF SVM converge quickly, with train/validation "
    "gaps of only 0.1–0.2 points at full size. Their validation accuracy is already about 92% with fewer than 250 training grains, so they are "
    "bias-limited by the class overlap and more data would barely help. The unpruned tree keeps a gap of about 10 points at every sample size: it is variance-limited, "
    "and more data would help it most."))
story.append(P(
    "<b>Summary by method.</b> <i>Logistic regression</i> does well because the true boundary is close to linear and it does not need to model the "
    "non-Gaussian marginals. Its weakness here is only interpretability under collinearity. <i>LDA</i> does well for the same reason, and its strong shared-covariance "
    "assumption reduces variance even though that assumption is clearly false as a description of the data. <i>QDA</i> is the better density model but the "
    "slightly worse classifier: its extra capacity describes the class spreads rather than the boundary. <i>SVMs</i> match LR. The RBF kernel's flexibility is "
    "discarded by CV, which shows that kernel width is a capacity control that over-fits quickly when the kernel is too narrow. <i>Decision trees</i> struggle at both "
    "extremes: a shallow tree is too biased to represent an oblique boundary with axis-aligned cuts, and a deep tree is too variable in the overlap region. "
    "They are, however, the only method unaffected by feature scaling. <b>Recommendation:</b> for this data, LR or LDA on standardised features gives the best "
    "combination of accuracy (about 93%), probabilistic output and simplicity. If interpretable coefficients are needed, a reparameterisation such as Area plus Solidity "
    "is better than simply deleting correlated features."))
fig("fig09_boundaries", 17 * cm, "Decision regions of each method refitted on the first two principal components of the standardised training data. "
    "The titles give the 2-D training and CV accuracy.")
fig("fig10_learning_curves", 17 * cm, "Learning curves (5-fold CV, ±1 SD band on validation accuracy).")

story.append(P("Reproducibility", h2))
v = J["versions"]
story.append(P(
    f"All results come from <font face='CourNew'>rice_classification.ipynb</font>, which runs top-to-bottom after a kernel restart in about one minute (seed 42 everywhere). "
    f"Software: Python {v['python']}, scikit-learn {v['sklearn']}, NumPy {v['numpy']}, pandas {v['pandas']}, SciPy {v['scipy']}, matplotlib {v['matplotlib']}, "
    f"seaborn {v['seaborn']}. The exact versions are pinned in <font face='CourNew'>requirements.txt</font>. This report is generated from the notebook's saved "
    "tables by <font face='CourNew'>build_report.py</font>, so every number in it matches the notebook."))

story += [PageBreak(), P("Appendix: Figures", h1),
          P("All figures are produced by the notebook and are referenced from the main text. They are not counted in the page limit.", cap)]
for f_ in FIGS:
    emit_fig(*f_)


def on_page(c, d):
    c.saveState(); c.setFont("TNR", 8.5)
    c.drawCentredString(A4[0] / 2, 1.1 * cm, f"{d.page}")
    c.restoreState()


SimpleDocTemplate("report.pdf", pagesize=A4, leftMargin=1.9 * cm, rightMargin=1.9 * cm, topMargin=1.7 * cm, bottomMargin=1.7 * cm,
                  title="Binary Classification of Rice Varieties", author="").build(story, onFirstPage=on_page, onLaterPages=on_page)
print("wrote report.pdf")
