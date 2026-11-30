"""
Studiu de caz comparativ: Ridge (L2) vs. Lasso (L1) pentru reducerea overfitting-ului
Set de date: Medical Cost Personal Datasets (Kaggle, mirichoi0218/insurance)

Rulare:  python ridge_vs_lasso.py
Ieșiri:  results/*.csv (tabele) și results/figures/*.png (figuri)

Ideea experimentului:
  1. Model de bază comun pentru toate variantele: regresie liniară pe caracteristici
     polinomiale de grad DEGREE (PolynomialFeatures -> StandardScaler -> estimator).
     Expansiunea polinomială crește intenționat complexitatea (494 de coeficienți
     pentru gradul 4), astfel încât OLS să intre în overfitting.
  2. Se compară trei estimatori pe ACELAȘI pipeline: OLS (fără regularizare),
     Ridge (penalizare L2) și Lasso (penalizare L1).
  3. Hiperparametrul alpha se alege prin căutare pe grilă cu 10-fold CV pe setul de
     antrenare; setul de test (20%) este folosit o singură dată, la final.
"""

import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import (Lasso, LassoCV, LinearRegression, Ridge, RidgeCV,
                                  lasso_path)
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (KFold, ShuffleSplit,
                                     learning_curve, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

warnings.filterwarnings("ignore", category=ConvergenceWarning)

# ----------------------------------------------------------------------------
# Configurație (tot ce e necesar pentru reproductibilitate)
# ----------------------------------------------------------------------------
DATA_PATH = Path(__file__).parent / "insurance.csv"
OUT_DIR = Path(__file__).parent / "results"
FIG_DIR = OUT_DIR / "figures"
RANDOM_STATE = 42
TEST_SIZE = 0.20
DEGREE = 4                                  # gradul expansiunii polinomiale (model complex)
CV_FOLDS = 10
RIDGE_ALPHAS = np.logspace(-2, 5, 50)       # 0.01 ... 100000
LASSO_ALPHAS = np.logspace(0, 4, 41)        # 1 ... 10000 (y este în USD)
LASSO_MAX_ITER = 100_000
LASSO_TOL = 1e-3
N_STABILITY_SPLITS = 20
# grilă mai rară (fără valorile foarte mici, lente la convergență) pentru LassoCV din
# analizele repetate (grad 1-5 și stabilitate); alpha optim de la pasul 2 este în interiorul ei
LASSO_ALPHAS_FAST = np.logspace(1, 4, 16)

FIG_DIR.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "savefig.dpi": 200, "font.size": 10,
                     "axes.grid": True, "grid.alpha": 0.3})
COLORS = {"OLS": "#7f7f7f", "Ridge": "#1f77b4", "Lasso": "#d62728"}


def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    return {"MAE": mean_absolute_error(y_true, y_pred), "MSE": mse,
            "RMSE": np.sqrt(mse), "R2": r2_score(y_true, y_pred)}


def make_pipeline(estimator, degree=DEGREE):
    """Modelul de bază comun: aceleași transformări, doar estimatorul diferă."""
    return Pipeline([
        ("poly", PolynomialFeatures(degree=degree, include_bias=False)),
        ("scaler", StandardScaler()),     # obligatoriu: penalizarea depinde de scara coeficienților
        ("model", estimator),
    ])


def lasso(alpha=1.0):
    return Lasso(alpha=alpha, max_iter=LASSO_MAX_ITER, tol=LASSO_TOL)


# ----------------------------------------------------------------------------
# 1. Încărcare și preprocesare
# ----------------------------------------------------------------------------
df = pd.read_csv(DATA_PATH)
print(f"Set de date: {df.shape[0]} înregistrări, {df.shape[1]} coloane")
print("Valori lipsă pe coloane:\n", df.isna().sum().to_string())
print("Duplicate:", df.duplicated().sum())

# One-hot encoding pentru variabilele nominale (drop_first evită coliniaritatea perfectă)
X = pd.get_dummies(df.drop(columns="charges"), drop_first=True).astype(float)
y = df["charges"].to_numpy()
print("Atribute după codificare:", list(X.columns))

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)
print(f"Antrenare: {len(X_train)}  Test: {len(X_test)}")

n_poly = PolynomialFeatures(DEGREE, include_bias=False).fit(X_train).n_output_features_
print(f"Număr de caracteristici după expansiunea polinomială (grad {DEGREE}): {n_poly}")

# Statistici descriptive (tabel pentru secțiunea 'Descrierea setului de date')
df.describe(include="all").T.to_csv(OUT_DIR / "descriptive_stats.csv")

# ----------------------------------------------------------------------------
# Figura 1: distribuția variabilei țintă
# ----------------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
ax[0].hist(df["charges"], bins=40, color="#1f77b4", edgecolor="white")
ax[0].set(title="Distribuția costurilor (charges)", xlabel="charges [USD]", ylabel="Frecvență")
for flag, c in [("no", "#2ca02c"), ("yes", "#d62728")]:
    sub = df[df.smoker == flag]
    ax[1].scatter(sub.age, sub.charges, s=8, alpha=0.6, c=c, label=f"smoker = {flag}")
ax[1].set(title="charges în funcție de vârstă și statutul de fumător",
          xlabel="age [ani]", ylabel="charges [USD]")
ax[1].legend()
fig.tight_layout(); fig.savefig(FIG_DIR / "fig1_date.png"); plt.close(fig)

# ----------------------------------------------------------------------------
# 2. Selecția hiperparametrilor: căutare pe grilă, 10-fold CV, criteriu = RMSE de validare
# ----------------------------------------------------------------------------
cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)


def cv_curve(kind, alphas):
    """Validare încrucișată 10-fold pentru toată grila de alpha.

    Pentru fiecare fold, transformările (polinom + standardizare) se ajustează DOAR
    pe partea de antrenare a fold-ului (fără scurgere de informație). Pentru Lasso
    se folosește lasso_path (coordinate descent cu warm start de la alpha mare la
    alpha mic), mult mai rapid decât reantrenarea independentă pentru fiecare alpha.
    Returnează RMSE de antrenare și de validare, matrice (n_folds x n_alphas).
    """
    alphas_desc = np.sort(alphas)[::-1]
    tr_err = np.zeros((CV_FOLDS, len(alphas)))
    va_err = np.zeros((CV_FOLDS, len(alphas)))
    Xv, yv = X_train.to_numpy(), y_train
    for f, (i_tr, i_va) in enumerate(cv.split(Xv)):
        prep = Pipeline(make_pipeline(None).steps[:2]).fit(Xv[i_tr])
        A, B = prep.transform(Xv[i_tr]), prep.transform(Xv[i_va])
        y_mean = yv[i_tr].mean()
        if kind == "ridge":
            coefs = np.array([Ridge(alpha=a, fit_intercept=False).fit(A, yv[i_tr] - y_mean).coef_
                              for a in alphas_desc])
        else:
            _, coefs, _ = lasso_path(A, yv[i_tr] - y_mean, alphas=alphas_desc,
                                     max_iter=LASSO_MAX_ITER, tol=LASSO_TOL)
            coefs = coefs.T
        for k, c in enumerate(coefs):
            tr_err[f, k] = rmse(yv[i_tr], A @ c + y_mean)
            va_err[f, k] = rmse(yv[i_va], B @ c + y_mean)
    order = np.argsort(alphas_desc)          # readucem la ordinea crescătoare a lui alpha
    return np.sort(alphas), tr_err[:, order], va_err[:, order]


cv_res = {}
for kind, grid in [("ridge", RIDGE_ALPHAS), ("lasso", LASSO_ALPHAS)]:
    a, tr_e, va_e = cv_curve(kind, grid)
    cv_res[kind] = {"alphas": a, "tr": tr_e, "va": va_e}
    pd.DataFrame({"alpha": a, "RMSE_train_mean": tr_e.mean(0), "RMSE_val_mean": va_e.mean(0),
                  "RMSE_val_std": va_e.std(0)}).to_csv(OUT_DIR / f"cv_curve_{kind}.csv", index=False)

best_ridge_alpha = float(cv_res["ridge"]["alphas"][cv_res["ridge"]["va"].mean(0).argmin()])
best_lasso_alpha = float(cv_res["lasso"]["alphas"][cv_res["lasso"]["va"].mean(0).argmin()])
ridge_best_cv = cv_res["ridge"]["va"].mean(0).min()
lasso_best_cv = cv_res["lasso"]["va"].mean(0).min()
print(f"alpha optim Ridge = {best_ridge_alpha:.4g}  (CV RMSE = {ridge_best_cv:.1f})")
print(f"alpha optim Lasso = {best_lasso_alpha:.4g}  (CV RMSE = {lasso_best_cv:.1f})")

ols_pipe = make_pipeline(LinearRegression()).fit(X_train, y_train)
ridge_best = make_pipeline(Ridge(alpha=best_ridge_alpha)).fit(X_train, y_train)
lasso_best = make_pipeline(lasso(best_lasso_alpha)).fit(X_train, y_train)

# CV RMSE și pentru OLS (aceleași fold-uri), pentru comparație corectă
from sklearn.model_selection import cross_val_score
ols_cv_rmse = -cross_val_score(make_pipeline(LinearRegression()), X_train, y_train,
                               cv=cv, scoring="neg_root_mean_squared_error").mean()

models = {"OLS": ols_pipe, "Ridge": ridge_best, "Lasso": lasso_best}

# Linie de referință: regresie liniară simplă pe atributele originale (grad 1)
baseline = make_pipeline(LinearRegression(), degree=1).fit(X_train, y_train)

# ----------------------------------------------------------------------------
# 3. Evaluare: metrici pe antrenare și test
# ----------------------------------------------------------------------------
rows = []
for name, m in [("OLS grad 1 (referință)", baseline), *models.items()]:
    tr = metrics(y_train, m.predict(X_train))
    te = metrics(y_test, m.predict(X_test))
    coef = m.named_steps["model"].coef_
    rows.append({
        "Model": name,
        "alpha": {"Ridge": best_ridge_alpha, "Lasso": best_lasso_alpha}.get(name, 0.0),
        "MAE_train": tr["MAE"], "MAE_test": te["MAE"],
        "MSE_train": tr["MSE"], "MSE_test": te["MSE"],
        "RMSE_train": tr["RMSE"], "RMSE_test": te["RMSE"],
        "R2_train": tr["R2"], "R2_test": te["R2"],
        "Gap_RMSE(test-train)": te["RMSE"] - tr["RMSE"],
        "coef_nenuli": int(np.sum(np.abs(coef) > 1e-8)),
        "coef_total": coef.size,
        "norma_L2_coef": float(np.linalg.norm(coef)),
    })
results = pd.DataFrame(rows)
results.to_csv(OUT_DIR / "metrics.csv", index=False)
pd.set_option("display.width", 200)
print(results.round(3).to_string(index=False))

pd.DataFrame({"Model": ["OLS", "Ridge", "Lasso"],
              "CV_RMSE_10fold": [ols_cv_rmse, ridge_best_cv, lasso_best_cv],
              "alpha": [0, best_ridge_alpha, best_lasso_alpha]}
             ).to_csv(OUT_DIR / "cv_results.csv", index=False)

# Atributele păstrate de Lasso (cele mai mari coeficienți în valoare absolută)
feat_names = models["Lasso"].named_steps["poly"].get_feature_names_out(X.columns)
lasso_coef = pd.Series(models["Lasso"].named_steps["model"].coef_, index=feat_names)
ridge_coef = pd.Series(models["Ridge"].named_steps["model"].coef_, index=feat_names)
top = lasso_coef[lasso_coef.abs() > 1e-8].sort_values(key=np.abs, ascending=False)
pd.DataFrame({"Lasso": top, "Ridge": ridge_coef[top.index]}).to_csv(OUT_DIR / "lasso_selected_features.csv")
print("\nAtribute selectate de Lasso (top 15):\n", top.head(15).round(1).to_string())

# ----------------------------------------------------------------------------
# Figura 2: efectul complexității (gradul polinomului) asupra overfitting-ului
# ----------------------------------------------------------------------------
degrees = [1, 2, 3, 4, 5]
sweep = {k: {"train": [], "test": []} for k in models}
inner = KFold(5, shuffle=True, random_state=RANDOM_STATE)
for d in degrees:
    est = {"OLS": LinearRegression(),
           "Ridge": RidgeCV(alphas=RIDGE_ALPHAS),
           "Lasso": LassoCV(alphas=LASSO_ALPHAS_FAST, cv=inner, max_iter=LASSO_MAX_ITER,
                            tol=LASSO_TOL, n_jobs=-1)}
    for name, e in est.items():
        p = make_pipeline(e, degree=d).fit(X_train, y_train)
        sweep[name]["train"].append(rmse(y_train, p.predict(X_train)))
        sweep[name]["test"].append(rmse(y_test, p.predict(X_test)))
    print(f"grad {d}: " + "  ".join(f"{n} test={sweep[n]['test'][-1]:.0f}" for n in sweep))
pd.DataFrame({f"{n}_{s}": sweep[n][s] for n in sweep for s in ("train", "test")},
             index=pd.Index(degrees, name="grad")).to_csv(OUT_DIR / "degree_sweep.csv")

fig, ax = plt.subplots(figsize=(7, 4))
for name in sweep:
    ax.plot(degrees, sweep[name]["test"], "-o", c=COLORS[name], label=f"{name} – test")
    ax.plot(degrees, sweep[name]["train"], "--", c=COLORS[name], alpha=0.7, label=f"{name} – antrenare")
ax.set(xlabel="Gradul polinomului", ylabel="RMSE [USD]", xticks=degrees,
       title="RMSE pe antrenare și test în funcție de complexitatea modelului")
ax.set_ylim(3000, 9000)
for d, v in zip(degrees, sweep["OLS"]["test"]):        # valorile OLS care ies din grafic
    if v > 9000:
        ax.annotate(f"OLS test = {v:.0f} ↑", (d, 8850), ha="center", fontsize=8, color=COLORS["OLS"])
ax.legend(ncol=2, fontsize=8, loc="upper left")
fig.tight_layout(); fig.savefig(FIG_DIR / "fig2_grad_polinom.png"); plt.close(fig)

# ----------------------------------------------------------------------------
# Figura 3: curbe de validare (RMSE antrenare vs. validare în funcție de alpha)
# ----------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
for ax, kind, name, best in [(axes[0], "ridge", "Ridge", best_ridge_alpha),
                             (axes[1], "lasso", "Lasso", best_lasso_alpha)]:
    r = cv_res[kind]
    alphas = r["alphas"]
    tr_m, va_m, va_s = r["tr"].mean(0), r["va"].mean(0), r["va"].std(0)
    ax.semilogx(alphas, tr_m, "--", c=COLORS[name], label="antrenare (medie 10 fold-uri)")
    ax.semilogx(alphas, va_m, "-", c=COLORS[name], label="validare (medie 10 fold-uri)")
    ax.fill_between(alphas, va_m - va_s, va_m + va_s, color=COLORS[name], alpha=0.15, label="validare ± 1 σ")
    ax.axvline(best, c="k", ls=":", label=f"alpha optim = {best:.3g}")
    ax.set(xscale="log", xlabel="alpha (scară logaritmică)", title=f"{name}: curba de validare")
    ax.legend(fontsize=8)
axes[0].set_ylabel("RMSE [USD]")
fig.tight_layout(); fig.savefig(FIG_DIR / "fig3_curbe_validare.png"); plt.close(fig)

# ----------------------------------------------------------------------------
# Figura 4: traiectoriile coeficienților și numărul de coeficienți nenuli
# ----------------------------------------------------------------------------
Xtr_t = Pipeline(make_pipeline(None).steps[:2]).fit_transform(X_train)
path_alphas_r = np.logspace(-2, 6, 40)
path_alphas_l = np.logspace(0, 4.3, 40)
coefs_r = np.array([Ridge(alpha=a).fit(Xtr_t, y_train).coef_ for a in path_alphas_r])
coefs_l, nnz_l = [], []
for a in path_alphas_l:
    c = lasso(a).fit(Xtr_t, y_train).coef_
    coefs_l.append(c); nnz_l.append(int(np.sum(np.abs(c) > 1e-8)))
coefs_l = np.array(coefs_l)
# urmărim cele 8 atribute cu cei mai mari coeficienți Lasso la alpha optim
idx_top = np.argsort(-np.abs(models["Lasso"].named_steps["model"].coef_))[:8]

fig, axes = plt.subplots(1, 3, figsize=(14, 3.9))
for i in idx_top:
    axes[0].semilogx(path_alphas_r, coefs_r[:, i], label=feat_names[i])
    axes[1].semilogx(path_alphas_l, coefs_l[:, i], label=feat_names[i])
axes[0].axvline(best_ridge_alpha, c="k", ls=":"); axes[1].axvline(best_lasso_alpha, c="k", ls=":")
axes[0].set(title="Ridge: traiectoria coeficienților", xlabel="alpha", ylabel="coeficient (date standardizate)")
axes[1].set(title="Lasso: traiectoria coeficienților", xlabel="alpha")
axes[1].legend(fontsize=7, loc="upper right")
nnz_r = [int(np.sum(np.abs(c) > 1e-8)) for c in coefs_r]
axes[2].semilogx(path_alphas_r, nnz_r, c=COLORS["Ridge"], label="Ridge")
axes[2].semilogx(path_alphas_l, nnz_l, c=COLORS["Lasso"], label="Lasso")
axes[2].set(title="Număr de coeficienți nenuli", xlabel="alpha", ylabel=f"din {n_poly}")
axes[2].legend()
fig.tight_layout(); fig.savefig(FIG_DIR / "fig4_coeficienti.png"); plt.close(fig)

# ----------------------------------------------------------------------------
# Figura 5: curbe de învățare (efectul volumului de date)
# ----------------------------------------------------------------------------
sizes = np.linspace(0.15, 1.0, 8)
fig, axes = plt.subplots(1, 3, figsize=(14, 3.8), sharey=True)
lc_rows = []
for ax, (name, m) in zip(axes, models.items()):
    est = clone(m)
    n, tr, va = learning_curve(est, X_train, y_train, train_sizes=sizes, cv=cv,
                               scoring="neg_root_mean_squared_error", n_jobs=-1)
    tr, va = -tr, -va
    ax.plot(n, tr.mean(1), "--o", c=COLORS[name], ms=4, label="antrenare")
    ax.plot(n, va.mean(1), "-o", c=COLORS[name], ms=4, label="validare")
    ax.fill_between(n, va.mean(1) - va.std(1), va.mean(1) + va.std(1), color=COLORS[name], alpha=0.15)
    ax.set(title=f"{name}: curba de învățare", xlabel="nr. exemple de antrenare")
    ax.legend()
    for k, nn in enumerate(n):
        lc_rows.append({"Model": name, "n": nn, "train": tr[k].mean(), "val": va[k].mean(), "val_std": va[k].std()})
axes[0].set_ylabel("RMSE [USD]")
axes[0].set_ylim(3000, 15000)
pd.DataFrame(lc_rows).to_csv(OUT_DIR / "learning_curves.csv", index=False)
fig.tight_layout(); fig.savefig(FIG_DIR / "fig5_curbe_invatare.png"); plt.close(fig)

# ----------------------------------------------------------------------------
# Figura 6: valori prezise vs. reale (set de test)
# ----------------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), sharex=True, sharey=True)
lim = [0, max(y_test.max(), 65000)]
for ax, (name, m) in zip(axes, models.items()):
    p = m.predict(X_test)
    ax.scatter(y_test, p, s=9, alpha=0.6, c=COLORS[name])
    ax.plot(lim, lim, "k--", lw=1)
    ax.set(title=f"{name} (R² test = {r2_score(y_test, p):.3f})", xlabel="valoare reală [USD]")
axes[0].set_ylabel("valoare prezisă [USD]")
axes[0].set_ylim(-15000, 75000)
fig.tight_layout(); fig.savefig(FIG_DIR / "fig6_prezis_vs_real.png"); plt.close(fig)

# ----------------------------------------------------------------------------
# 4. Stabilitate: N împărțiri aleatoare 80/20, alpha re-ales la fiecare împărțire
#    (RidgeCV / LassoCV pe partea de antrenare, ca să nu existe scurgere de informație)
# ----------------------------------------------------------------------------
ss = ShuffleSplit(n_splits=N_STABILITY_SPLITS, test_size=TEST_SIZE, random_state=7)
stab = {k: {"rmse": [], "r2": [], "gap": []} for k in models}
lasso_sel = np.zeros(n_poly)
for tr_idx, te_idx in ss.split(X):
    Xa, Xb, ya, yb = X.iloc[tr_idx], X.iloc[te_idx], y[tr_idx], y[te_idx]
    est = {"OLS": LinearRegression(),
           "Ridge": RidgeCV(alphas=RIDGE_ALPHAS),
           "Lasso": LassoCV(alphas=LASSO_ALPHAS_FAST, cv=inner, max_iter=LASSO_MAX_ITER,
                            tol=LASSO_TOL, n_jobs=-1)}
    for name, e in est.items():
        p = make_pipeline(e).fit(Xa, ya)
        r_te, r_tr = rmse(yb, p.predict(Xb)), rmse(ya, p.predict(Xa))
        stab[name]["rmse"].append(r_te); stab[name]["gap"].append(r_te - r_tr)
        stab[name]["r2"].append(r2_score(yb, p.predict(Xb)))
        if name == "Lasso":
            lasso_sel += (np.abs(p.named_steps["model"].coef_) > 1e-8)

stab_tab = pd.DataFrame([{
    "Model": n,
    "RMSE_test_medie": np.mean(v["rmse"]), "RMSE_test_std": np.std(v["rmse"]),
    "R2_test_medie": np.mean(v["r2"]), "R2_test_std": np.std(v["r2"]),
    "R2_test_min": np.min(v["r2"]),
    "Gap_medie": np.mean(v["gap"]), "Gap_std": np.std(v["gap"]),
} for n, v in stab.items()])
stab_tab.to_csv(OUT_DIR / "stability.csv", index=False)
print("\nStabilitate:\n", stab_tab.round(3).to_string(index=False))

sel_freq = pd.Series(lasso_sel / N_STABILITY_SPLITS, index=feat_names)
sel_freq.sort_values(ascending=False).to_csv(OUT_DIR / "lasso_selection_frequency.csv")
print(f"Atribute selectate de Lasso în 100% din împărțiri: {(sel_freq == 1).sum()}; "
      f"în cel puțin o împărțire: {(sel_freq > 0).sum()}")

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
bp = axes[0].boxplot([stab[n]["rmse"] for n in stab], tick_labels=list(stab), patch_artist=True)
for patch, n in zip(bp["boxes"], stab):
    patch.set_facecolor(COLORS[n]); patch.set_alpha(0.5)
axes[0].set(title=f"RMSE pe test – {N_STABILITY_SPLITS} împărțiri aleatoare 80/20", ylabel="RMSE [USD]")
freq_sorted = np.sort(sel_freq.values)[::-1]
freq_sorted = freq_sorted[freq_sorted > 0]
axes[1].bar(range(len(freq_sorted)), freq_sorted, color=COLORS["Lasso"], alpha=0.7)
axes[1].set(title="Lasso: frecvența de selecție a atributelor", xlabel="atribute (sortate)",
            ylabel="fracția împărțirilor în care coef ≠ 0")
fig.tight_layout(); fig.savefig(FIG_DIR / "fig7_stabilitate.png"); plt.close(fig)

print("\nGata. Rezultate în", OUT_DIR.resolve())
