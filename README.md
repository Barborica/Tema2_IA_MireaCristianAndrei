# Ridge vs. Lasso – studiu comparativ privind reducerea overfitting-ului

Cod sursă pentru Tema 2 la disciplina *Învățarea automată* (ACIEE, UGAL Galați).

## Set de date
**Medical Cost Personal Datasets** – Kaggle: https://www.kaggle.com/datasets/mirichoi0218/insurance
Fișierul `insurance.csv` (1338 înregistrări, 7 coloane) este inclus în repository.

## Rulare
```bash
python -m venv .venv
.venv\Scripts\activate        # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
python ridge_vs_lasso.py
```
Durata: câteva minute (cea mai lentă parte este Lasso pentru gradul 5 și testul de stabilitate).

## Ce face scriptul
1. One-hot encoding (`drop_first`), împărțire 80/20 (`random_state=42`).
2. Model de bază comun: `PolynomialFeatures(degree=4)` → `StandardScaler` → estimator.
3. Estimatori comparați: `LinearRegression` (OLS), `Ridge` (L2), `Lasso` (L1).
4. Alegerea lui α: căutare pe grilă cu 10-fold CV (Ridge: 50 valori în [1e-2, 1e5]; Lasso: 41 valori în [1, 1e4], calculate cu `lasso_path`).
5. Evaluare pe test: MAE, MSE, RMSE, R², gap train–test.
6. Analize: grad polinom 1–5, curbe de validare, traiectorii coeficienți, curbe de învățare, stabilitate pe 20 de împărțiri aleatoare.

## Ieșiri
| Fișier | Conținut |
|---|---|
| `results/metrics.csv` | metrici train/test pentru OLS grad 1, OLS, Ridge, Lasso |
| `results/cv_results.csv`, `cv_curve_*.csv` | RMSE de validare încrucișată pe grila lui α |
| `results/degree_sweep.csv` | RMSE pentru gradele 1–5 |
| `results/learning_curves.csv` | curbele de învățare |
| `results/stability.csv` | medie și deviație standard pe 20 de împărțiri |
| `results/lasso_selected_features.csv` | atributele păstrate de Lasso (vs. coeficienții Ridge) |
| `results/lasso_selection_frequency.csv` | frecvența de selecție a fiecărui atribut |
| `results/figures/fig1–fig7*.png` | figurile din lucrare |

## Rezultate principale (set de test)
| Model | α | RMSE train | RMSE test | R² test | Coef. nenuli |
|---|---|---|---|---|---|
| OLS grad 1 | – | 6106 | 5796 | 0.784 | 8 |
| OLS grad 4 | – | 4237 | 6177 | 0.754 | 378 |
| Ridge grad 4 | 71.97 | 4697 | 4711 | 0.857 | 377 |
| Lasso grad 4 | 63.10 | 4791 | 4587 | 0.864 | 57 |

Configurație testată: Python 3.12, scikit-learn 1.9.1, pandas 3.0.6, matplotlib 3.11.2.
