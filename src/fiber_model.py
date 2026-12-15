"""Regression: predict fiber (g/100 g) from other CNF nutrients.

Purpose: 113 in-scope CNF foods have no fiber value and were dropped at the midterm.
If fiber can be predicted well from nutrients that are almost always reported, those
foods can be shown with an estimated (clearly labelled) fiber value.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent  # project folder; this file is in src/
RAW = ROOT / "data" / "cnf_fcen_all-files-data_2026"
SEED = 830
FEATURES = {203: "protein_g", 204: "fat_g", 205: "carbohydrate_g", 208: "energy_kcal", 255: "water_g"}
GROUPS = {9: "Fruit", 11: "Vegetable", 16: "Legume"}


def load_table():
    """One row per in-scope CNF food with the five predictors and fiber (may be NaN)."""
    foods = pd.read_csv(RAW / "Food_Name.csv", encoding="utf-8-sig")
    foods = foods[foods.CNF_Food_Group_Code.isin(GROUPS)]
    amounts = pd.read_csv(RAW / "Nutrient_Amount.csv", encoding="utf-8-sig",
                          usecols=["Food_Code", "Nutrient_Code", "Nutrient_Amount"])
    wide = (amounts[amounts.Nutrient_Code.isin(list(FEATURES) + [291])]
            .pivot_table(index="Food_Code", columns="Nutrient_Code", values="Nutrient_Amount")
            .rename(columns={**FEATURES, 291: "fiber_g"}))
    out = foods[["Food_Code", "Food_Description_EN", "CNF_Food_Group_Code"]].merge(
        wide, left_on="Food_Code", right_index=True, how="left")
    out["category"] = out.CNF_Food_Group_Code.map(GROUPS)
    return out


def models():
    return {
        "Baseline: mean fiber": DummyRegressor(),
        "Linear regression": LinearRegression(),
        "Ridge (alpha by CV)": make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13))),
        "Random forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=SEED),
    }


def run():
    table = load_table()
    cols = list(FEATURES.values())
    known = table.dropna(subset=cols + ["fiber_g"])
    X, y = known[cols].to_numpy(), known["fiber_g"].to_numpy()
    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
    rows, preds = [], {}
    for name, model in models().items():
        p = cross_val_predict(model, X, y, cv=cv)
        preds[name] = p
        rows.append({"model": name, "cv_rmse": mean_squared_error(y, p) ** 0.5,
                     "cv_mae": mean_absolute_error(y, p), "cv_r2": r2_score(y, p)})
    results = pd.DataFrame(rows)
    best = results.loc[results.cv_rmse.idxmin(), "model"]

    cv_table = known[["Food_Code", "Food_Description_EN", "category", "fiber_g"]].copy()
    cv_table["predicted_fiber_g"] = np.clip(preds[best], 0, None)
    cv_table["error_g"] = cv_table.predicted_fiber_g - cv_table.fiber_g

    final = models()[best].fit(X, y)
    missing = table[table.fiber_g.isna()].dropna(subset=cols).copy()
    missing["predicted_fiber_g"] = np.clip(final.predict(missing[cols].to_numpy()), 0, None).round(1)
    lin = LinearRegression().fit(X, y)
    coefs = pd.DataFrame({"feature": cols + ["intercept"], "coefficient": list(lin.coef_) + [lin.intercept_]})
    return results, best, cv_table, missing, coefs, len(known)


if __name__ == "__main__":
    results, best, cv_table, missing, coefs, n = run()
    print("foods used:", n); print(results.round(3).to_string(index=False)); print("best:", best)
    print(coefs.round(3).to_string(index=False))
    print(cv_table.reindex(cv_table.error_g.abs().sort_values(ascending=False).index).head(10).round(1).to_string(index=False))
    print(len(missing)); print(missing[["Food_Description_EN", "predicted_fiber_g"]].sort_values("predicted_fiber_g", ascending=False).head(10).to_string(index=False))
    out = ROOT / "data"
    results.assign(best_model=best, n_foods=n).to_csv(out / "fiber_model_results.csv", index=False)
    cv_table.to_csv(out / "fiber_model_cv_predictions.csv", index=False)
    missing[["Food_Code", "Food_Description_EN", "category", "predicted_fiber_g"]].to_csv(out / "fiber_model_missing_estimates.csv", index=False)
    coefs.to_csv(out / "fiber_model_linear_coefficients.csv", index=False)
