"""Classifier: is a CNF food suitable to suggest as a portion (50-200 g)?

The rule labels (midterm suitability rule + final seasoning rule) are keyword-based and
can miss foods whose names do not contain the keywords. Here a model learns the same
labels from the nutrient profile (and optionally the name), with stratified 5-fold CV.
Foods where the model and the rules disagree are the interesting output: candidates the
rules missed, or rule labels that look wrong.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent  # project folder; this file is in src/
DATA = ROOT / "data"
SEED = 830
NUTRIENT_FEATURES = ["water_g", "protein_g", "fat_g", "carbohydrate_g", "fiber_per_100g",
                     "calories_per_100g", "sodium_mg", "potassium_mg"]


SERVING_FEATURES = ["ref_serving_g", "smallest_measure_g"]


def nutrient_matrix(df):
    X = df[NUTRIENT_FEATURES].fillna(df[NUTRIENT_FEATURES].median())
    return np.log1p(X.clip(lower=0)).to_numpy()   # skewed amounts -> log scale


def serving_matrix(df):
    """Serving-size hints (CNF measures): log grams, a 'no reference serving' indicator
    (30% of foods have none) and whether the food is measured by teaspoon/tablespoon."""
    S = df[SERVING_FEATURES]
    missing = S.isna().astype(float).to_numpy()
    S = np.log1p(S.fillna(S.median())).to_numpy()
    return np.hstack([S, missing, df[["has_spoon_measure"]].astype(float).to_numpy()])


def make_models():
    rf = lambda: RandomForestClassifier(n_estimators=400, min_samples_leaf=2, class_weight="balanced", random_state=SEED)
    mlp = lambda a: MLPClassifier(hidden_layer_sizes=(32, 16), alpha=a, max_iter=3000, random_state=SEED)
    lr = lambda: LogisticRegression(max_iter=2000, class_weight="balanced")
    return {  # name: (feature set, model)
        "Baseline: always 'suitable'": ("nutrients", DummyClassifier(strategy="most_frequent")),
        "Logistic regression (nutrients)": ("nutrients", lr()),
        "Random forest (nutrients)": ("nutrients", rf()),
        "Neural net MLP (nutrients)": ("nutrients", mlp(1e-3)),
        "Logistic regression (nutrients + serving)": ("serving", lr()),
        "Random forest (nutrients + serving)": ("serving", rf()),
        "Neural net MLP (nutrients + serving)": ("serving", mlp(1e-3)),
        "Neural net MLP (nutrients + serving + name)": ("name", mlp(1e-2)),
    }


def run():
    df = pd.read_csv(DATA / "fiber_data_final.csv")
    y = (~df.final_eligible).astype(int).to_numpy()          # 1 = not suitable (rule label)
    Xn = nutrient_matrix(df)
    Xs = np.hstack([Xn, serving_matrix(df)])
    text = df.Food_Description_EN.str.lower()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    probs, rows = {}, []
    for name, (kind, model) in make_models().items():
        p = np.zeros(len(df))
        X = Xn if kind == "nutrients" else Xs
        for tr, te in cv.split(X, y):
            sc = StandardScaler().fit(X[tr])          # fit on the training fold only
            A, B = sc.transform(X[tr]), sc.transform(X[te])
            if kind == "name":
                vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2).fit(text.iloc[tr])
                A = hstack([csr_matrix(A), vec.transform(text.iloc[tr])]).tocsr()
                B = hstack([csr_matrix(B), vec.transform(text.iloc[te])]).tocsr()
            p[te] = model.fit(A, y[tr]).predict_proba(B)[:, 1]
        probs[name] = p
        pred = (p >= 0.5).astype(int)
        rows.append({"model": name, "auc": roc_auc_score(y, p) if p.std() > 0 else 0.5,
                     "precision": precision_score(y, pred, zero_division=0),
                     "recall": recall_score(y, pred, zero_division=0), "f1": f1_score(y, pred, zero_division=0)})
    results = pd.DataFrame(rows)
    # The name model mostly relearns the keyword rules, so the reviewer model is the best
    # one that does NOT read the name: it can disagree with the rules for a reason.
    no_name = results[~results.model.str.contains("name") & ~results.model.str.startswith("Baseline")]
    best = no_name.loc[no_name.auc.idxmax(), "model"]
    out = df[["Food_Code", "Food_Description_EN", "category", "final_eligible", "is_seasoning",
              "food_form", "water_g", "fiber_per_100g", "ref_serving_g", "has_spoon_measure"]].copy()
    out["p_unsuitable"] = probs[best].round(3)
    out["p_unsuitable_name_model"] = probs["Neural net MLP (nutrients + serving + name)"].round(3)
    return results, best, out


if __name__ == "__main__":
    results, best, out = run()
    print(results.round(3).to_string(index=False)); print("reviewer model:", best)
    miss = out[out.final_eligible & (out.p_unsuitable >= 0.7)].sort_values("p_unsuitable", ascending=False)
    print("\nrules say suitable, model says not:", len(miss))
    print(miss[["Food_Description_EN", "water_g", "ref_serving_g", "p_unsuitable"]].head(40).to_string(index=False))
    rev = out[~out.final_eligible & (out.p_unsuitable <= 0.2)].sort_values("p_unsuitable")
    print("\nrules say not suitable, model says suitable:", len(rev))
    print(rev[["Food_Description_EN", "water_g", "ref_serving_g", "p_unsuitable"]].head(25).to_string(index=False))
    results.assign(best_model=best).to_csv(DATA / "suitability_model_results.csv", index=False)
    out.to_csv(DATA / "suitability_predictions.csv", index=False)
