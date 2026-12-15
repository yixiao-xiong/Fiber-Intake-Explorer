"""Final-project data pipeline, built directly from the raw sources.

This does NOT read the midterm output (fiber_data_recommendation.csv). It rebuilds the
food table from the official CNF 2026 tables and reuses midterm code only where the
requirement is unchanged:
  - same cleaning rule: fruit/vegetable/legume groups, drop missing fiber or energy
    (missing is unknown, not zero), drop negative values;
  - same suitability rule: food_features.add_food_features (dried spices, peels/juices/
    powders, uncooked dry pulses and dehydrated vegetables are not suggested).
New in the final: a seasoning flag (fresh herbs, garlic, citrus, pickles, hot peppers,
seaweed), more nutrients, FNDDS commonness score, allergen flags and prices.
The midterm keyword list (is_common_example) is kept only as the evaluation baseline.

Run from the project root:  python src/build_final_data.py
Inputs : data/cnf_fcen_all-files-data_2026/ (CNF 2026 raw tables),
         data/2021-2023 FNDDS At A Glance - FNDDS Ingredients.xlsx,
         data/ers_fruit_vegetable_prices.csv (USDA ERS average retail prices)
Outputs: data/fiber_data_final.csv, data/commonness_evaluation.csv,
         data/commonness_tau_selection.csv
"""
from pathlib import Path
import re
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from commonness import add_commonness, recipe_counts
from food_features import add_food_features  # midterm rule, same requirement

ROOT = Path(__file__).resolve().parent.parent  # project folder; this file is in src/
DATA = ROOT / "data"
RAW = DATA / "cnf_fcen_all-files-data_2026"
FNDDS = DATA / "2021-2023 FNDDS At A Glance - FNDDS Ingredients.xlsx"
SEED = 830
TAUS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
COMMON_THRESHOLD = 10  # "commonly used" = appears in >= 10 FNDDS recipes by exact code

# Extra CNF nutrients (per 100 g) shown in the app, with Health Canada daily values.
NUTRIENTS = {
    203: ("protein_g", 50), 205: ("carbohydrate_g", None), 269: ("sugars_g", 100),
    301: ("calcium_mg", 1300), 303: ("iron_mg", 18), 304: ("magnesium_mg", 420),
    306: ("potassium_mg", 3400), 401: ("vitamin_c_mg", 90), 435: ("folate_dfe_ug", 400),
}

# Keyword allergen flags (description-based, not a label check).
ALLERGENS = {
    "peanut": r"\bpeanut",
    "soy": r"\bsoy|\btofu\b|\bedamame\b|\btempeh\b|\bmiso\b|\bnatto\b",
    "sesame": r"\bsesame",
    "lupin": r"\blupin",
}


# Seasonings and garnishes: FNDDS recipes use them often but in small amounts, so the
# new commonness score ranks them high. The midterm spice rule (food_features.py) only
# covered dried spices, so fresh herbs, aromatics, citrus, pickles, hot peppers and
# seaweed are flagged here and kept out of suggestions.
SEASONING_PATTERN = (
    r"^(?:garlic|ginger|lime|lemon|parsley|coriander|cilantro|chives?|shallots?|"
    r"horseradish|wasabi|epazote|lemongrass|lemon grass|basil|mint|dill|"
    r"pickles?|pickle relish|seaweed|capers?)\b"
    r"|^pepper, (?:hot|jalapeno|chili|serrano|hungarian|banana)"
    r"|\bpickled\b"
)


GROUPS = {9: "Fruit", 11: "Vegetable", 16: "Legume"}


def load_cnf():
    """Join CNF food names, groups and nutrients; one row per food code."""
    names = pd.read_csv(RAW / "Food_Name.csv", encoding="utf-8-sig")
    groups = pd.read_csv(RAW / "CNF_Food_Group.csv", encoding="utf-8-sig")
    amounts = pd.read_csv(RAW / "Nutrient_Amount.csv", encoding="utf-8-sig",
                          usecols=["Food_Code", "Nutrient_Code", "Nutrient_Amount"])
    assert names.Food_Code.is_unique
    assert not amounts.duplicated(["Food_Code", "Nutrient_Code"]).any()
    codes = {291: "fiber_per_100g", 208: "calories_per_100g", 204: "fat_g", 255: "water_g",
             307: "sodium_mg", **{k: v[0] for k, v in NUTRIENTS.items()}}
    wide = (amounts[amounts.Nutrient_Code.isin(codes)]
            .pivot(index="Food_Code", columns="Nutrient_Code", values="Nutrient_Amount")
            .rename(columns=codes).reset_index())
    df = (names.merge(groups, on="CNF_Food_Group_Code", how="left", validate="many_to_one")
               .merge(wide, on="Food_Code", how="left", validate="one_to_one"))
    df["category"] = df.CNF_Food_Group_Code.map(GROUPS)
    return df[df.category.notna()].copy()


def add_serving_features(df):
    """Serving-size hints from the CNF measure tables (joined by Food_Code, so no name
    matching is needed). Measure_Weight_Conversion is the gram weight of one measure.
    - ref_serving_g: the CNF measure written as a plain weight ("85 g", "4 g"); these
      follow Health Canada reference amounts, e.g. 4 g for herbs and garlic, 85 g for broccoli.
    - smallest_measure_g: lightest household measure (clove, slice, 5 ml ...).
    - has_spoon_measure: the food is measured by 5 ml / 15 ml (teaspoon / tablespoon).
    """
    conv = pd.read_csv(RAW / "Measure_Weight_Conversion.csv", encoding="utf-8-sig")
    names = pd.read_csv(RAW / "Measure_Name.csv", encoding="utf-8-sig")
    m = conv[conv.Measure_Type_Code == 6].merge(names, on="Measure_Code")   # 6 = user-defined portion
    m["desc"] = m.Measure_Description_and_Unit_EN.str.strip().str.lower()
    m["grams"] = m.Measure_Weight_Conversion
    ref = m[m.desc.str.fullmatch(r"\d+(?:\.\d+)? ?g")].groupby("Food_Code").grams.first()
    smallest = m.groupby("Food_Code").grams.min()
    spoon = m[m.desc.str.match(r"^(?:5|15) ml\b")].groupby("Food_Code").size() > 0
    out = df.copy()
    out["ref_serving_g"] = out.Food_Code.map(ref)
    out["smallest_measure_g"] = out.Food_Code.map(smallest)
    out["has_spoon_measure"] = out.Food_Code.map(spoon).fillna(False).astype(bool)
    return out


def clean(df):
    """Same rule as the midterm: missing fiber/energy is unknown, so the row is dropped."""
    out = df.dropna(subset=["fiber_per_100g", "calories_per_100g"])
    out = out[(out[["fiber_per_100g", "calories_per_100g"]] >= 0).all(axis=1)].copy()
    print(f"in scope: {len(df)}, missing fiber: {df.fiber_per_100g.isna().sum()}, kept: {len(out)}")
    return out


def stem(word):
    """Simple plural stripping: onions -> onion, berries -> berry; asparagus stays."""
    if len(word) > 3:
        word = re.sub(r"ies$", "y", word)
        word = re.sub(r"oes$", "o", word)
        word = re.sub(r"(?<![su])s$", "", word)
    return word


def head_name(desc):
    """First comma segment (food family), used for 'foods I do not want' and to stop two
    versions of the same food family in one combination."""
    s = re.sub(r"\(.*?\)", "", str(desc).lower().split(",")[0])
    s = re.sub(r"[^a-z ]", " ", s).strip()
    return " ".join(stem(w) for w in s.split())


# Words that describe preparation, packaging or the part eaten, not which food it is.
# "Onion, frozen, chopped, boiled" and "Onion, raw" are the same food in different forms.
FORM_WORDS = {
    "raw", "fresh", "boiled", "drained", "cooked", "steamed", "baked", "roasted", "microwaved", "fried",
    "stir", "sauteed", "stewed", "grilled", "heated", "unheated", "prepared", "unprepared", "uncooked",
    "canned", "frozen", "bottled", "dried", "dehydrated", "low", "moisture", "sulphured", "sulfured",
    "with", "without", "salt", "salted", "unsalted", "added", "reduced", "sodium", "no", "fat", "solids",
    "and", "liquid", "liquids", "pack", "packed", "vacuum", "water", "brine", "syrup", "heavy", "light",
    "extra", "juice", "regular", "solid", "rinsed", "whole", "chopped", "sliced", "slices", "diced",
    "halves", "halve", "pieces", "piece", "chunk", "chunks", "tidbits", "tidbit", "crushed", "cubed", "cut",
    "mashed", "puree", "pureed", "peeled", "unpeeled", "pared", "unpared", "skin", "flesh", "mature",
    "seed", "seeds", "sprouted", "immature", "ripe", "sweetened", "unsweetened", "sugar", "kernels",
    "kernel", "niblets", "niblet", "off", "cob", "on", "the", "all", "varieties", "variety", "commercial",
    "home", "average", "year", "round", "from", "of", "in", "or", "a", "to", "as", "type", "types", "form",
    "includes", "not", "only", "pitted", "shelled", "unshelled", "dry", "partially",
    "wild", "turtle", "legumes", "spears", "florets", "stalks", "flower", "clusters",  # wild blueberries = blueberries, etc.
}


def base_food(desc):
    """Split a CNF name into the food and its form.
    The food is the first two comma segments that still contain a non-form word
    ("Beans, kidney, dark red, mature seeds, boiled" -> beans, kidney); every other
    segment describes the form ("dark red, mature seeds, boiled").
    Returns (grouping key, readable food label, form label)."""
    keys, labels, form = [], [], []
    for seg in re.sub(r"\(.*?\)", " ", str(desc)).split(","):
        seg = seg.strip()
        words = [w.strip("-") for w in re.sub(r"[^A-Za-z\- ]", " ", seg).split() if w.strip("-")]
        keep = [w for w in words if w.lower() not in FORM_WORDS and stem(w.lower()) not in FORM_WORDS]
        if keep and len(keys) < 2:
            keys.append(" ".join(stem(w.lower()) for w in keep))
            labels.append(" ".join(keep))
            rest = [w for w in words if w not in keep]
            if rest:
                form.append(" ".join(rest).lower())
        elif seg:
            form.append(seg.lower())
    return ", ".join(keys), ", ".join(labels), ", ".join(form)


def short_form(desc):
    """The one form difference that matters most: raw / cooked / frozen / canned / dried,
    plus skin and salt where the name says so ("Onion, frozen, chopped, boiled" -> frozen, cooked)."""
    d = str(desc).lower()
    cooked = re.search(r"boiled|cooked|baked|steamed|microwaved|roasted|sauteed|stewed|fried|grilled|heated", d)
    if re.search(r"dried|dehydrated|low moisture", d):
        state = ["dried"]
    elif "canned" in d:
        state = ["canned"]
    elif "frozen" in d:
        state = ["frozen", "cooked"] if cooked and not re.search(r"unheated|unprepared", d) else ["frozen"]
    elif cooked:
        state = ["cooked"]
    elif re.search(r"\braw\b|fresh", d):
        state = ["raw"]
    else:
        state = []
    if re.search(r"without skin|\bpeeled\b", d):
        state.append("peeled")
    elif re.search(r"with skin|flesh and skin", d):
        state.append("with skin")
    if re.search(r"with salt|salt added", d):
        state.append("salted")
    return ", ".join(state)


def representative_order(df):
    """Rank the forms of one base food; 0 is the form the app shows first.
    Order: not dried; whole food (with skin before peeled, since skin adds fiber; not skin or
    peel alone); no added salt; preferred form (raw for fruit and vegetables, cooked for
    legumes, beans and vegetables that are normally cooked); then the form FNDDS recipes use
    most by exact code; then the shortest name."""
    desc = df.Food_Description_EN.str.lower()
    preference = {"Fruit": ["Raw / fresh", "Processed / preserved", "Cooked"],
                  "Vegetable": ["Raw / fresh", "Cooked", "Processed / preserved"],
                  "Legume": ["Cooked", "Processed / preserved", "Raw / fresh"]}
    # Vegetables that are normally (or must be) cooked: starchy roots and squash, and the green
    # beans/peas CNF files under vegetables (lima beans, cowpeas, edamame are not eaten raw).
    cook_first = df.base_food.str.match(
        r"(?:potato|sweet potato|yam|taro|cassava|plantain|pumpkin|squash, winter|artichoke|lotus root"
        r"|bean|cowpea|soybean)\b")
    cats = np.where(cook_first, "Legume", df.category)     # same order as legumes: cooked first
    form_rank = [preference.get(c, []).index(f) if f in preference.get(c, []) else 3
                 for c, f in zip(cats, df.food_form)]
    part = (2 * desc.str.contains(r", skin\b|\bpeel\b|sprouted", regex=True)
            + desc.str.contains(r"without skin|\bpeeled\b|, flesh(?!\s+and)", regex=True))
    salt = desc.str.contains(r"with salt|salt added", regex=True)
    key = pd.DataFrame({"base": df.base_food, "dried": df.is_dried_fruit.astype(int), "part": part,
                        "salt": salt.astype(int), "exact": -df.recipe_count_exact, "form": form_rank,
                        "length": desc.str.len()}, index=df.index)
    key = key.sort_values(["base", "dried", "part", "salt", "form", "exact", "length"])
    return key.groupby("base").cumcount().reindex(df.index)


def cnf_form(desc, category):
    if "canned" in desc:
        return "Canned"
    if "frozen" in desc:
        return "Frozen"
    if re.search(r"dried|dehydrated", desc):
        return "Dried"
    if category == "Legume" and re.search(r"mature seeds|boiled|cooked", desc):
        return "Dried"  # bought dry; the ERS yield factor converts to cooked weight
    return "Fresh"


def add_prices(df):
    """USDA ERS average retail price, converted to USD per 100 g of edible food.

    usd_per_100g = price per pound / preparation yield factor / 453.592 * 100.
    A CNF food is linked by a name pattern, then by form (fresh/canned/frozen/dried);
    if that form has no ERS price, the first available form is used and flagged.
    """
    prices = pd.read_csv(DATA / "ers_fruit_vegetable_prices.csv")
    prices["usd_per_100g"] = prices.price_per_lb / prices.yield_factor / 453.592 * 100
    rows = []
    for desc, cat in zip(df.Food_Description_EN.str.lower(), df.category):
        hit = prices[[bool(re.search(pat, desc)) for pat in prices.cnf_pattern]]
        if hit.empty:
            rows.append((np.nan, "", False))
            continue
        same_form = hit[hit.form == cnf_form(desc, cat)]
        r = (same_form if len(same_form) else hit).iloc[0]
        rows.append((round(r.usd_per_100g, 3), f"{r['item']} ({r.form})", len(same_form) > 0))
    out = df.copy()
    out[["price_usd_per_100g", "price_source", "price_same_form"]] = rows
    return out


def evaluate(df, ing, S):
    """Compare the keyword baseline (midterm) with the text-matched recipe score.

    Ground truth is the exact-code FNDDS recipe count. The text score is computed with
    the food's own USDA code hidden (leave-own-code-out), so it can only "know" a food
    is common through other descriptions of the same food. tau is chosen on half A of
    the exact-linked foods and reported on the held-out half B.
    """
    exact = df["recipe_count_exact"].to_numpy()
    linked = np.flatnonzero(exact > 0)
    rng = np.random.default_rng(SEED)
    rng.shuffle(linked)
    half_a, half_b = linked[: len(linked) // 2], linked[len(linked) // 2:]
    is_common = exact >= COMMON_THRESHOLD

    rows = []
    loo_by_tau = {}
    for tau in TAUS:
        loo, _ = recipe_counts(df, ing, S, tau, leave_own_code_out=True)
        loo_by_tau[tau] = loo
        rows.append({
            "tau": tau,
            "coverage_all_foods": np.mean(recipe_counts(df, ing, S, tau)[0] > 0),
            "spearman_half_A": spearmanr(loo[half_a], exact[half_a]).statistic,
            "spearman_half_B": spearmanr(loo[half_b], exact[half_b]).statistic,
        })
    tau_table = pd.DataFrame(rows)
    best_tau = float(tau_table.loc[tau_table.spearman_half_A.idxmax(), "tau"])

    loo = loo_by_tau[best_tau]
    keyword = df["is_common_example"].astype(int).to_numpy()
    eval_rows = [
        {"method": "Midterm keyword list (baseline)",
         "coverage": np.mean(keyword > 0),
         "spearman_test_half": spearmanr(keyword[half_b], exact[half_b]).statistic,
         "auc_common_food": roc_auc_score(is_common, keyword)},
        {"method": "Exact USDA code link only",
         "coverage": np.mean(exact > 0),
         "spearman_test_half": np.nan,  # this IS the ground truth
         "auc_common_food": np.nan},
        {"method": f"TF-IDF name match (tau={best_tau}, own code hidden)",
         "coverage": np.mean(loo > 0),
         "spearman_test_half": spearmanr(loo[half_b], exact[half_b]).statistic,
         "auc_common_food": roc_auc_score(is_common, loo)},
    ]
    return best_tau, tau_table, pd.DataFrame(eval_rows), loo


def main():
    base = add_serving_features(add_food_features(clean(load_cnf()))).reset_index(drop=True)
    from commonness import exact_counts, load_fndds_ingredients, similarity_matrix
    ing = load_fndds_ingredients(FNDDS)
    df = base.copy()
    df["recipe_count_exact"] = exact_counts(df, ing)

    # Ablation: first version (plain TF-IDF) vs final version (TF-IDF + head-word rule,
    # added after looking at the first version's errors).
    S_plain = similarity_matrix(df.Food_Description_EN, ing["Ingredient description"], head_rule=False)
    tau_plain, _, eval_plain, _ = evaluate(df, ing, S_plain)
    S = similarity_matrix(df.Food_Description_EN, ing["Ingredient description"], head_rule=True)
    best_tau, tau_table, eval_table, loo = evaluate(df, ing, S)
    plain_row = eval_plain.iloc[[2]].assign(method=f"TF-IDF without head-word rule (tau={tau_plain}, own code hidden)")
    eval_table = pd.concat([eval_table.iloc[:2], plain_row, eval_table.iloc[[2]]], ignore_index=True)
    eval_table.loc[3, "method"] = f"TF-IDF + head-word rule (tau={best_tau}, own code hidden) - final"
    print(tau_table.round(3).to_string(index=False))
    print(eval_table.round(3).to_string(index=False))

    final, _, _ = add_commonness(base, FNDDS, tau=best_tau)
    final["recipe_count_name_only"] = loo
    final["head_name"] = final["Food_Description_EN"].map(head_name)
    desc = final["Food_Description_EN"].str.lower()
    final["is_seasoning"] = desc.str.contains(SEASONING_PATTERN, regex=True)
    # Final eligibility = midterm suitability rule AND not a seasoning.
    # Raisins, prunes and currants are dried fruit even without the word "dried".
    final["is_dried_fruit"] = final["is_dried_fruit"] | desc.str.contains(r"^(?:raisins?|prunes?|currants?, zante)\b", regex=True)
    final["final_eligible"] = final["recommendation_eligible"] & ~final["is_seasoning"]
    for name, pattern in ALLERGENS.items():
        final[f"allergen_{name}"] = desc.str.contains(pattern, regex=True)
    final = add_prices(final)
    names = final["Food_Description_EN"].map(base_food)
    final["base_food"] = names.str[0]
    # One readable label per group: the most frequent spelling ("Beans, kidney").
    final["base_label"] = names.str[1].groupby(final["base_food"]).transform(lambda x: x.mode().iloc[0])
    # Short display name without CNF comma style: "Beans, kidney" -> "Beans (kidney)".
    final["display_name"] = final["base_label"].str.replace(r"^([^,]+), (.+)$", r"\1 (\2)", regex=True)
    final["form_label"] = names.str[2].replace("", "as listed")
    final["short_form"] = final["Food_Description_EN"].map(short_form)
    final["short_name"] = final["display_name"] + np.where(final["short_form"] != "", " – " + final["short_form"], "")
    final["form_rank"] = representative_order(final)

    final.to_csv(DATA / "fiber_data_final.csv", index=False)
    eval_table.assign(best_tau=best_tau).to_csv(DATA / "commonness_evaluation.csv", index=False)
    tau_table.to_csv(DATA / "commonness_tau_selection.csv", index=False)
    print("chosen tau:", best_tau, "rows:", len(final),
          "priced:", round(final.price_usd_per_100g.notna().mean(), 3))


if __name__ == "__main__":
    main()
