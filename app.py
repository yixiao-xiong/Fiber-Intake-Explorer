from itertools import combinations, product
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Fiber Intake Explorer", page_icon="🥦", layout="wide")
DATA_DIR = Path(__file__).resolve().parent / "data"
G_PER_OZ = 28.349523125
G_PER_LB = 453.59237
# Portions tested for each added food, in the unit the user picked (50 g steps or 2 oz steps).
PORTIONS = {"g": (50, 100, 150, 200), "oz": (2, 4, 6, 8)}
UNIT_GRAMS = {"g": 1.0, "oz": G_PER_OZ}
ALLERGENS = {"Peanut": "allergen_peanut", "Soy": "allergen_soy", "Lupin": "allergen_lupin"}
NUTRIENTS = [  # label, column, unit
    ("Fiber", "fiber_per_100g", "g"), ("Energy", "calories_per_100g", "kcal"),
    ("Protein", "protein_g", "g"), ("Carbohydrate", "carbohydrate_g", "g"),
    ("Sugars", "sugars_g", "g"), ("Potassium", "potassium_mg", "mg"),
    ("Calcium", "calcium_mg", "mg"), ("Iron", "iron_mg", "mg"),
    ("Magnesium", "magnesium_mg", "mg"), ("Vitamin C", "vitamin_c_mg", "mg"),
    ("Folate (DFE)", "folate_dfe_ug", "µg"),
]
MAX_SERVINGS = 3
PLAIN_FORM_PARTS = {"raw", "frozen", "boiled", "drained", "unprepared", "with salt", "without salt", "cooked",
                    "canned", "dried", "as listed", "peeled", "with skin", "fresh"}
REVIEW_HIGH, REVIEW_LOW = 0.8, 0.05   # classifier thresholds (out-of-fold probability)
NEW, BASELINE = "Recipe commonness (final)", "Keyword list (midterm)"
GROUP_COLORS = alt.Scale(domain=["Fruit", "Vegetable", "Legume"], range=["#E07A5F", "#3D9970", "#8C6D46"])
SOURCE_COLORS = alt.Scale(domain=["Yours", "Added"], range=["#9AA5A0", "#1F6B4F"])

st.markdown("""
<style>
.block-container {padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1350px;}
div[data-testid="stMetric"] {background: #F2F5F3; border: 1px solid #DDE3DF; border-radius: 10px; padding: 12px 16px;}
div[data-testid="stMetricLabel"] p {font-size: 0.85rem; color: #55605A;}
h1 {color: #1F6B4F; margin-bottom: 0;}
h2, h3 {color: #1A1A1A;}
.tagline {color: #55605A; font-size: 1.05rem; margin-top: -0.4rem;}
.group-head {font-weight: 700; font-size: 1.05rem; padding: 4px 0 6px 0; border-bottom: 3px solid var(--c); margin-bottom: 6px;}
section[data-testid="stSidebar"] h2 {font-size: 1.05rem; color: #1F6B4F; margin-top: 0.6rem;}
.stTabs [data-baseweb="tab"] {font-size: 1rem; padding: 6px 14px;}
</style>""", unsafe_allow_html=True)

# Published dose-response estimates: risk ratio per 8 g/day more total dietary fibre
# (Reynolds et al., Lancet 2019, prospective studies). (RR, lower 95% CI, upper 95% CI)
FIBER_RR_PER_8G = {
    "All-cause mortality": (0.93, 0.90, 0.95),
    "Coronary heart disease": (0.81, 0.73, 0.90),
    "Type 2 diabetes": (0.85, 0.82, 0.89),
    "Colorectal cancer": (0.92, 0.89, 0.95),
}
# Chan et al., PLoS One 2011: colorectal cancer risk ratio per 50 g/day processed meat.
PROCESSED_MEAT_RR_PER_50G = 1.18


@st.cache_data
def load_data():
    df = pd.read_csv(DATA_DIR / "fiber_data_final.csv")
    pred = pd.read_csv(DATA_DIR / "suitability_predictions.csv")[["Food_Code", "p_unsuitable"]]
    df = df.merge(pred, on="Food_Code", how="left")
    # Rules decide, the classifier reviews them: drop rule-approved foods the model is
    # confident are not portion foods, and restore rule-rejected foods it is confident about.
    df["suggestable"] = ((df.final_eligible & (df.p_unsuitable < REVIEW_HIGH))
                         | (~df.final_eligible & ~df.is_seasoning & (df.p_unsuitable < REVIEW_LOW)))
    df["fndds_matches"] = df["fndds_matches"].fillna("")
    df["price_source"] = df["price_source"].fillna("")
    # Forms of one food (raw / cooked / frozen ...) share one score: the highest in the group.
    df["group_common"] = df.groupby("base_food").commonness_pct.transform("max")
    # Never suggest more than three typical servings of one food (CNF reference serving, else its
    # smallest household measure): stops e.g. 250 g of tomato paste or 200 g of peanut butter.
    serving = df.ref_serving_g.fillna(df.smallest_measure_g)
    df["max_portion_g"] = np.maximum(MAX_SERVINGS * serving, 50).fillna(np.inf)
    return df


@st.cache_data
def load_csv(name):
    return pd.read_csv(DATA_DIR / name)


def eligible_foods(df, groups, avoid, unwanted=()):
    ok = df[df.suggestable & (df.fiber_per_100g > 0) & df.category.isin(groups)]
    for label in avoid:
        ok = ok[~ok[ALLERGENS[label]]]
    return ok[~ok.head_name.isin(unwanted)]


def representatives(foods):
    """One row per food: its main form (form_rank 0 = raw fruit/veg, cooked beans/potatoes, with skin,
    no salt, not dried). n_forms counts the other forms that stay available on request."""
    forms = foods.groupby("base_food").size().rename("n_forms")
    return (foods.sort_values(["base_food", "form_rank"]).drop_duplicates("base_food")
                 .join(forms, on="base_food"))


def rank_foods(foods, ranking):
    """Second sort, between foods. New: dried fruit last (midterm penalty), then the food's
    commonness (highest score among its forms), then fiber. Midterm: keyword penalty, then fiber."""
    if ranking == NEW:
        return foods.sort_values(["is_dried_fruit", "group_common", "fiber_per_100g"], ascending=[True, False, False])
    return foods.sort_values(["practicality_penalty", "fiber_per_100g"], ascending=[True, False])


def candidate_pool(foods, ranking):
    """Shortlist of foods the search is allowed to combine (main form of each food)."""
    reps = representatives(foods)
    parts = []
    if ranking == NEW:
        for _, g in reps[reps.group_common > 0].groupby("category"):
            parts += [g.nlargest(12, "group_common"), g.nlargest(12, "fiber_per_100g")]
    else:  # midterm rule: keyword penalty, then fiber
        for _, g in reps.groupby("category"):
            ranked = rank_foods(g, ranking)
            parts += [ranked.head(14), ranked[ranked.is_common_example].head(8)]
    return pd.concat(parts).drop_duplicates("Food_Code").reset_index(drop=True)


@st.cache_data(show_spinner=False)
def build_combos(groups, avoid, unwanted, goal, weight_cap, max_foods, ranking, unit="g", kcal_cap=None):
    """Foods to ADD so that their fiber reaches `goal` (the gap left after the user's own foods).
    `unwanted` holds food names to leave out, including the foods the user already has.
    Portions step natively in the chosen unit (50 g or 2 oz); `weight_cap` is in grams."""
    foods = eligible_foods(load_data(), groups, avoid, unwanted)
    pool = candidate_pool(foods, ranking)
    if len(pool) < 1:
        return pd.DataFrame(), len(pool)
    fiber = pool.fiber_per_100g.to_numpy() / 100
    price = pool.price_usd_per_100g.to_numpy() / 100
    kcal = pool.calories_per_100g.to_numpy() / 100
    heads = pool.head_name.to_numpy()
    common = pool.group_common.to_numpy()
    penalty = pool.practicality_penalty.to_numpy()
    dried = pool.is_dried_fruit.to_numpy().astype(int)
    max_portion = pool.max_portion_g.to_numpy()

    rows = []
    for size in range(1, max_foods + 1):
        sets = np.array(list(combinations(range(len(pool)), size)), dtype=int)
        if not len(sets):
            continue
        # Midterm feedback: never combine two entries of the same food (salted + unsalted...).
        sets = sets[[len(set(heads[s])) == size for s in sets]]
        amounts = np.array(list(product(PORTIONS[unit], repeat=size)))   # every portion choice
        grams = amounts * UNIT_GRAMS[unit]
        total_fiber = fiber[sets] @ grams.T                              # food sets x portion choices
        weight = np.broadcast_to(grams.sum(axis=1), total_fiber.shape)
        feasible = total_fiber >= goal
        feasible &= (grams[None, :, :] <= max_portion[sets][:, None, :] + 1e-6).all(axis=2)
        if weight_cap is not None:
            feasible &= weight <= weight_cap + 1e-6
        if kcal_cap is not None:
            feasible &= kcal[sets] @ grams.T <= kcal_cap + 1e-6
        # For each food set keep the lightest feasible portions (then the smallest excess).
        cost = np.where(feasible, weight + (total_fiber - goal) / 1000, np.inf)
        best = cost.argmin(axis=1)
        keep = np.isfinite(cost[np.arange(len(sets)), best])
        for s, b in zip(sets[keep], best[keep]):
            rows.append((s, amounts[b], float(fiber[s] @ grams[b]), float(grams[b].sum()),
                         float(common[s].mean()), int(penalty[s].sum()), float(price[s] @ grams[b]),
                         int(dried[s].sum()), float(kcal[s] @ grams[b])))
    if not rows:
        return pd.DataFrame(), len(pool)
    if ranking == NEW:   # fewer dried fruits, most common foods (10-point bands: 90s, 80s...), then lighter
        rows.sort(key=lambda r: (r[7], -int(r[4] // 10), r[3], r[2]))
    else:
        rows.sort(key=lambda r: (r[5], r[3], r[2]))
    out = []
    for s, a, fib, w, cm, _, usd, _, cal in rows[:20]:
        sub = pool.iloc[s]
        out.append({
            "Foods to add": " + ".join(f"{x:g} {unit} {n}" for x, n in zip(a, sub.short_name)),
            "Total weight": round(w / UNIT_GRAMS[unit], 1), "Fiber (g)": round(fib, 1), "Calories (kcal)": round(cal),
            "Mean commonness (0-100)": round(cm), "Est. cost (USD)": money(usd),
            "Food groups": ", ".join(sorted(set(sub.category))),
            "_codes": tuple(int(c) for c in sub.Food_Code), "_grams": tuple(float(x) * UNIT_GRAMS[unit] for x in a),
        })
    return pd.DataFrame(out), len(pool)


def money(value):
    """Dollar text for tables; a dash when USDA ERS has no price (instead of 'None')."""
    return "–" if pd.isna(value) else f"${value:.2f}"


def combo_details(df, codes, grams):
    sub = df.set_index("Food_Code").loc[list(codes)].reset_index()
    sub["grams"] = grams
    sub["fiber_g"] = sub.fiber_per_100g * sub.grams / 100
    sub["cost_usd"] = sub.price_usd_per_100g * sub.grams / 100
    rows = []
    for label, col, unit in NUTRIENTS:
        total = (sub[col] * sub.grams / 100).sum(min_count=len(sub))  # NaN if any value is missing
        rows.append({"Nutrient": label, "Amount": "not available" if pd.isna(total) else f"{total:.1f} {unit}"})
    return sub, pd.DataFrame(rows)


def recommended_fiber(age, sex):
    """Adequate Intake for total fibre (Health Canada / IOM Dietary Reference Intakes)."""
    if sex == "Female":
        return 25 if age <= 50 else 21
    return 38 if age <= 50 else 30


df = load_data()
eval_table, tau_table = load_csv("commonness_evaluation.csv"), load_csv("commonness_tau_selection.csv")

st.title("🥦 Fiber Intake Explorer")
st.markdown('<p class="tagline">Close your fiber gap with fruits, vegetables and legumes people actually cook with.</p>',
            unsafe_allow_html=True)
with st.expander("How to use this app", expanded=False):
    st.markdown(
        "1. **Optional:** in the sidebar, enter foods you already have and how much (grams or ounces, switch units at the top). Skip this to plan meal prep from scratch.\n"
        "2. Set your fiber goal. The app works out how much fiber is still missing.\n"
        "3. Choose food groups and filters. Suggestions are ordered from the most to the least commonly cooked food, "
        "based on how often each food appears in USDA FNDDS recipes.\n\n"
        "Nutrients: Health Canada CNF 2026. Prices: USDA ERS. This is an exploration tool, not personal dietary advice.")

ALL_GROUPS = ["Fruit", "Vegetable", "Legume"]
with st.sidebar:
    unit_label = st.radio("Units", ["Metric (g)", "Imperial (oz)"], horizontal=True,
                          help="Changes weights and prices. Fiber and nutrients stay in grams.")
    unit = "oz" if unit_label.startswith("Imperial") else "g"
    st.header("① What you already have")
    everything = df[df.suggestable]
    pantry_foods = rank_foods(representatives(everything), NEW)
    food_label = dict(zip(pantry_foods.base_food, pantry_foods.display_name))
    pantry = st.multiselect("Foods (optional)", pantry_foods.base_food.tolist(), max_selections=5,
                            format_func=food_label.get,
                            help="Type to search. Listed from most to least common. Pick the form below.")
    pantry_grams = {}                                  # Food_Code -> grams
    for base in pantry:
        forms = everything[everything.base_food == base].sort_values("form_rank")
        dup = forms.short_form.duplicated(keep=False)
        def extra(fl):                                 # words that tell two same-looking forms apart
            parts = [p for p in str(fl).split(", ") if p not in PLAIN_FORM_PARTS]
            return f" ({', '.join(parts)})" if parts else ""
        form_text = {code: (sf or "as listed") + (extra(fl) if d else "")
                     for code, sf, fl, d in zip(forms.Food_Code, forms.short_form, forms.form_label, dup)}
        clash = pd.Series(form_text).duplicated(keep=False)
        form_text.update({code: (sf or "as listed") + f" ({fl})" for code, sf, fl in
                          zip(forms.Food_Code, forms.short_form, forms.form_label) if clash.get(code, False)})
        code = st.selectbox(f"{food_label[base]}: form", forms.Food_Code.tolist(), format_func=form_text.get,
                            key=f"form_{base}", help="Full CNF name: " + "; ".join(forms.Food_Description_EN))
        if unit == "g":
            pantry_grams[code] = float(st.number_input(f"Grams of {food_label[base]}", 10, 1000, 100, 10,
                                                       key=f"g_{base}"))
        else:
            pantry_grams[code] = G_PER_OZ * st.number_input(f"Ounces of {food_label[base]}", 0.5, 35.0, 3.5, 0.5,
                                                            key=f"oz_{base}")
    st.divider()
    st.header("② Your goal")
    goal = st.number_input("Total fiber goal (g)", 1.0, 60.0, 10.0, 1.0)
    st.divider()
    st.header("③ What may be added")
    groups = st.multiselect("Food groups", ALL_GROUPS, default=ALL_GROUPS)
    max_foods = st.radio("Add up to this many foods", [1, 2, 3], index=1, horizontal=True)
    avoid = st.multiselect("Allergens to avoid", list(ALLERGENS),
                           help="Keyword match on the food description. Always check real labels.")
    names = rank_foods(everything, NEW).drop_duplicates("head_name").head_name.tolist()
    unwanted = st.multiselect("Foods I do not want", names, format_func=str.capitalize,
                              help="Removes every kind and form of that food (e.g. all beans).")
    apply_cap = st.checkbox("Limit the weight of added food")
    if unit == "g":
        cap = st.number_input("Maximum added weight (g)", 50, 600, 300, 50, disabled=not apply_cap)
    else:
        cap = G_PER_OZ * st.number_input("Maximum added weight (oz)", 2, 22, 10, 2, disabled=not apply_cap)
    apply_kcal = st.checkbox("Limit the calories of added food")
    kcal_cap = st.number_input("Maximum added calories (kcal)", 50, 1500, 300, 50, disabled=not apply_kcal)
    st.divider()
    st.header("④ Options")
    ranking = st.radio("Order suggestions by", [NEW, BASELINE],
                       help="Switch to the midterm rule to compare the two rankings.")
    show_health = st.checkbox("Show optional health estimate tab")
    st.caption("Portions tested for added foods: "
               + ", ".join(f"{x:g}" for x in PORTIONS[unit][:-1]) + f" or {PORTIONS[unit][-1]} {unit} each.")

PRICE_UNIT = "lb" if unit == "oz" else "100 g"
PRICE_FACTOR = G_PER_LB / 100 if unit == "oz" else 1.0   # multiply a per-100 g price by this


def amount(grams):
    """Grams shown in the chosen unit."""
    return grams / UNIT_GRAMS[unit]


def fmt_amount(grams):
    return f"{grams:.0f} g" if unit == "g" else f"{grams / G_PER_OZ:.1f} oz"


if not groups:
    st.warning("Choose at least one food group.")
    st.stop()

tab_names = ["Find foods to add", "Explore foods", "Does the score work?", "Which foods to suggest",
             "Predicting missing fiber", "Data, methods and limits"]
if show_health:
    tab_names.insert(1, "Health estimate (optional)")
tabs = dict(zip(tab_names, st.tabs(tab_names)))

have = everything[everything.Food_Code.isin(list(pantry_grams))].copy()
# float on every pandas version (pandas 3 gives an empty map() result a string dtype)
have["grams"] = pd.to_numeric(have.Food_Code.map(pantry_grams), errors="coerce").astype(float)
have["fiber_g"] = have.fiber_per_100g * have.grams / 100
have_fiber = float(have.fiber_g.sum())
gap = max(goal - have_fiber, 0.0)
skip = tuple(sorted(set(unwanted) | set(have.head_name)))   # never suggest what they already have
chosen_fiber = None

with tabs["Find foods to add"]:
    m1, m2, m3 = st.columns(3)
    m1.metric("Fiber from your foods", f"{have_fiber:.1f} g")
    m2.metric("Your goal", f"{goal:.0f} g")
    m3.metric("Still to add", f"{gap:.1f} g")
    if len(have):
        st.dataframe(have.assign(amount=amount(have.grams))[["short_name", "amount", "fiber_g"]].rename(columns={
            "short_name": "Your food", "amount": f"Amount ({unit})", "fiber_g": "Fiber (g)"}),
            hide_index=True, use_container_width=True,
            column_config={f"Amount ({unit})": st.column_config.NumberColumn(format="%.0f" if unit == "g" else "%.1f"),
                           "Fiber (g)": st.column_config.NumberColumn(format="%.1f")})
    else:
        st.caption("No foods entered yet (sidebar, step 1), so the whole goal is treated as fiber to add.")

    if gap <= 0:
        st.success("Your foods already reach the goal. Raise the goal to see what else could be added.")
    else:
        st.divider()
        st.subheader(f"One food that adds {gap:.1f} g, by food group")
        st.caption("Most common foods first. The amount is how much of that one food closes the gap, rounded up "
                   + ("to 10 g; foods needing more than 300 g" if unit == "g" else "to 0.5 oz; foods needing more than 10.5 oz")
                   + " or more than three typical servings are left out.")
        step = 10.0 if unit == "g" else 0.5 * G_PER_OZ     # round the amount up to 10 g or 0.5 oz
        limit = (300 if unit == "g" else 10.5 * G_PER_OZ) + 1e-6

        def amounts_needed(rows):
            rows = rows.assign(grams_needed=np.ceil(gap / rows.fiber_per_100g * 100 / step - 1e-9) * step)
            rows["cost"] = (rows.price_usd_per_100g * rows.grams_needed / 100).map(money)
            rows["amount_needed"] = amount(rows.grams_needed)
            return rows

        allowed = eligible_foods(df, groups, avoid, skip)
        singles = rank_foods(representatives(allowed), ranking)   # one row per food, its main form
        if ranking == NEW:
            singles = singles[singles.group_common > 0]
        singles = amounts_needed(singles)
        singles = singles[(singles.grams_needed <= limit) & (singles.grams_needed <= singles.max_portion_g + 1e-6)]
        colors = dict(zip(GROUP_COLORS.domain, GROUP_COLORS.range))
        for col, group in zip(st.columns(len(groups), gap="medium"), groups):
            part = singles[singles.category == group].head(8)
            col.markdown(f'<div class="group-head" style="--c:{colors[group]}">{group}</div>', unsafe_allow_html=True)
            col.dataframe(part[["short_name", "amount_needed", "group_common", "cost"]].rename(columns={
                "short_name": "Food", "amount_needed": unit, "group_common": "Common", "cost": "Cost"}),
                hide_index=True, use_container_width=True, height=318,
                column_config={"Food": st.column_config.TextColumn(width=150),
                               unit: st.column_config.NumberColumn(width=46, format="%d" if unit == "g" else "%.1f"),
                               "Cost": st.column_config.TextColumn(width=52),
                               "Common": st.column_config.ProgressColumn(width=62, format="%d",
                                                                         min_value=0, max_value=100)})
        shown = pd.concat([singles[singles.category == g].head(8) for g in groups])
        with st.expander(f"Other forms of these foods (raw, cooked, frozen, canned…): "
                         f"{len(allowed[allowed.base_food.isin(shown.base_food)])} entries"):
            st.caption("Each food above is shown in its main form: raw for fruit and vegetables, cooked for beans, lentils, "
                       "potatoes and other vegetables people normally cook, with skin, without added salt. Fiber per 100 g changes between forms mainly "
                       "because cooking, canning and drying change the water content (and peeling removes fiber).")
            n_forms = allowed.groupby("base_food").size()
            options = shown.base_food.tolist()
            first_multi = next((i for i, b in enumerate(options) if n_forms.get(b, 0) > 1), 0)
            pick = st.selectbox("Food", options, index=first_multi,
                                format_func=lambda b: f"{dict(zip(shown.base_food, shown.display_name))[b]} ({n_forms.get(b, 1)} forms)")
            forms = amounts_needed(allowed[allowed.base_food == pick].sort_values("form_rank"))
            st.dataframe(forms[["short_form", "fiber_per_100g", "amount_needed", "cost", "Food_Description_EN"]].rename(
                columns={"short_form": "Form", "fiber_per_100g": "Fiber per 100 g", "amount_needed": f"Amount ({unit})",
                         "cost": "Cost", "Food_Description_EN": "Full CNF name"}),
                hide_index=True, use_container_width=True,
                column_config={"Fiber per 100 g": st.column_config.NumberColumn(format="%.1f"),
                               f"Amount ({unit})": st.column_config.NumberColumn(format="%d" if unit == "g" else "%.1f")})

        with st.spinner("Searching food combinations…"):
            result, pool_size = build_combos(tuple(sorted(groups)), tuple(sorted(avoid)), skip, float(gap),
                                             float(cap) if apply_cap else None, max_foods, ranking, unit,
                                             float(kcal_cap) if apply_kcal else None)
        if result.empty:
            st.warning("No set of foods in the shortlist closes the gap with the tested portions. Try a lower "
                       "goal, a higher weight or calorie limit, more food groups, or allowing more foods.")
        else:
            st.divider()
            st.subheader(f"Best sets of 1–{max_foods} foods to add" if max_foods > 1 else "Best single foods to add")
            st.caption(f"Every set from a shortlist of {pool_size} foods was tested at "
                       f"{PORTIONS[unit][0]}–{PORTIONS[unit][-1]} {unit} per food, in {PORTIONS[unit][0]} {unit} steps (never more than three typical servings of one food). "
                       "Click a row for details. Cost shows – when a food has no USDA price.")
            event = st.dataframe(result.drop(columns=["_codes", "_grams", "Food groups"]).head(10), hide_index=True,
                                 use_container_width=True, on_select="rerun", selection_mode="single-row",
                                 column_config={
                                     "Foods to add": st.column_config.TextColumn(width="large"),
                                     "Mean commonness (0-100)": st.column_config.ProgressColumn(
                                         "Commonness", format="%d", min_value=0, max_value=100),
                                     "Est. cost (USD)": st.column_config.TextColumn("Cost"),
                                     "Total weight": st.column_config.NumberColumn(
                                         f"Weight ({unit})", format="%d" if unit == "g" else "%.0f"),
                                     "Fiber (g)": st.column_config.NumberColumn(format="%.1f"),
                                     "Calories (kcal)": st.column_config.NumberColumn("Calories", format="%d")})
            chosen = result.iloc[event.selection.rows[0] if event.selection.rows else 0]
            chosen_fiber = float(chosen["Fiber (g)"])
            foods, nutrients = combo_details(df, chosen["_codes"], chosen["_grams"])
            foods["source"] = "Added"
            plate = pd.concat([have.assign(source="Yours", cost_usd=have.price_usd_per_100g * have.grams / 100),
                               foods], ignore_index=True)

            st.divider()
            st.subheader("Selected set with your foods" if len(have) else "Selected set")
            c1, c2, c5, c3, c4 = st.columns(5)
            total = have_fiber + chosen_fiber
            c1.metric("Total fiber", f"{total:.1f} g", f"{total - goal:+.1f} g vs goal")
            c2.metric("Added weight", fmt_amount(sum(chosen["_grams"])))
            c5.metric("Added calories", f"{chosen['Calories (kcal)']:.0f} kcal")
            c3.metric("Commonness of added foods", f"{chosen['Mean commonness (0-100)']:.0f} / 100")
            priced = foods.cost_usd.notna()
            if priced.all():
                c4.metric("Cost of added foods", f"${foods.cost_usd.sum():.2f}")
            elif priced.any():
                c4.metric("Cost of added foods", f"${foods.cost_usd.sum():.2f} +",
                          f"{(~priced).sum()} food without a USDA price", delta_color="off")
            else:
                c4.metric("Cost of added foods", "no USDA price")
            left, right = st.columns([3, 2])
            plate["label"] = plate.grams.map(fmt_amount) + " " + plate.short_name
            plate["amount"] = amount(plate.grams).round(1)
            with left:
                bars = alt.Chart(plate).mark_bar().encode(
                    x=alt.X("fiber_g:Q", title="Fiber contributed (g)"),
                    y=alt.Y("label:N", sort="-x", title=None, axis=alt.Axis(labelLimit=320)),
                    color=alt.Color("source:N", title=None, scale=SOURCE_COLORS, legend=alt.Legend(orient="bottom")),
                    tooltip=[alt.Tooltip("Food_Description_EN", title="CNF name"),
                             alt.Tooltip("amount:Q", title=f"Amount ({unit})"),
                             alt.Tooltip("fiber_g:Q", format=".1f", title="Fiber (g)")])
                st.altair_chart(bars, use_container_width=True)
            with right:
                st.dataframe(plate.assign(cost=plate.cost_usd.map(money))[["short_name", "amount", "fiber_g", "cost"]]
                             .rename(columns={"short_name": "Food", "amount": unit, "fiber_g": "Fiber (g)", "cost": "Cost"}),
                             hide_index=True, use_container_width=True,
                             column_config={unit: st.column_config.NumberColumn(format="%.0f" if unit == "g" else "%.1f"),
                                            "Fiber (g)": st.column_config.NumberColumn(format="%.1f")})
            with st.expander("Details: nutrients of the whole plate, recipe counts, price sources"):
                d1, d2 = st.columns([3, 2])
                d1.dataframe(foods.assign(cost_usd=foods.cost_usd.map(money))[[
                    "Food_Description_EN", "fiber_per_100g", "recipe_count", "group_common", "price_source"]].rename(columns={
                    "Food_Description_EN": "Added food (CNF name)", "fiber_per_100g": "Fiber per 100 g",
                    "recipe_count": "FNDDS recipes", "group_common": "Commonness (0-100)",
                    "price_source": "Price taken from"}), hide_index=True, use_container_width=True,
                    column_config={"Commonness (0-100)": st.column_config.NumberColumn(format="%.0f"),
                                   "Fiber per 100 g": st.column_config.NumberColumn(format="%.1f")})
                _, nutrients = combo_details(df, tuple(plate.Food_Code), tuple(plate.grams))
                d2.dataframe(nutrients, hide_index=True, use_container_width=True)
                st.caption("Nutrients from CNF values per 100 g; 'not available' means CNF has no value for at least "
                           "one food. Costs use U.S. average retail prices (USDA ERS) per edible weight.")

if show_health:
    with tabs["Health estimate (optional)"]:
        st.subheader("What is a higher fiber intake associated with?")
        st.warning("Population averages from observational studies, applied to the numbers you type. "
                   "It is not a prediction for one person and not medical advice.")
        a, b, c, d = st.columns(4)
        age = a.number_input("Age", 19, 90, 30)
        sex = b.selectbox("Sex (for the recommended intake)", ["Female", "Male"])
        current = c.number_input("Fiber you eat now (g/day)", 0.0, 60.0, 15.0, 1.0,
                                 help="Average adults in Canada and the U.S. eat roughly 15-17 g/day.")
        added = d.number_input("Fiber you would add (g/day)", 0.0, 40.0,
                               float(min(chosen_fiber or gap or goal, 40.0)), 1.0,
                               help="Starts at the fiber in the set selected on the first tab.")
        target = recommended_fiber(age, sex)
        new_total = current + added
        m1, m2, m3 = st.columns(3)
        m1.metric("Recommended intake (Adequate Intake)", f"{target} g/day")
        m2.metric("Your new total", f"{new_total:.0f} g/day", f"{new_total - target:+.0f} g vs recommended")
        m3.metric("Share of the gap closed", "no gap" if current >= target
                  else f"{min(100, 100 * added / (target - current)):.0f}%")

        est = pd.DataFrame([
            {"Outcome": name, "change": 100 * (rr ** (added / 8) - 1),
             "low": 100 * (lo ** (added / 8) - 1), "high": 100 * (hi ** (added / 8) - 1)}
            for name, (rr, lo, hi) in FIBER_RR_PER_8G.items()])
        y_axis = alt.Y("Outcome:N", title=None, sort=None, axis=alt.Axis(labelLimit=220))
        bars = alt.Chart(est).mark_bar(color="#3D9970", size=22).encode(
            y=y_axis, x=alt.X("change:Q", title="Change in relative risk (%)"),
            tooltip=["Outcome", alt.Tooltip("change:Q", format=".1f", title="Central estimate (%)"),
                     alt.Tooltip("low:Q", format=".1f", title="95% CI low"),
                     alt.Tooltip("high:Q", format=".1f", title="95% CI high")])
        ci = alt.Chart(est).mark_rule(color="black", strokeWidth=2).encode(
            y=alt.Y("Outcome:N", title=None, sort=None, bandPosition=0.5), x="low:Q", x2="high:Q")
        st.altair_chart((bars + ci).properties(height=alt.Step(40)), use_container_width=True)
        st.markdown(
            f"**How this is calculated.** Reynolds et al. (2019) pooled prospective cohort studies and report a "
            f"risk ratio for every 8 g/day more fiber. The app applies it as a log-linear dose-response: "
            f"RR = RR₈ ^ ({added:.0f} / 8). Bars are the central estimate and the black lines are the published "
            f"95% confidence intervals. Age and sex only set the recommended intake; the published model has no "
            f"age or health-status term, so the app does not pretend to adjust for them.")
        if new_total > 35:
            st.info("Most study participants ate less than about 35 g/day, so estimates above that are extrapolation.")

        st.subheader("Size comparison with one less healthy choice")
        if unit == "g":
            meat = st.slider("Processed meat you eat (g/day; 50 g is about 2 slices of ham or one hot dog)",
                             0, 150, 50, 10)
        else:
            meat = G_PER_OZ * st.slider("Processed meat you eat (oz/day; 1.75 oz is about 2 slices of ham or "
                                        "one hot dog)", 0.0, 5.5, 2.0, 0.25)
        rr_meat = PROCESSED_MEAT_RR_PER_50G ** (meat / 50)
        rr_fiber = FIBER_RR_PER_8G["Colorectal cancer"][0] ** (added / 8)
        need = 8 * np.log(rr_meat) / -np.log(FIBER_RR_PER_8G["Colorectal cancer"][0])
        x, y, z = st.columns(3)
        x.metric("Colorectal cancer RR, processed meat", f"{rr_meat:.2f}")
        y.metric("Colorectal cancer RR, added fiber", f"{rr_fiber:.2f}")
        z.metric("Fiber with an equal-size association", f"{need:.0f} g/day")
        st.caption("Both numbers are associations for colorectal cancer from separate meta-analyses (Chan et al. 2011; "
                   "Reynolds et al. 2019). Putting them side by side compares their size. It does not show that fiber "
                   "cancels the effect of processed meat in the same person.")

with tabs["Explore foods"]:
    st.subheader("Fiber density and commonness do not go together")
    view = eligible_foods(df, groups, avoid)
    main = representatives(view)                        # one point per food (its main form)
    rho = main[["fiber_per_100g", "group_common"]].corr(method="spearman").iloc[0, 1]
    st.altair_chart(alt.Chart(main).mark_circle(size=50, opacity=0.6).encode(
        x=alt.X("group_common:Q", title="Commonness score (0 = no FNDDS recipe link found)"),
        y=alt.Y("fiber_per_100g:Q", title="Fiber (g per 100 g)"),
        color=alt.Color("category:N", title="Food group", scale=GROUP_COLORS),
        tooltip=[alt.Tooltip("short_name", title="Food"), "category", "fiber_per_100g",
                 alt.Tooltip("group_common:Q", title="Commonness", format=".0f")],
    ).interactive(), use_container_width=True)
    st.info(f"Each point is one food in its main form ({len(main)} foods from {len(view)} CNF entries). "
            f"The rank correlation between fiber density and commonness is {rho:.2f}. "
            "The highest-fiber entries sit on the left: foods that recipes rarely use. Sorting by fiber alone "
            "therefore gives impractical suggestions. Hover a point to see the food.")

    st.subheader("Most common foods that are also good fiber sources")
    min_fiber = st.slider("Minimum fiber (g per 100 g)", 1.0, 15.0, 4.0, 0.5)
    top = (main[main.fiber_per_100g >= min_fiber].sort_values(["recipe_count", "fiber_per_100g"], ascending=False)
           .drop_duplicates("head_name").head(15))
    st.altair_chart(alt.Chart(top).mark_bar().encode(
        x=alt.X("recipe_count:Q", title="FNDDS recipes that use this food"),
        y=alt.Y("short_name:N", sort="-x", title=None, axis=alt.Axis(labelLimit=380)),
        color=alt.Color("category:N", title="Food group", scale=GROUP_COLORS),
        tooltip=[alt.Tooltip("Food_Description_EN", title="CNF name"), "fiber_per_100g", "recipe_count"]),
        use_container_width=True)

    priced = view.dropna(subset=["price_usd_per_100g"]).copy()
    priced["usd_per_10g_fiber"] = priced.price_usd_per_100g / priced.fiber_per_100g * 10
    priced["price_shown"] = priced.price_usd_per_100g * PRICE_FACTOR
    st.subheader("Cheapest ways to get 10 g of fiber")
    cheap = priced.sort_values("usd_per_10g_fiber").drop_duplicates("head_name").head(15)
    st.altair_chart(alt.Chart(cheap).mark_bar().encode(
        x=alt.X("usd_per_10g_fiber:Q", title="USD for the amount of food that gives 10 g fiber"),
        y=alt.Y("short_name:N", sort="x", title=None, axis=alt.Axis(labelLimit=380)),
        color=alt.Color("category:N", title="Food group", scale=GROUP_COLORS),
        tooltip=[alt.Tooltip("Food_Description_EN", title="CNF name"), "price_source",
                 alt.Tooltip("price_shown:Q", format="$.2f", title=f"Price per {PRICE_UNIT}"),
                 "fiber_per_100g"]), use_container_width=True)
    st.caption(f"Prices exist for {len(priced)} of {len(view)} CNF entries shown ({len(priced) / len(view):.0%}). "
               "Cooked dried beans dominate because the USDA yield factor counts the water they absorb.")

    st.subheader("Look up one food")
    names_sorted = main.sort_values("display_name")
    l1, l2 = st.columns(2)
    base = l1.selectbox("Food", names_sorted.base_food, format_func=dict(zip(main.base_food, main.display_name)).get)
    forms = view[view.base_food == base].sort_values("form_rank")
    code = l2.selectbox("Form", forms.Food_Code, format_func=dict(zip(forms.Food_Code, forms.Food_Description_EN)).get)
    row = forms[forms.Food_Code == code].iloc[0]
    a, b, c, d, e = st.columns(5)
    a.metric("Fiber per 100 g", f"{row.fiber_per_100g:.1f} g")
    b.metric("FNDDS recipes", int(row.recipe_count))
    c.metric("Commonness", f"{row.commonness_pct:.0f} / 100")
    d.metric("On midterm keyword list", "Yes" if row.is_common_example else "No")
    e.metric(f"Price per {PRICE_UNIT}",
             "n/a" if pd.isna(row.price_usd_per_100g) else f"${row.price_usd_per_100g * PRICE_FACTOR:.2f}")
    st.write("**Matched FNDDS ingredients:** " + (row.fndds_matches or "none (score is 0)"))

with tabs["Does the score work?"]:
    best_tau = eval_table.best_tau.iloc[0]
    st.subheader("Is the recipe-based score better than the midterm keyword list?")
    st.markdown(
        "**Test.** For foods with an exact USDA code link, the exact FNDDS recipe count is the reference. "
        "The name-matching score is recomputed with each food's own code hidden, so it can only find the food "
        "through other descriptions. The similarity cut-off was chosen on one random half of these foods; the "
        "rank correlation below is measured on the other half.")
    show = eval_table.drop(columns="best_tau").rename(columns={
        "method": "Method", "coverage": "Foods with a non-zero score",
        "spearman_test_half": "Rank correlation with recipe count (held-out half)",
        "auc_common_food": "AUC: finds foods used in ≥10 recipes"})
    table = show.copy()
    table[show.columns[1]] = show[show.columns[1]].map("{:.0%}".format)
    for c in show.columns[2:]:   # the exact-code row is the reference itself, so it has no score
        table[c] = show[c].map(lambda v: "reference" if pd.isna(v) else f"{v:.2f}")
    st.dataframe(table, hide_index=True, use_container_width=True,
                 column_config={"Method": st.column_config.TextColumn(width="large")})
    long = show.dropna().melt("Method", show.columns[2:].tolist(), var_name="Metric", value_name="Value")
    long["Method"] = long.Method.str.replace(r" \(.*", "", regex=True)
    method_colors = alt.Scale(domain=["Midterm keyword list", "TF-IDF without head-word rule", "TF-IDF + head-word rule"],
                              range=["#9AA5A0", "#8FC1A9", "#1F6B4F"])
    left, right = st.columns(2)
    for metric, domain in [(show.columns[2], [0, 0.5]), (show.columns[3], [0.5, 0.7])]:
        left.altair_chart(alt.Chart(long[long.Metric == metric], title=alt.Title(metric, fontSize=13)).mark_bar(
            clip=True).encode(
            x=alt.X("Value:Q", title=None, scale=alt.Scale(domain=domain)),
            y=alt.Y("Method:N", title=None, sort=method_colors.domain, axis=alt.Axis(labelLimit=220)),
            color=alt.Color("Method:N", legend=None, scale=method_colors),
            tooltip=["Method", alt.Tooltip("Value:Q", format=".2f")]).properties(height=alt.Step(30)),
            use_container_width=True)
    left.caption("AUC axis starts at 0.5 (random guessing).")
    right.altair_chart(alt.Chart(tau_table.rename(columns={
        "spearman_half_A": "Rank correlation (selection half)", "coverage_all_foods": "Share of foods scored"})
        .melt("tau", ["Rank correlation (selection half)", "Share of foods scored"])).mark_line(point=True).encode(
        x=alt.X("tau:Q", title="TF-IDF cosine cut-off (tau)"), y=alt.Y("value:Q", title=None),
        color=alt.Color("variable:N", title=None, legend=alt.Legend(orient="bottom", labelLimit=260),
                        scale=alt.Scale(range=["#1F6B4F", "#8FC1A9"]))).properties(height=300),
        use_container_width=True)
    right.caption(f"A lower cut-off links more foods but with worse matches. tau = {best_tau} was chosen.")
    base_row, new_row = eval_table.iloc[0], eval_table.iloc[-1]
    st.info(f"The keyword list barely tracks recipe use (rank correlation {base_row.spearman_test_half:.2f}, AUC "
            f"{base_row.auc_common_food:.2f}; 0.50 is random). Name matching reaches {new_row.spearman_test_half:.2f} "
            f"and {new_row.auc_common_food:.2f} without seeing the food's own code. With exact links added back, "
            f"{np.mean(df.recipe_count > 0):.0%} of foods get a score instead of {np.mean(df.recipe_count_exact > 0):.0%}. "
            "Better than the baseline, but still a weak-to-moderate signal.")

    st.subheader("Where it fails")
    cases = df[df.Food_Description_EN.isin([
        "Banana, raw", "Peas and onions, frozen, unprepared", "Avocado, raw, california",
        "Radish, oriental (daikon), raw", "Sugar-apple, raw", "Lime, raw", "Ginger root, pickled, canned, with artificial sweetener"])]
    st.dataframe(cases[["Food_Description_EN", "recipe_count_exact", "recipe_count", "fndds_matches"]].rename(columns={
        "Food_Description_EN": "CNF food", "recipe_count_exact": "Recipes (exact code)",
        "recipe_count": "Recipes (final score)", "fndds_matches": "Top matched FNDDS ingredients"}),
        hide_index=True, use_container_width=True)
    st.markdown(
        "The first version (plain TF-IDF, third row of the table) made two kinds of mistakes: **shared words, "
        "different food** (banana matched *banana pepper*, sugar apple matched *apple*) and **mixed foods "
        "inheriting one ingredient** (*peas and onions* got the onion count). The final version only keeps a "
        "match when the first word of the food name appears in the ingredient's name, which fixes these. "
        "Remaining failures:\n"
        "- **Common as a seasoning, not as a fiber source:** lime, garlic, ginger and cilantro score high because "
        "recipes use a little of them. The app keeps them out of suggestions with a seasoning rule.\n"
        "- **Varietal names:** *avocado, california* scores far below plain avocado.\n"
        "- **The fix has a cost:** *peas and onions* now gets 0 instead of the onion count, so mixed foods are unknown.\n"
        "- **No match at all:** foods FNDDS names differently (daikon radish) get 0, which means unknown, not rare.")

with tabs["Which foods to suggest"]:
    sres, spred = load_csv("suitability_model_results.csv"), load_csv("suitability_predictions.csv")
    reviewer = sres.best_model.iloc[0]
    st.subheader("Is this a food you eat a portion of, or a seasoning / dried ingredient?")
    st.markdown(
        "Spices, herbs, garlic, citrus, pickles, powders and dried ingredients should not be suggested as "
        "100 g portions. Keyword rules (midterm rule + a new seasoning rule) label them, but rules only catch "
        "names they know. A classifier learns the same labels from things that are not the name: the **nutrient "
        "profile** (water, protein, fat, carbohydrate, fiber, energy, sodium, potassium) and **serving-size hints** "
        "from the CNF measure tables (reference serving in grams, e.g. 4 g for herbs vs 85 g for broccoli; "
        "smallest household measure; measured by teaspoon/tablespoon). Stratified 5-fold cross-validation.")
    left, right = st.columns([1, 1])
    left.dataframe(sres[["model", "auc", "precision", "recall", "f1"]].rename(columns={
        "model": "Model (predicts 'not a portion food')", "auc": "AUC", "precision": "Precision",
        "recall": "Recall", "f1": "F1"}).style.format({c: "{:.2f}" for c in ["AUC", "Precision", "Recall", "F1"]}),
        hide_index=True, use_container_width=True)
    plot = sres[~sres.model.str.startswith("Baseline")].copy()
    plot["features"] = np.select([plot.model.str.contains("name"), plot.model.str.contains("serving")],
                                 ["+ serving + name", "+ serving"], "nutrients only")
    right.altair_chart(alt.Chart(plot).mark_bar(clip=True).encode(
        x=alt.X("auc:Q", title="Cross-validated AUC (axis starts at 0.5 = random)", scale=alt.Scale(domain=[0.5, 1])),
        y=alt.Y("model:N", sort="-x", title=None, axis=alt.Axis(labelLimit=320)),
        color=alt.Color("features:N", title="Features", legend=alt.Legend(orient="bottom", labelLimit=200),
                        scale=alt.Scale(domain=["nutrients only", "+ serving", "+ serving + name"],
                                        range=["#9AA5A0", "#1F6B4F", "#8FC1A9"])),
        tooltip=["model", alt.Tooltip("auc:Q", format=".3f")]).properties(height=alt.Step(30)),
        use_container_width=True)
    st.info("Serving-size hints add the most: the random forest goes from AUC "
            f"{sres.set_index('model').auc['Random forest (nutrients)']:.2f} to "
            f"{sres.set_index('model').auc['Random forest (nutrients + serving)']:.2f}. Adding the name scores "
            "highest, but mostly because the labels come from name rules, so it relearns them. "
            f"The app therefore uses **{reviewer}** as a second opinion on the rules.")
    st.markdown(f"**How the app uses it.** A food the rules allow is dropped if the model's out-of-fold probability of "
                f"'not a portion food' is ≥ {REVIEW_HIGH}. A food the rules reject (not a seasoning) is restored if "
                f"it is ≤ {REVIEW_LOW}.")
    c1, c2 = st.columns(2)
    dropped = spred[spred.final_eligible & (spred.p_unsuitable >= REVIEW_HIGH)].sort_values("p_unsuitable", ascending=False)
    restored = spred[~spred.final_eligible & ~spred.is_seasoning & (spred.p_unsuitable < REVIEW_LOW)]
    cols = {"Food_Description_EN": "Food", "ref_serving_g": "Reference serving (g)", "water_g": "Water (g/100 g)",
            "p_unsuitable": "P(not a portion food)"}
    c1.markdown(f"**Rules missed, model drops ({len(dropped)})**")
    serving_cfg = {"Food": st.column_config.TextColumn(width="large"),
                   "Reference serving (g)": st.column_config.TextColumn(),
                   "Water (g/100 g)": st.column_config.NumberColumn(format="%.0f"),
                   "P(not a portion food)": st.column_config.NumberColumn(format="%.2f")}

    def serving_table(rows):
        out = rows[list(cols)].rename(columns=cols)
        out["Reference serving (g)"] = out["Reference serving (g)"].map(lambda v: "–" if pd.isna(v) else f"{v:.0f}")
        return out

    c1.dataframe(serving_table(dropped), hide_index=True, use_container_width=True, height=300, column_config=serving_cfg)
    c1.caption("Mostly dehydrated fruit, roasted soybeans, scallions, olives, nectars and meat substitutes.")
    c2.markdown(f"**Rules rejected, model restores ({len(restored)})**")
    c2.dataframe(serving_table(restored), hide_index=True, use_container_width=True, column_config=serving_cfg)
    c2.caption("Keyword errors: 'peel' in *orange with peel*, 'brine' in *corn, canned, brine pack* and 'dry' in "
               "*lima beans, dry, canned*.")
    st.warning("Limitation: the labels are rule labels, not checked by a person, so the model is judged by how well "
               "it reproduces imperfect rules. The disagreement lists above were read by hand and look reasonable, "
               "but a small hand-labelled test set would be the proper next step.")

with tabs["Predicting missing fiber"]:
    res, cvp = load_csv("fiber_model_results.csv"), load_csv("fiber_model_cv_predictions.csv")
    miss = load_csv("fiber_model_missing_estimates.csv")
    best_model = res.best_model.iloc[0]
    st.subheader("Can fiber be predicted from other nutrients?")
    st.markdown(
        f"{len(miss)} fruit, vegetable and legume entries in CNF have **no fiber value** and were dropped. "
        f"Protein, fat, carbohydrate, energy and water are reported for almost every food, so four models were "
        f"compared on the {int(res.n_foods.iloc[0]):,} foods with known fiber using 5-fold cross-validation.")
    left, right = st.columns([2, 3])
    left.dataframe(res[["model", "cv_rmse", "cv_mae", "cv_r2"]].rename(columns={
        "model": "Model", "cv_rmse": "CV RMSE (g)", "cv_mae": "CV MAE (g)", "cv_r2": "CV R²"})
        .style.format({"CV RMSE (g)": "{:.2f}", "CV MAE (g)": "{:.2f}", "CV R²": "{:.2f}"}),
        hide_index=True, use_container_width=True)
    left.altair_chart(alt.Chart(res).mark_bar().encode(
        x=alt.X("cv_rmse:Q", title="Cross-validated RMSE (g per 100 g)"),
        color=alt.condition(alt.datum.model == best_model, alt.value("#1F6B4F"), alt.value("#9AA5A0")),
        y=alt.Y("model:N", sort="x", title=None, axis=alt.Axis(labelLimit=200))).properties(height=alt.Step(30)),
        use_container_width=True)
    limit = float(max(cvp.fiber_g.max(), cvp.predicted_fiber_g.max()))
    right.altair_chart(
        alt.Chart(cvp).mark_circle(opacity=0.5).encode(
            x=alt.X("fiber_g:Q", title="Actual fiber (g per 100 g)"),
            y=alt.Y("predicted_fiber_g:Q", title=f"Predicted, held-out fold ({best_model})"),
            color=alt.Color("category:N", title="Food group", scale=GROUP_COLORS),
            tooltip=["Food_Description_EN", "fiber_g", alt.Tooltip("predicted_fiber_g:Q", format=".1f")])
        + alt.Chart(pd.DataFrame({"v": [0, limit]})).mark_line(strokeDash=[4, 4], color="gray").encode(x="v:Q", y="v:Q"),
        use_container_width=True)
    b0, b1 = res.iloc[0], res[res.model == best_model].iloc[0]
    st.info(f"{best_model} is best: RMSE {b1.cv_rmse:.2f} g vs {b0.cv_rmse:.2f} g for always guessing the mean "
            f"(R² {b1.cv_r2:.2f}). A typical error of {b1.cv_mae:.1f} g is large next to a median fiber of "
            f"{cvp.fiber_g.median():.1f} g, so the estimates below are shown for information only and are "
            "**not** used in the recommendations.")
    c1, c2 = st.columns(2)
    c1.markdown("**Largest errors (failure cases)**")
    worst = cvp.reindex(cvp.error_g.abs().sort_values(ascending=False).index).head(8)
    c1.dataframe(worst[["Food_Description_EN", "fiber_g", "predicted_fiber_g"]].rename(columns={
        "Food_Description_EN": "Food", "fiber_g": "Actual", "predicted_fiber_g": "Predicted"})
        .style.format({"Actual": "{:.1f}", "Predicted": "{:.1f}"}), hide_index=True, use_container_width=True)
    c1.caption("Almost all are dried or powdered foods, where little water leaves fiber and sugar hard to tell apart.")
    c2.markdown("**Estimated fiber for foods CNF leaves blank**")
    c2.dataframe(miss.sort_values("predicted_fiber_g", ascending=False)[
        ["Food_Description_EN", "category", "predicted_fiber_g"]].rename(columns={
        "Food_Description_EN": "Food", "category": "Group", "predicted_fiber_g": "Estimated fiber (g/100 g)"}),
        hide_index=True, use_container_width=True, height=320,
        column_config={"Food": st.column_config.TextColumn(width="medium"),
                       "Group": st.column_config.TextColumn(width="small"),
                       "Estimated fiber (g/100 g)": st.column_config.NumberColumn("Est. fiber (g/100 g)", format="%.1f")})

with tabs["Data, methods and limits"]:
    st.markdown(f"""
**Who it is for.** People who want more fiber from foods they would really buy and cook, not from the top of a nutrient table.

**Data.**
- Health Canada, *Canadian Nutrient File 2026*: one row = one food description, nutrients per 100 g. {len(df):,} fruit, vegetable and legume entries after cleaning, {int(df.suggestable.sum()):,} eligible for suggestions, which are {df[df.suggestable].base_food.nunique():,} distinct foods once forms (raw, cooked, frozen, canned, with or without salt/skin) are grouped.
- USDA, *FNDDS 2021–2023, Ingredients table*: one row = one ingredient of one recipe (about 18,600 rows).
- USDA Economic Research Service, *Fruit and Vegetable Prices*: average U.S. retail price and preparation yield for about 150 items.

**Data processing.** The final pipeline (`build_final_data.py`) rebuilds the table from the raw CNF files; it does not read the midterm output. Midterm code is reused only where the requirement is unchanged: the cleaning rule (missing fiber is unknown, so the food is dropped) and the dried-spice / peel / dry-staple rule.

**What is new since the midterm.**
1. A data-driven commonness score from FNDDS recipes replaces the hand-written keyword list. TF-IDF and cosine similarity link foods whose USDA codes do not match.
2. The score is validated against the keyword baseline on held-out foods, with failure cases.
3. A regression that predicts fiber from other nutrients, compared with a baseline by cross-validation.
4. The app starts from the foods and amounts you enter, computes the remaining fiber gap, and suggests foods to add by food group. The search tests every 1–3 food set in the shortlist (the midterm sampled triples at random) at 50, 100, 150 or 200 g per food (2, 4, 6 or 8 oz in imperial units) and never pairs two versions of the same food. Fiber and nutrients always stay in grams.
5. Forms of one food are grouped: preparation and packaging words are removed from the CNF name, and the first two remaining parts name the food ("Beans, kidney, dark red, mature seeds, boiled" → *Beans (kidney)*). Each food is shown once, in its main form (not dried; with skin; no added salt; raw for fruit and vegetables, cooked for beans, lentils, potatoes and other vegetables normally eaten cooked; then the form FNDDS recipes use most). Foods are ranked by the highest commonness among their forms; the other forms stay available under "Other forms".
6. A classifier (nutrients + CNF serving sizes) that reviews the keyword rules for spices, seasonings and dried ingredients.
7. Allergen and unwanted-food filters, nine more nutrients, price estimates, charts next to every result, and an optional health estimate from published dose-response results.

**Limits.** FNDDS describes U.S. survey recipes and ERS prices are U.S. averages, while nutrient values are Canadian. A commonness of 0 means no link was found, not that nobody eats the food.
Name matching makes the errors shown in the evaluation tab. Prices cover about half of the foods and use the nearest available form. Allergen flags are keyword matches. Portions are fixed steps.
The health tab applies population-level associations and cannot predict an individual's outcome.

**References.**
- Health Canada. Canadian Nutrient File, 2026 release.
- U.S. Department of Agriculture, Agricultural Research Service. Food and Nutrient Database for Dietary Studies 2021–2023.
- U.S. Department of Agriculture, Economic Research Service. Fruit and Vegetable Prices. https://www.ers.usda.gov/data-products/fruit-and-vegetable-prices
- Reynolds A, Mann J, Cummings J, Winter N, Mete E, Te Morenga L. Carbohydrate quality and human health: a series of systematic reviews and meta-analyses. *Lancet*. 2019;393(10170):434–445. doi:10.1016/S0140-6736(18)31809-9
- Chan DSM, Lau R, Aune D, et al. Red and processed meat and colorectal cancer incidence: meta-analysis of prospective studies. *PLoS One*. 2011;6(6):e20456. doi:10.1371/journal.pone.0020456
- Health Canada. Dietary Reference Intakes tables (Adequate Intake for total fibre).
""")
