# Fiber Intake Explorer

**CMSE 830 — Foundations of Data Science | Final Project | Fall 2026 | Yixiao Xiong**

A Streamlit app that helps people reach a fiber goal with fruits, vegetables and legumes they would actually buy and cook. You can enter what you are already eating (food + amount, in grams or ounces) or start from nothing to plan meal prep. The app computes the fiber still missing and suggests foods to add by food group, ordered from most to least commonly cooked.

**Live app:** <!-- paste the Streamlit Community Cloud link here -->

Not personal dietary advice.

## Intended user and question

People who want more fiber but find that "highest fiber per 100 g" lists are full of dried mushrooms, powders and spices. **Question:** which common foods, in what amounts, close my fiber gap?

## Data processing

The final pipeline (`src/build_final_data.py`) rebuilds the food table from the raw CNF 2026 files and does not read the midterm output. Midterm code is reused only where the requirement is the same:

- cleaning rule: fruit, vegetable and legume groups; drop foods with missing fiber or energy (missing means unknown, not zero); drop negative values;
- suitability rule (`src/food_features.py`): dried spices, peels, juices, powders, uncooked dry pulses and dehydrated vegetables are not suggested.

New steps: a seasoning rule (fresh herbs, garlic, ginger, citrus, pickles, hot peppers, seaweed), serving-size features from the CNF measure tables (joined by `Food_Code`, so no name matching), nine more nutrients, the FNDDS commonness score, allergen flags, prices, and grouping of the forms of one food (preparation words removed from the CNF name; `base_food`, `short_name`, `form_rank`). A classifier then reviews the keyword rules (below).

## What is new since the midterm

| Midterm | Final |
|---|---|
| Hand-written keyword list decides which foods are "common"; results look roughly alphabetical | **Commonness score from USDA FNDDS recipes**: how many survey recipes use the food. TF-IDF + cosine similarity links CNF foods to FNDDS ingredients when USDA codes do not match |
| No evaluation of the ranking | **Validation** against the keyword list on held-out foods (rank correlation, AUC, coverage), τ tuned on a separate half, ablation and failure cases |
| Keyword rules only decide what is a "portion food" | **Classifier** (random forest / MLP / logistic regression) on nutrient profile + CNF serving sizes reviews the rules: drops 11 rule-approved foods it is confident are not portion foods (dehydrated fruit, roasted soybeans, olives, scallions, papad, a nectar) and restores 3 keyword errors (orange with peel, corn in brine, canned dry lima beans) |
| Fiber and calories only | **Regression** predicting fiber from protein, fat, carbohydrate, energy and water (linear, ridge, random forest vs mean baseline, 5-fold CV) |
| Fixed goal, no starting foods, grams only | Optional "foods I already have" + amount; app computes the remaining gap. Metric (g) or imperial (oz) units. Optional limits on added weight and added calories; calories shown for every suggested set |
| Triples sampled at random; salted + unsalted versions of one food could appear together | Every 1–3 food set in the shortlist is tested; two versions of one food are never combined; at most three typical CNF servings of one food |
| Near-duplicate CNF entries (onion raw / frozen chopped / boiled with salt…) listed separately | Forms grouped: the 999 suggestable entries become 377 foods. Each food is shown once in its main form (raw fruit and vegetables, cooked beans, lentils, potatoes and other vegetables normally eaten cooked, with skin, no added salt, not dried); the other forms are one click away. Short names such as "Onion – raw", "Beans (black) – cooked" |
| No filters | Allergen filter (peanut, soy, lupin) and "foods I do not want" |
| Table only | Charts next to every result, nine more nutrients, **U.S. retail price** estimate (USDA ERS) |
| — | Optional health tab applying published dose-response results (Reynolds et al. 2019; Chan et al. 2011) |

## Data

| Source | One row is | Used for |
|---|---|---|
| Health Canada, *Canadian Nutrient File 2026* (`data/cnf_fcen_all-files-data_2026/`) | one food description, nutrients per 100 g | fiber, energy, nine other nutrients |
| USDA ARS, *FNDDS 2021–2023 Ingredients* (`data/2021-2023 FNDDS At A Glance - FNDDS Ingredients.xlsx`) | one ingredient of one recipe | commonness score |
| USDA ERS, *Fruit and Vegetable Prices* (`data/ers_fruit_vegetable_prices.csv`, 2023 data) | one item and market form | cost per edible 100 g |

`data/ers_fruit_vegetable_prices.csv` keeps the ERS price per pound and preparation yield factor, plus a `cnf_pattern` column (written by hand) that links each ERS item to CNF names.

## Run

```bash
pip install -r requirements.txt
python src/build_final_data.py   # raw CNF -> data/fiber_data_final.csv (+ commonness evaluation)
python src/suitability_model.py  # classifier -> data/suitability_*.csv
python src/fiber_model.py        # regression -> data/fiber_model_*.csv
streamlit run app.py
```

Or run `notebooks/final project analysis.ipynb` top to bottom (from the `notebooks/` folder): it does the same three steps cell by cell, writes the same CSVs and saves the figures to `figures/`.

The generated CSVs are committed, so `streamlit run app.py` works without the three pipeline steps. Re-running them gives identical files (fixed seeds). Streamlit 1.45 or newer is needed (pixel column widths).

## Files

```
Fiber Intake Explorer/
├── README.md
├── app.py                 # Streamlit app
├── requirements.txt
├── data/                  # raw CNF / FNDDS / ERS files + generated CSVs
├── notebooks/
│   └── final project analysis.ipynb   # final analysis: linking, validation, error analysis, classifier, regression
├── figures/               # figures saved by the analysis notebook
└── src/                   # data pipeline used by the notebook and the run steps above
    ├── build_final_data.py    # final data pipeline from raw CNF; commonness evaluation
    ├── commonness.py          # FNDDS loading, TF-IDF matching, recipe counts
    ├── food_features.py       # midterm food-form and practicality rules (still used for eligibility)
    ├── suitability_model.py   # classifier (script version of notebook sec. 6)
    └── fiber_model.py         # regression (script version of notebook sec. 7)
```

`.streamlit/config.toml` sets the app colour theme.

The midterm version of the project (app, cleaning/EDA notebook and its output CSVs) is kept in the git history under the tag [`midterm`](https://github.com/yixiao-xiong/Fiber-Intake-Explorer/tree/midterm).

## Main results

- Keyword list (midterm baseline): rank correlation with recipe use 0.16, AUC 0.56.
- TF-IDF name matching (own code hidden): rank correlation 0.40, AUC 0.65. Foods with a score: 63% (exact codes alone: 27%). On the 999 foods the app can suggest (same held-out half, notebook section 6): keyword list 0.27 / 0.63, name matching 0.48 / 0.70.
- Suitability classifier: random forest AUC 0.93 on nutrients alone, 0.97 with serving-size features (F1 0.85).
- Fiber regression: random forest CV RMSE 3.06 g vs 4.90 g for the mean baseline (R² 0.61). Errors are large for dried foods, so estimates are shown but not used for recommendations.

## Limitations

FNDDS and ERS describe the U.S.; CNF is Canadian. A commonness of 0 means no link was found, not that the food is rare. Prices cover about half of the foods and use the nearest available market form. Allergen flags are keyword matches. The health tab applies population-level associations from observational studies and cannot predict an individual's outcome.

## AI-use disclosure

AI-Use Disclosure

Level of AI use: Code generation, debugging, refinement, and presentation editing.
Tools used: Claude Opus 5.5 (Anthropic), ChatGPT 6.0 (OpenAI).

Background and My Contribution

This project builds on my midterm Fiber Intake Explorer. I developed the original data-cleaning rules, food_features.py, and the rule for down-weighting spices, dried goods, and herbs. For the final project, I identified limitations in the food ranking, determined the project objectives, selected the features and modeling approaches, and directed subsequent revisions.

AI Assistance

• Claude: Assisted with code implementation and refinement, including the CNF data pipeline, food grouping, TF-IDF ranking, regression and classification models, Streamlit interface, and deployment.
• ChatGPT: Assisted with Streamlit interface and deployment and presentation slide layout.

Verification

• Reran the entire notebook and checked its results against my report.
• Manually inspected food groups to verify the grouping rules.
• Compared the TF-IDF implementation with the code provided in the course materials.
• Reviewed the ranking results to assess whether everyday foods were appropriately prioritized.
• Tested the deployed Streamlit app, including the unit toggle and calorie cap.
• Used only publicly available CNF and FNDDS data.

Ownership and Interpretation

I made the final decisions regarding data processing, feature design, model selection, and application functionality. I requested revisions based on my evaluation of the results and rejected unnecessarily complex approaches. The report and video narration are in my own words.

## References

- Health Canada (2026). *Canadian Nutrient File*.
- U.S. Department of Agriculture, Agricultural Research Service (2024). *Food and Nutrient Database for Dietary Studies 2021–2023*.
- U.S. Department of Agriculture, Economic Research Service (2025). *Fruit and Vegetable Prices*. https://www.ers.usda.gov/data-products/fruit-and-vegetable-prices
- Reynolds A, Mann J, Cummings J, Winter N, Mete E, Te Morenga L (2019). Carbohydrate quality and human health: a series of systematic reviews and meta-analyses. *The Lancet* 393(10170):434–445. doi:10.1016/S0140-6736(18)31809-9
- Chan DSM, Lau R, Aune D, et al. (2011). Red and processed meat and colorectal cancer incidence: meta-analysis of prospective studies. *PLoS ONE* 6(6):e20456. doi:10.1371/journal.pone.0020456
- Pedregosa F, et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR* 12:2825–2830.
