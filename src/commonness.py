"""Data-driven commonness score for CNF foods, built from USDA FNDDS recipe ingredients.

Idea: a food that shows up as an ingredient in many FNDDS recipes is a food people
actually cook with. CNF and FNDDS share USDA codes for only some foods, so the score
combines (1) exact USDA code links and (2) TF-IDF cosine matching of the food
descriptions, so different preparation states of the same food share recipes.
"""
import re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Preparation / packaging words are removed so that "Onion, raw" and
# "Onions, cooked, boiled" are described by the same food words.
PREP_WORDS = {
    "raw", "boiled", "drained", "cooked", "without", "with", "salt", "added", "canned",
    "frozen", "fresh", "solids", "and", "liquids", "fat", "ns", "as", "to", "form", "type",
    "heavy", "light", "syrup", "pack", "juice", "water", "mature", "seeds", "sprouted",
    "unprepared", "prepared", "whole", "sliced", "chopped", "flesh", "skin", "year", "round",
    "average", "from", "made", "or", "of", "in", "no", "not", "the", "regular", "stir",
    "fried", "baked", "microwaved", "peeled", "unpeeled", "dry", "dried", "cut", "kernels",
    "off", "cob", "immature", "ripe", "sweetened", "unsweetened", "heated", "unheated",
    "sulphured", "sulfured", "uncooked", "stewed", "sugar", "halves", "steamed", "roasted",
    "includes", "foods", "food", "for", "usda", "distribution", "program", "all", "varieties",
    "commercial", "home", "extra", "pared", "unpared",
}


def normalize(text, segments=None):
    """Lowercase, keep letters, and strip simple plural endings (onions -> onion).
    segments=k keeps only the first k comma-separated parts of the description."""
    s = re.sub(r"\(.*?\)", " ", str(text).lower())
    if segments:
        s = ",".join(s.split(",")[:segments])
    s = re.sub(r"[^a-z ,]", " ", s)
    words = []
    for w in re.split(r"[ ,]+", s):
        if len(w) < 2:
            continue
        if len(w) > 3:
            w = re.sub(r"ies$", "y", w)
            w = re.sub(r"oes$", "o", w)
            w = re.sub(r"(?<!s)s$", "", w)
        words.append(w)
    return " ".join(words)


def is_produce_code(code):
    """USDA SR fruit (9xxx), vegetable (11xxx), legume (16xxx) codes and the
    matching 8-digit FNDDS food codes (6..., 7..., 41...)."""
    code = int(code)
    if code < 10_000_000:
        return 9000 <= code <= 9999 or 11000 <= code <= 11999 or 16000 <= code <= 16999
    s = str(code)
    return s[0] in "67" or s[:2] == "41"


def load_fndds_ingredients(path):
    """One row per FNDDS ingredient, with the set of recipe (food) codes that use it."""
    raw = pd.read_excel(path, header=1)
    raw = raw[raw["Ingredient code"].map(is_produce_code)]
    ing = (raw.groupby(["Ingredient code", "Ingredient description"])["Food code"]
              .apply(lambda s: frozenset(s)).reset_index(name="recipes"))
    ing["n_recipes"] = ing["recipes"].map(len)
    return ing


def similarity_matrix(cnf_desc, ing_desc, segments=None, head_rule=True):
    """TF-IDF (unigram + bigram) cosine similarity, CNF foods x FNDDS ingredients.
    With head_rule, pairs that fail head_word_mask get similarity 0."""
    a = cnf_desc.map(lambda t: normalize(t, segments))
    b = ing_desc.map(lambda t: normalize(t, segments))
    vec = TfidfVectorizer(ngram_range=(1, 2), stop_words=sorted(PREP_WORDS), sublinear_tf=True)
    vec.fit(pd.concat([a, b]))
    S = cosine_similarity(vec.transform(a), vec.transform(b))
    return S * head_word_mask(cnf_desc, ing_desc) if head_rule else S


def head_word_mask(cnf_desc, ing_desc):
    """True where the first word of the CNF food name also appears in the first comma
    segment of the FNDDS ingredient. Added after the error analysis: it stops
    "Sugar-apple" matching "Apples", "Peas and onions" matching "Onions" and
    "Banana" matching "Pepper, banana"."""
    def head_tokens(text):
        return normalize(str(text).split(",")[0]).split()
    first = [(head_tokens(t) or [""])[0] for t in cnf_desc]
    ing_heads = [set(head_tokens(t)) for t in ing_desc]
    return np.array([[f in h for h in ing_heads] for f in first])


def recipe_counts(cnf, ing, S, tau, use_exact=True, leave_own_code_out=False):
    """Number of distinct FNDDS recipes that use this food (exact code and/or text match).

    leave_own_code_out=True hides the food's own USDA code: used for validation, so
    the text method is scored only on recipes it found through *other* descriptions.
    """
    codes = ing["Ingredient code"].to_numpy()
    recipes = ing["recipes"].to_numpy()
    own = cnf["USDA_NDB_Code"].to_numpy()
    out, matched = [], []
    for i in range(len(cnf)):
        js = set(np.flatnonzero(S[i] >= tau))
        if use_exact and not leave_own_code_out:
            js |= set(np.flatnonzero(codes == own[i]))
        if leave_own_code_out:
            js = {j for j in js if codes[j] != own[i]}
        r = frozenset().union(*[recipes[j] for j in js]) if js else frozenset()
        out.append(len(r))
        matched.append(sorted(js, key=lambda j: -S[i, j]))
    return np.array(out), matched


def exact_counts(cnf, ing):
    lookup = dict(zip(ing["Ingredient code"], ing["n_recipes"]))
    return cnf["USDA_NDB_Code"].map(lookup).fillna(0).astype(int).to_numpy()


def add_commonness(cnf, fndds_path, tau=0.5, head_rule=True):
    """Attach recipe_count, commonness_pct (0-100 percentile) and example matches."""
    ing = load_fndds_ingredients(fndds_path)
    S = similarity_matrix(cnf["Food_Description_EN"], ing["Ingredient description"], head_rule=head_rule)
    counts, matched = recipe_counts(cnf, ing, S, tau)
    out = cnf.copy()
    out["recipe_count_exact"] = exact_counts(cnf, ing)
    out["recipe_count"] = counts
    # Percentile of log counts; foods with no recipe link get 0.
    score = np.log1p(counts)
    out["commonness_pct"] = np.where(counts > 0, pd.Series(score).rank(pct=True).to_numpy() * 100, 0).round(1)
    names = ing["Ingredient description"].to_numpy()
    out["fndds_matches"] = [" | ".join(names[j] for j in js[:3]) for js in matched]
    return out, ing, S
