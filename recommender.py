"""
Restaurant & Cafe recommender for Egypt.
Inputs : place_type, region, min/max budget (EGP), food_type, min rating
Output : top-N places ranked by a weighted score, together with the nearest
         metro station and its distance from the place (Greater Cairo only).
"""
import numpy as np
import pandas as pd

DATA_PATH = "restaurants_with_metro.csv"


def load_data(path: str = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    # Cafe vs Restaurant (the user can choose which one they want)
    df["place_type"] = np.where(df["food_type"] == "Coffee & Cafe", "Cafe", "Restaurant")
    # Bayesian-adjusted rating: a 5.0 from 3 reviews should not beat a 4.6 from 3000 reviews
    C = df["rating"].mean()            # average rating of the whole dataset
    m = 100                            # "confidence" threshold (reviews)
    v = df["reviews_count"]
    df["adj_rating"] = (v / (v + m)) * df["rating"] + (m / (v + m)) * C
    df["maps_link"] = ("https://www.google.com/maps/search/?api=1&query="
                       + df["latitude"].astype(str) + "," + df["longitude"].astype(str))
    df["metro_info"] = df.apply(metro_text, axis=1)
    return df


def metro_text(row) -> str:
    """Human-readable nearest metro station + distance, e.g. 'Sadat - 0.53 km'."""
    station = row.get("nearest_metro_station")
    if pd.isna(station) or station in ("", "None"):
        return "No metro nearby"
    km = float(row["distance_to_metro_km"])
    dist = f"{km * 1000:,.0f} m" if km < 1 else f"{km:.1f} km"
    return f"{station} - {dist}"


def _budget_fit(df, lo, hi):
    """1.0 = the place's whole price range is inside the user's budget,
       0.0 = no overlap. In between = share of the place's range that fits."""
    overlap = (np.minimum(df["max_price"], hi) - np.maximum(df["min_price"], lo)).clip(lower=0)
    width = (df["max_price"] - df["min_price"]).replace(0, 1)
    return overlap / width


def recommend(df, region="Any", place_type="Any", food_type="Any",
              min_budget=0, max_budget=10_000, min_rating=0.0, top_n=10,
              weights=(0.50, 0.20, 0.30)):
    """weights = (rating, popularity, budget_fit)"""
    w_rate, w_pop, w_budget = weights
    res = df.copy()

    # ---- hard filters ----
    if region != "Any":
        res = res[res["region"] == region]
    if place_type != "Any":
        res = res[res["place_type"] == place_type]
    if food_type != "Any":
        res = res[res["food_type"] == food_type]
    res = res[res["rating"] >= min_rating]
    # keep places whose price range overlaps the user's budget
    res = res[(res["min_price"] <= max_budget) & (res["max_price"] >= min_budget)]
    if res.empty:
        return res

    # ---- scoring ----
    rating_score = (res["adj_rating"] - 1) / 4                       # 0..1
    pop = np.log1p(res["reviews_count"])
    pop_score = (pop - pop.min()) / (pop.max() - pop.min() + 1e-9)   # 0..1
    budget_score = _budget_fit(res, min_budget, max_budget)          # 0..1
    res = res.assign(score=(w_rate * rating_score + w_pop * pop_score + w_budget * budget_score).round(4))

    cols = ["name", "place_type", "food_type", "region", "rating", "reviews_count",
            "min_price", "max_price", "nearest_metro_station", "distance_to_metro_km",
            "access_by_metro", "metro_info", "score", "maps_link"]
    res = res.sort_values("score", ascending=False)
    # same name + same region (e.g. duplicate listings of one place) -> keep the best one
    res = res.assign(_key=res["name"].str.lower().str.replace(r"[^a-z0-9]", "", regex=True) + "|" + res["region"])
    res = res.drop_duplicates("_key")
    return res.head(top_n)[cols].reset_index(drop=True)


def recommend_with_fallback(df, **kw):
    """If nothing matches, relax the filters step by step and say what was relaxed."""
    out = recommend(df, **kw)
    if not out.empty:
        return out, "Exact match"
    steps = [("rating lowered by 0.3", dict(min_rating=max(kw.get("min_rating", 0) - 0.3, 0))),
             ("budget widened by 25%", dict(min_budget=kw.get("min_budget", 0) * 0.75,
                                            max_budget=kw.get("max_budget", 10_000) * 1.25)),
             ("food_type ignored", dict(food_type="Any"))]
    k = dict(kw); notes = []
    for note, change in steps:
        k.update(change); notes.append(note)
        out = recommend(df, **k)
        if not out.empty:
            return out, "No exact match - relaxed: " + ", ".join(notes)
    return out, "No results"


if __name__ == "__main__":
    data = load_data()
    result, msg = recommend_with_fallback(data, region="Greater Cairo & Giza", place_type="Restaurant",
                                          food_type="Seafood", min_budget=400, max_budget=900, min_rating=4.0)
    print(msg); print(result.drop(columns=["maps_link", "metro_info"]).to_string())
