"""Egypt Restaurant & Cafe Recommender - card layout, EGP/USD budget, group size, nearest metro station."""
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Egypt Restaurant & Cafe Recommender", page_icon="🍽️", layout="wide")


# ================================================================ data
def find_csv() -> Path:
    folder = Path(__file__).resolve().parent
    csvs = sorted(folder.glob("*.csv"))
    if not csvs:
        st.error("No CSV file found next to app.py. Upload restaurants_with_metro.csv to the same folder.")
        st.stop()
    preferred = [p for p in csvs if "restaurants_with_metro" in p.name.lower()]
    return (preferred or csvs)[0]


@st.cache_data
def load_data() -> pd.DataFrame:
    df = pd.read_csv(find_csv())
    df["place_type"] = np.where(df["food_type"] == "Coffee & Cafe", "Cafe", "Restaurant")
    C, m, v = df["rating"].mean(), 100, df["reviews_count"]
    df["adj_rating"] = (v / (v + m)) * df["rating"] + (m / (v + m)) * C      # Bayesian-adjusted rating
    df["maps_link"] = ("https://www.google.com/maps/search/?api=1&query="
                       + df["latitude"].astype(str) + "," + df["longitude"].astype(str))
    return df


def metro_text(row) -> str:
    """Nearest metro station + distance, e.g. 'Sadat - 530 m'. Only Greater Cairo has a metro."""
    station = row.get("nearest_metro_station")
    if pd.isna(station) or station in ("", "None"):
        return "No metro nearby (outside Cairo/Giza)"
    km = float(row["distance_to_metro_km"])
    dist = f"{km * 1000:,.0f} m" if km < 1 else f"{km:.1f} km"
    return f"{station} - {dist}"


# ================================================================ recommender
def budget_fit(df, lo, hi):
    overlap = (np.minimum(df["max_price"], hi) - np.maximum(df["min_price"], lo)).clip(lower=0)
    return overlap / (df["max_price"] - df["min_price"]).replace(0, 1)


def recommend(df, region, place_type, food_type, pp_min, pp_max, min_rating, top_n, weights=(0.50, 0.20, 0.30)):
    """pp_min / pp_max = budget PER PERSON in EGP."""
    w_rate, w_pop, w_budget = weights
    res = df
    if region != "Any":
        res = res[res["region"] == region]
    if place_type != "Any":
        res = res[res["place_type"] == place_type]
    if food_type != "Any":
        res = res[res["food_type"] == food_type]
    res = res[(res["rating"] >= min_rating) & (res["min_price"] <= pp_max) & (res["max_price"] >= pp_min)]
    if res.empty:
        return res
    pop = np.log1p(res["reviews_count"])
    score = (w_rate * (res["adj_rating"] - 1) / 4
             + w_pop * (pop - pop.min()) / (pop.max() - pop.min() + 1e-9)
             + w_budget * budget_fit(res, pp_min, pp_max))
    res = res.assign(score=score.round(4)).sort_values("score", ascending=False)
    key = res["name"].str.lower().str.replace(r"[^a-z0-9]", "", regex=True) + "|" + res["region"]
    return res.loc[~key.duplicated()].head(top_n).reset_index(drop=True)


def recommend_with_fallback(df, **kw):
    out = recommend(df, **kw)
    if not out.empty:
        return out, "Exact match"
    steps = [("rating lowered by 0.3", dict(min_rating=max(kw["min_rating"] - 0.3, 0))),
             ("budget widened by 25%", dict(pp_min=kw["pp_min"] * 0.75, pp_max=kw["pp_max"] * 1.25)),
             ("food type ignored", dict(food_type="Any"))]
    notes = []
    for note, change in steps:
        kw.update(change); notes.append(note)
        out = recommend(df, **kw)
        if not out.empty:
            return out, "No exact match - relaxed: " + ", ".join(notes)
    return out, "No results"


# ================================================================ helpers
def money(egp: float, currency: str, rate: float) -> str:
    """Format an EGP amount in the currency chosen by the user."""
    if currency == "USD":
        usd = egp / rate
        return f"${usd:,.1f}" if usd < 100 else f"${usd:,.0f}"
    return f"{egp:,.0f} EGP"


def money_range(lo, hi, currency, rate):
    return f"{money(lo, currency, rate)} – {money(hi, currency, rate)}"


def render_card(row, persons, currency, rate):
    other = "EGP" if currency == "USD" else "USD"
    with st.container(border=True):
        st.subheader(row["name"])
        st.caption(f"{'☕' if row['place_type'] == 'Cafe' else '🍴'} {row['place_type']}  •  "
                   f"{row['food_type']}  •  📍 {row['region']}")
        st.markdown(f"⭐ **{row['rating']:.1f}** / 5  ·  {int(row['reviews_count']):,} reviews")

        c1, c2 = st.columns(2)
        c1.metric("Per person", money_range(row["min_price"], row["max_price"], currency, rate))
        c2.metric(f"Total for {persons} {'person' if persons == 1 else 'people'}",
                  money_range(row["min_price"] * persons, row["max_price"] * persons, currency, rate))
        st.caption(f"≈ {money_range(row['min_price'] * persons, row['max_price'] * persons, other, rate)} "
                   f"total ({other})  ·  price = main course + drink per person")

        if pd.isna(row.get("nearest_metro_station")):
            st.markdown("🚇 **Nearest metro:** no metro station nearby (outside Cairo/Giza)")
        else:
            walk = "✅ walkable" if row["access_by_metro"] == 1 else "🚕 too far to walk"
            st.markdown(f"🚇 **Nearest metro:** {row['nearest_metro_station']}  ·  "
                        f"**{metro_text(row).split(' - ')[-1]}** away  ·  {walk}")

        st.write(row["short_description"])
        st.caption(f"🕒 Open: {row['operating_hours']}")
        st.progress(float(min(max(row["score"], 0), 1)), text=f"Match score: {row['score']:.2f}")
        st.link_button("📍 Open in Google Maps", row["maps_link"])

        with st.expander("All data"):
            fields = ["place_id", "name", "place_type", "food_type", "primary_type_code", "region", "rating",
                      "reviews_count", "min_price", "max_price", "currency", "estimated_cost_usd", "price_unit",
                      "price_includes", "persons_count", "operating_hours", "latitude", "longitude", "nearest_metro_station", "distance_to_metro_km",
                      "access_by_metro", "score"]
            st.table(pd.DataFrame({"Field": fields, "Value": [str(row[f]) for f in fields]}).set_index("Field"))


# ================================================================ UI
df = load_data()
st.title("🍽️ Egypt Restaurant & Cafe Recommender")

with st.sidebar:
    st.header("Your preferences")
    place_type = st.radio("Place type", ["Any", "Restaurant", "Cafe"], horizontal=True)
    region = st.selectbox("Region", ["Any"] + sorted(df["region"].unique()))
    pool = df if place_type == "Any" else df[df["place_type"] == place_type]
    food_type = st.selectbox("Food type", ["Any"] + sorted(pool["food_type"].unique()))
    min_rating = st.slider("Minimum rating", 3.0, 5.0, 4.0, step=0.1)

    st.subheader("Group & budget")
    persons = st.number_input("Number of people", min_value=1, max_value=100, value=2, step=1)
    currency = st.radio("Budget currency", ["EGP", "USD"], horizontal=True)
    with st.expander("Exchange rate"):
        rate = st.number_input("EGP per 1 USD", min_value=1.0, value=47.6, step=0.1,
                               help="47.6 is the rate used to build the prices in this dataset. Change it if you want.")
    # separate keys per currency so each currency keeps sensible defaults
    if currency == "EGP":
        tot_min = st.number_input("Total budget - minimum (EGP)", 0, 1_000_000, 500, step=100, key="min_egp")
        tot_max = st.number_input("Total budget - maximum (EGP)", 0, 1_000_000, 2000, step=100, key="max_egp")
        to_egp = 1.0
    else:
        tot_min = st.number_input("Total budget - minimum (USD)", 0, 100_000, 10, step=5, key="min_usd")
        tot_max = st.number_input("Total budget - maximum (USD)", 0, 100_000, 40, step=5, key="max_usd")
        to_egp = rate
    if tot_max < tot_min:
        st.error("Maximum budget must be greater than or equal to the minimum.")
        st.stop()
    pp_min, pp_max = tot_min * to_egp / persons, tot_max * to_egp / persons   # per person, in EGP
    st.caption(f"Budget per person: **{money_range(pp_min, pp_max, currency, rate)}**")
    top_n = st.slider("Number of results", 3, 30, 9)
    per_row = st.select_slider("Cards per row", options=[1, 2, 3], value=2)

result, msg = recommend_with_fallback(df, region=region, place_type=place_type, food_type=food_type,
                                      pp_min=pp_min, pp_max=pp_max, min_rating=min_rating, top_n=top_n)
if result.empty:
    st.warning("No places found. Try changing your preferences.")
else:
    (st.success if msg == "Exact match" else st.info)(f"{msg}  —  showing {len(result)} places")
    for start in range(0, len(result), per_row):
        cols = st.columns(per_row)
        for col, (_, row) in zip(cols, result.iloc[start:start + per_row].iterrows()):
            with col:
                render_card(row, int(persons), currency, rate)
