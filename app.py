import streamlit as st
from recommender import load_data, recommend_with_fallback

st.set_page_config(page_title="Egypt Restaurant & Cafe Recommender", page_icon="🍽️", layout="wide")

@st.cache_data
def get_data():
    return load_data()

df = get_data()
st.title("🍽️ Egypt Restaurant & Cafe Recommender")

with st.sidebar:
    st.header("Your preferences")
    place_type = st.radio("Place type", ["Any", "Restaurant", "Cafe"], horizontal=True)
    region = st.selectbox("Region", ["Any"] + sorted(df["region"].unique()))
    pool = df if place_type == "Any" else df[df["place_type"] == place_type]
    food_type = st.selectbox("Food type", ["Any"] + sorted(pool["food_type"].unique()))
    min_budget, max_budget = st.slider("Budget per person (EGP)", 0, 2500, (300, 900), step=25)
    min_rating = st.slider("Minimum rating", 3.0, 5.0, 4.0, step=0.1)
    top_n = st.slider("Number of results", 3, 30, 10)

result, msg = recommend_with_fallback(df, region=region, place_type=place_type, food_type=food_type,
                                      min_budget=min_budget, max_budget=max_budget,
                                      min_rating=min_rating, top_n=top_n)
if result.empty:
    st.warning("No places found. Try changing your preferences.")
else:
    (st.success if msg == "Exact match" else st.info)(msg)
    cfg = {"maps_link": st.column_config.LinkColumn("Map", display_text="Open"),
           "rating": st.column_config.NumberColumn(format="%.1f ⭐")}
    try:                      # newer Streamlit versions
        st.dataframe(result, hide_index=True, width="stretch", column_config=cfg)
    except Exception:         # older versions
        st.dataframe(result, hide_index=True, use_container_width=True, column_config=cfg)
