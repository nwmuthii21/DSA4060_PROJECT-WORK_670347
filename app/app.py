import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from pathlib import Path
import sys
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.recommender import DayDreamEngine

st.set_page_config(
    page_title="The DayDream Engine | DSA4060XA",
    page_icon="🎧",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading cleaned data and fitting The DayDream Engine...")
def load_engine():
    clean_dir = PROJECT_ROOT / "data" / "cleaned"
    sp = pd.read_parquet(clean_dir / "spotify_tracks_clean.parquet")
    interactions = pd.read_parquet(clean_dir / "lastfm_artist_interactions_clean.parquet")

    sampled_ids = (
        interactions["user_id"]
        .drop_duplicates()
        .sample(n=min(50000, interactions["user_id"].nunique()), random_state=42)
    )
    interactions = interactions[interactions["user_id"].isin(sampled_ids)].copy()

    engine = DayDreamEngine(factors=64, regularization=0.05, iterations=15, alpha=15.0)
    engine.fit(interactions, sp)
    return engine, interactions


engine, interactions = load_engine()

st.title("🎧 The DayDream Engine")
st.caption(
    "A Deep-Cut Music Recommender for Mitigating Popularity Bias and Surfacing Niche Tracks "
    "| DSA4060XA Individual Project — Nelisa Wacera Muthii (670347)"
)

with st.sidebar:
    st.header("Discovery Controls")
    mode = st.radio(
        "Recommendation Mode",
        ["Existing User (iALS + Niche Penalty)", "Cold-Start Seed Artists (Audio Similarity)"],
    )
    niche_weight = st.slider(
        "Niche / Novelty Weight",
        min_value=0.0,
        max_value=1.0,
        value=0.6,
        step=0.05,
        help="0.0 = pure relevance ranking; higher values penalize mainstream popularity more strongly.",
    )
    niche_mode = st.checkbox("Strict Niche Mode (Spotify Popularity <= 50)", value=False)
    top_n = st.slider("Top-N Recommendations", min_value=5, max_value=20, value=10)

    st.divider()
    st.subheader("Genre & Artist Filters")
    selected_genre = st.selectbox(
        "Filter Recommendations by Genre",
        options=["All Genres"] + engine.available_genres,
        index=0,
    )
    artist_query = st.text_input(
        "Search Artists (substring match)",
        value="",
        placeholder="e.g., radiohead, synth, cure...",
    ).strip().lower()

max_pop = 50.0 if niche_mode else None

# Build allowed candidate artist set when either genre or artist search is active
allowed_artists: set[str] | None = None
if selected_genre != "All Genres" or artist_query:
    base_pool = (
        engine.genre_to_artists.get(selected_genre, set())
        if selected_genre != "All Genres"
        else set(engine.items)
    )
    if artist_query:
        base_pool = {a for a in base_pool if artist_query in a.lower()}
    allowed_artists = base_pool

tab_demo, tab_eval, tab_ethics = st.tabs([
    "🎯 Live Recommender Demo",
    "📊 EDA & Model Evaluation",
    "🛡️ Responsible Design & Limitations",
])

with tab_demo:
    if allowed_artists is not None:
        st.caption(
            f"Active filter — Genre: **{selected_genre}** | "
            f"Search: **{artist_query or 'None'}** | "
            f"Matching catalogue artists: **{len(allowed_artists):,}**"
        )

    if mode.startswith("Existing User"):
        selected_user = st.selectbox("Select User ID", engine.users[:300])
        user_history = (
            interactions[interactions["user_id"] == selected_user]
            .sort_values("play_count", ascending=False)
            .head(10)
        )

        col_hist, col_recs = st.columns([1, 2.2])
        with col_hist:
            st.subheader("Listening History (Top 10)")
            st.dataframe(
                user_history[["artist_clean", "play_count"]],
                width="stretch",
                hide_index=True,
            )

        with col_recs:
            st.subheader(f"Top-{top_n} Recommendations (Novelty Weight = {niche_weight:.2f})")
            recs = engine.recommend_for_user(
                user_id=selected_user,
                top_n=top_n,
                niche_weight=niche_weight,
                niche_mode_max_pop=max_pop,
                allowed_artists=allowed_artists,
            )
            if recs.empty:
                st.warning("No recommendations matched the current genre, search, or niche filters.")
            else:
                st.dataframe(recs, width="stretch", hide_index=True)
    else:
        search_pool = sorted(allowed_artists) if allowed_artists is not None else engine.items
        default_seeds = [a for a in ["radiohead", "daft punk", "nirvana"] if a in search_pool]
        selected_seeds = st.multiselect(
            "Select 1–5 Seed Artists (Cold-Start Onboarding)",
            options=search_pool,
            default=default_seeds[:2],
            max_selections=5,
        )
        if selected_seeds:
            recs = engine.recommend_from_seeds(
                seed_artists=selected_seeds,
                top_n=top_n,
                niche_weight=niche_weight,
                niche_mode_max_pop=max_pop,
                allowed_artists=allowed_artists,
            )
            st.subheader(f"Top-{top_n} Acoustic Deep-Cut Matches")
            st.dataframe(recs, width="stretch", hide_index=True)
        else:
            st.info("Select at least one seed artist (or adjust your genre/search filter) to generate recommendations.")

with tab_eval:
    st.subheader("Cleaned Dataset Scale")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Cleaned Users", "296,891")
    m2.metric("Matched Artists", "7,903")
    m3.metric("Cleaned Interactions", "7,640,294")
    m4.metric("Matrix Sparsity", "99.67%")

    st.subheader("Model Comparison (@K = 10)")
    eval_df = pd.DataFrame([
        {
            "Model": "Popularity Baseline",
            "Precision@10": 0.03530,
            "Recall@10": 0.06398,
            "NDCG@10": 0.05901,
            "Novelty@10": 7.42,
            "Coverage@10": 0.0030,
        },
        {
            "Model": "Content-Based (Audio Cosine)",
            "Precision@10": 0.00910,
            "Recall@10": 0.01730,
            "NDCG@10": 0.01345,
            "Novelty@10": 14.45,
            "Coverage@10": 0.5745,
        },
        {
            "Model": "iALS (Niche = 0.0)",
            "Precision@10": 0.10175,
            "Recall@10": 0.19763,
            "NDCG@10": 0.17902,
            "Novelty@10": 9.83,
            "Coverage@10": 0.2245,
        },
        {
            "Model": "iALS + Niche Penalty (0.6)",
            "Precision@10": 0.04635,
            "Recall@10": 0.09248,
            "NDCG@10": 0.08109,
            "Novelty@10": 12.79,
            "Coverage@10": 0.4456,
        },
    ])
    st.dataframe(eval_df, width="stretch", hide_index=True)

    img_dir = PROJECT_ROOT / "images"
    c1, c2 = st.columns(2)
    skew_img = img_dir / "play_count_skew.png"
    pop_img = img_dir / "popularity_vs_niche.png"
    if skew_img.exists():
        c1.image(str(skew_img), caption="Play Count Skew vs. Log Transformation", width="stretch")
    if pop_img.exists():
        c2.image(str(pop_img), caption="Artist Popularity & Long-Tail Distribution", width="stretch")

with tab_ethics:
    st.subheader("Responsible Recommendation & System Limitations")
    st.markdown(
        """
        - **Popularity Bias Mitigation:** Standard play-count ranking concentrates exposure on a tiny set of mainstream artists (`Coverage@10 = 0.30%`). Adding an explicit popularity penalty (`niche_weight = 0.6`) boosts novelty (`7.42` → `12.79`) and catalogue coverage (`0.30%` → `44.56%`) while still outperforming the baseline on accuracy.
        - **Cold-Start Handling:** New listeners without interaction history fall back to seed-artist acoustic similarity (`valence`, `energy`, `danceability`, `acousticness`, `tempo`, etc.) rather than receiving generic top charts.
        - **Explainability & User Agency:** Users control the novelty trade-off via the slider/toggle and see a plain-language reason for each recommended artist.
        - **Key Limitations:** Last.fm 360K interactions are aggregated at the artist level rather than track level, string normalization (`artist_clean`) can still merge/split edge-case artist names, and offline evaluation uses a 50,000-user sample for reproducibility.
        """
    )