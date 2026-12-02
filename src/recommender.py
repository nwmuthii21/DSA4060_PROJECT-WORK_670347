from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity
import implicit


@dataclass
class PopularityRecommender:
    popularity_df: pd.DataFrame

    @classmethod
    def fit(cls, interactions_df: pd.DataFrame, score_col: str = "log_plays") -> "PopularityRecommender":
        grouped = (
            interactions_df.groupby("artist_clean", as_index=False)
            .agg(
                total_score=(score_col, "sum"),
                user_count=("user_id", "nunique"),
                total_plays=("play_count", "sum"),
            )
            .sort_values(["total_score", "user_count"], ascending=False)
            .reset_index(drop=True)
        )
        return cls(popularity_df=grouped)

    def recommend(self, seen_items: set[str] | list[str] | None = None, top_n: int = 10) -> pd.DataFrame:
        seen_set = set(seen_items) if seen_items is not None else set()
        return self.popularity_df[~self.popularity_df["artist_clean"].isin(seen_set)].head(top_n).copy()


class DayDreamEngine:
    """Hybrid deep-cut recommender combining iALS collaborative factors, audio features, and popularity penalties."""

    AUDIO_COLS = [
        "valence", "energy", "danceability", "acousticness",
        "instrumentalness", "speechiness", "liveness", "tempo"
    ]

    def __init__(self, factors: int = 64, regularization: float = 0.05, iterations: int = 15, alpha: float = 15.0):
        self.factors = factors
        self.regularization = regularization
        self.iterations = iterations
        self.alpha = alpha

    def fit(self, interactions_df: pd.DataFrame, spotify_df: pd.DataFrame) -> "DayDreamEngine":
        self.users = sorted(interactions_df["user_id"].unique())
        self.items = sorted(interactions_df["artist_clean"].unique())
        self.user_to_idx = {u: i for i, u in enumerate(self.users)}
        self.item_to_idx = {it: i for i, it in enumerate(self.items)}
        self.idx_to_item = {i: it for it, i in self.item_to_idx.items()}

        df = interactions_df[interactions_df["artist_clean"].isin(self.item_to_idx)].copy()
        df["u_idx"] = df["user_id"].map(self.user_to_idx)
        df["i_idx"] = df["artist_clean"].map(self.item_to_idx)
        df["conf"] = 1.0 + self.alpha * df["log_plays"]

        self.ui_csr = csr_matrix(
            (df["conf"].values, (df["u_idx"].values, df["i_idx"].values)),
            shape=(len(self.users), len(self.items)),
            dtype=np.float32,
        )

        self.als_model = implicit.als.AlternatingLeastSquares(
            factors=self.factors,
            regularization=self.regularization,
            alpha=1.0,
            iterations=self.iterations,
            random_state=42,
        )
        self.als_model.fit(self.ui_csr, show_progress=False)

        # Normalized popularity penalty from interaction counts
        item_counts = np.bincount(df["i_idx"].values, minlength=len(self.items)).astype(float)
        log_pop = np.log1p(item_counts)
        self.pop_norm = (log_pop - log_pop.min()) / (log_pop.max() - log_pop.min() + 1e-12)

        # Artist audio profiles & representative tracks from Spotify
        avail_cols = [c for c in self.AUDIO_COLS if c in spotify_df.columns]
        artist_audio = spotify_df.groupby("artist_clean", as_index=False)[avail_cols].mean()
        artist_audio = artist_audio[artist_audio["artist_clean"].isin(self.items)].set_index("artist_clean").loc[self.items]
        self.X_items = StandardScaler().fit_transform(artist_audio.values)

        self.sp_pop_map = spotify_df.groupby("artist_clean")["popularity"].mean().to_dict()
        top_tracks = (
            spotify_df.sort_values("popularity", ascending=False)
            .drop_duplicates(subset=["artist_clean"], keep="first")
            .set_index("artist_clean")
        )
        self.sample_track_map = top_tracks["track_name"].to_dict() if "track_name" in top_tracks.columns else {}
        self.genre_map = top_tracks["track_genre"].to_dict() if "track_genre" in top_tracks.columns else {}

        # Map each genre to artists present in the recommender catalogue
        self.genre_to_artists: dict[str, set[str]] = {}
        if "track_genre" in spotify_df.columns:
            valid_sp = spotify_df[spotify_df["artist_clean"].isin(self.item_to_idx)]
            for genre, grp in valid_sp.groupby("track_genre"):
                self.genre_to_artists[str(genre)] = set(grp["artist_clean"].unique())
        self.available_genres = sorted(self.genre_to_artists.keys())
        return self

    def _apply_candidate_filters(
        self,
        scores: np.ndarray,
        excluded_indices: set[int],
        niche_mode_max_pop: float | None = None,
        allowed_artists: set[str] | None = None,
    ) -> np.ndarray:
        filtered = scores.copy()
        for idx in excluded_indices:
            filtered[idx] = -np.inf

        if allowed_artists is not None:
            for idx, art in self.idx_to_item.items():
                if art not in allowed_artists:
                    filtered[idx] = -np.inf

        if niche_mode_max_pop is not None:
            for idx, art in self.idx_to_item.items():
                if self.sp_pop_map.get(art, 0.0) > niche_mode_max_pop:
                    filtered[idx] = -np.inf

        return filtered

    def recommend_for_user(
        self,
        user_id: str,
        top_n: int = 10,
        niche_weight: float = 0.6,
        niche_mode_max_pop: float | None = None,
        allowed_artists: set[str] | None = None,
    ) -> pd.DataFrame:
        if user_id not in self.user_to_idx:
            return pd.DataFrame()

        u_idx = self.user_to_idx[user_id]
        seen_indices = set(self.ui_csr[u_idx].indices.tolist())

        raw_scores = self.als_model.item_factors @ self.als_model.user_factors[u_idx]
        norm_scores = (raw_scores - raw_scores.min()) / (raw_scores.max() - raw_scores.min() + 1e-12)
        penalized_scores = norm_scores * ((1.0 - self.pop_norm) ** niche_weight)
        penalized_scores = self._apply_candidate_filters(
            penalized_scores,
            excluded_indices=seen_indices,
            niche_mode_max_pop=niche_mode_max_pop,
            allowed_artists=allowed_artists,
        )

        top_indices = np.argsort(penalized_scores)[::-1][:top_n]
        rows = []
        for idx in top_indices:
            if not np.isfinite(penalized_scores[idx]):
                continue
            art = self.idx_to_item[idx]
            niche_pct = int(round((1.0 - self.pop_norm[idx]) * 100))
            sp_pop = round(float(self.sp_pop_map.get(art, 0.0)), 1)
            rows.append({
                "artist": art,
                "representative_track": self.sample_track_map.get(art, "N/A"),
                "genre": self.genre_map.get(art, "N/A"),
                "niche_score": round(float(penalized_scores[idx]), 4),
                "spotify_popularity": sp_pop,
                "niche_index": f"{niche_pct}/100",
                "explanation": (
                    f"Collaborative affinity {norm_scores[idx]:.2f}; "
                    f"niche index {niche_pct}/100 (novelty weight {niche_weight:.2f})"
                ),
            })
        return pd.DataFrame(rows)

    def recommend_from_seeds(
        self,
        seed_artists: list[str],
        top_n: int = 10,
        niche_weight: float = 0.6,
        niche_mode_max_pop: float | None = None,
        allowed_artists: set[str] | None = None,
    ) -> pd.DataFrame:
        """Cold-start fallback using cosine similarity on audio features + popularity penalty."""
        valid_indices = [self.item_to_idx[a] for a in seed_artists if a in self.item_to_idx]
        if not valid_indices:
            return pd.DataFrame()

        seed_vec = self.X_items[valid_indices].mean(axis=0).reshape(1, -1)
        sims = cosine_similarity(seed_vec, self.X_items).ravel()
        sims_norm = (sims - sims.min()) / (sims.max() - sims.min() + 1e-12)
        penalized = sims_norm * ((1.0 - self.pop_norm) ** niche_weight)
        penalized = self._apply_candidate_filters(
            penalized,
            excluded_indices=set(valid_indices),
            niche_mode_max_pop=niche_mode_max_pop,
            allowed_artists=allowed_artists,
        )

        top_indices = np.argsort(penalized)[::-1][:top_n]
        rows = []
        for idx in top_indices:
            if not np.isfinite(penalized[idx]):
                continue
            art = self.idx_to_item[idx]
            niche_pct = int(round((1.0 - self.pop_norm[idx]) * 100))
            sp_pop = round(float(self.sp_pop_map.get(art, 0.0)), 1)
            rows.append({
                "artist": art,
                "representative_track": self.sample_track_map.get(art, "N/A"),
                "genre": self.genre_map.get(art, "N/A"),
                "niche_score": round(float(penalized[idx]), 4),
                "spotify_popularity": sp_pop,
                "niche_index": f"{niche_pct}/100",
                "explanation": (
                    f"Acoustic similarity {sims[idx]*100:.1f}% to selected seeds; "
                    f"niche index {niche_pct}/100"
                ),
            })
        return pd.DataFrame(rows)