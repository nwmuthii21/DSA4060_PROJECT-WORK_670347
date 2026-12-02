# The DayDream Engine: A Deep-Cut Music Recommender
 
**Name:** Nelisa Wacera Muthii  
**ADM NO:** 670347

## Problem Statement & Objective
Mainstream music platforms heavily favor high stream counts and popularity-driven collaborative filtering, repeatedly surfacing chart-topping artists while burying niche, long-tail tracks. **The DayDream Engine** recommends deep-cut music tracks by pairing acoustic content similarity (`valence`, `energy`, `danceability`, `acousticness`, `tempo`) with popularity-penalized collaborative/interaction modeling, giving users control over a **Niche / Novelty slider** and short explanations for why each track was surfaced.

## Datasets
1. **Spotify Tracks Dataset** (~114,000 tracks across 125 genres): Provides track metadata (`track_id`, `track_name`, `artists`, `track_genre`), `popularity` (0–100), and audio features.
   - Source: https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset

2. **Last.fm 360K Archive Verification**
- **Archive Extracted:** `lastfm-dataset-360K.tar.gz` -> `lastfm-dataset-360K/`
- **Files Present:**
  - `usersha1-artmbid-artname-plays.tsv` (~1.60 GB): Primary implicit interaction table (`user_id`, `artist_mbid`, `artist_name`, `play_count`).
  - `usersha1-profile.tsv` (~24 MB): Supplementary user attributes (optional for EDA/context).
  - `README.txt` & `mbox_sha1sum.py`: Release documentation and utility script.
- **Storage Note:** Extracted locally into `data/raw/` and excluded from version control via `.gitignore` due to file size.

## Week 1 - Raw Dataset Findings 

- **Spotify Tracks (`data/raw/dataset.csv`):**
  - Dimensions: `114,000` rows × `21` columns (includes index column `Unnamed: 0`).
  - Missingness & duplicates: `1` missing `artists`, `1` missing `track_name`, `0` exact duplicate rows; `89,741` unique `track_id`s and `31,437` unique raw `artists` strings.
  - Popularity (`0–100`): Mean `33.24` (SD `22.31`), median `35.0`.

- **Last.fm 360K (`data/raw/usersha1-artmbid-artname-plays.tsv`):**
  - Dimensions: `17,535,655` interaction rows across `358,868` unique users and `292,363` unique `artist_name` values.
  - Missingness & skew: `0` missing `user_id`/`play_count`, `204` missing `artist_name`, `226,137` missing `artist_mbid`; `play_count` is heavily skewed (sample median `94`, 99th percentile `1,884`, max `186,028`; e.g., `red hot chili peppers` has `13,547,741` plays).

## Week 2 — Data Preparation, EDA & Popularity Baseline

## 1. Cleaning & Filtering Summary
- Deduplicated Spotify tracks on `track_id` and normalized primary artist names into `artist_clean`.
- Filtered Last.fm interactions to positive `play_count`, matched `artist_clean`, and users with `>= 15` interactions.
- Resulting counts: `[fill users]`, `[fill artists]`, `[fill interactions]`, sparsity `[fill sparsity]`.

## 2. EDA Observations
- Play counts show severe right skew (`log1p(play_count)` compresses extreme outliers while preserving ordering).
- A small head of mainstream artists accounts for a large share of plays, motivating popularity penalties and niche controls.
- Saved charts: `images/play_count_skew.png`, `images/popularity_vs_niche.png`.

## 3. Popularity Baseline Notes
- Built `PopularityRecommender` in `src/recommender.py` using an 80/20 per-user split.
- Baseline consistently ranks high-play/mainstream artists at the top for every user, establishing why it under-serves deep-cut discovery.

## Repository Structure
```text
├── README.md
├── requirements.txt
├── PROJECT_REPORT.pdf
├── data/
│   ├── raw/
│   └── cleaned/
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_baseline.ipynb
│   ├── 04_personalized_model.ipynb
│   ├── 05_advanced_model.ipynb
│   └── 06_evaluation.ipynb
├── src/
│   └── recommender.py
├── app/
│   └── app.py
└── images/