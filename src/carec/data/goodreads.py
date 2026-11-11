"""Goodreads user x genre count matrix (Fedorova et al. v1, Sec. 5 / App. D).

Faithful re-implementation of ``goodreads_simulations.ipynb`` from
github.com/mckitch24/recsys:

* reviews: ``goodreads_reviews_spoiler.json.gz`` (UCSD Book Graph, ~1.38M reviews)
* genres:  ``goodreads_book_genres_initial.json.gz`` ("extracted fuzzy genres")
* each review counts once for every genre tag of its book; "fiction" dropped;
  summed per user -> R in R^{m x 9}, rating = number of reviews in that genre
* genre columns ordered by #reviews carrying the tag; users ordered by the
  popularity rank of their favourite genre (argmax, first index on ties).

Files are streamed (only user_id/book_id kept) so peak memory stays small.
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

REVIEWS = "goodreads_reviews_spoiler.json.gz"
GENRES = "goodreads_book_genres_initial.json.gz"
CACHE = "user_genre_counts.csv"


def _book_genres(path: Path) -> dict[int, list[str]]:
    out = {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            # notebook: genre.split(':')[0].strip().strip("'\"")  (no-op for these keys)
            out[int(d["book_id"])] = [g.split(":")[0].strip().strip("'\"") for g in d["genres"]]
    return out


def build_user_genre_counts(data_dir: str | Path, use_cache: bool = True) -> pd.DataFrame:
    """Unsorted user x genre counts, users in groupby(user_id) order, genres in
    notebook column order (by #reviews tagged, 'fiction' removed)."""
    data_dir = Path(data_dir)
    cache = data_dir / CACHE
    if use_cache and cache.exists():
        return pd.read_csv(cache, index_col="user_id")

    book_genres = _book_genres(data_dir / GENRES)
    rows_user, rows_genres = [], []
    with gzip.open(data_dir / REVIEWS, "rt", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            rows_user.append(d["user_id"])
            # notebook does a left merge; a missing book would crash its .keys(),
            # so every reviewed book has a genres entry (possibly empty)
            rows_genres.append(book_genres.get(int(d["book_id"]), []))

    genre_review_counts: dict[str, int] = {}
    for gs in rows_genres:
        for g in gs:
            genre_review_counts[g] = genre_review_counts.get(g, 0) + 1
    # pandas .sum().sort_values(ascending=False) -> quicksort; counts are distinct here
    col_order = sorted(genre_review_counts, key=lambda g: -genre_review_counts[g])
    cols = [g for g in col_order if g != "fiction"]
    col_idx = {g: j for j, g in enumerate(cols)}

    users, inv = np.unique(np.asarray(rows_user), return_inverse=True)  # == groupby(user_id) order
    R = np.zeros((len(users), len(cols)))
    for u, gs in zip(inv, rows_genres):
        for g in gs:
            j = col_idx.get(g)
            if j is not None:
                R[u, j] += 1
    df = pd.DataFrame(R, columns=cols, index=pd.Index(users, name="user_id"))
    df.to_csv(cache)
    return df


def sort_like_notebook(counts: pd.DataFrame, stable: bool = False) -> pd.DataFrame:
    """Order users by popularity rank of their favourite genre (notebook cell 7).

    The notebook uses pandas' default (non-stable) sort, so the order *within*
    a genre group — and hence which rows ``u % 2 == 1`` picks — depends on the
    numpy sort implementation. ``stable=True`` keeps groupby(user_id) order.
    """
    c = counts.reset_index(drop=True)
    totals = c.sum().sort_values(ascending=False)
    rank = totals.rank(ascending=False, method="first")
    fav = c.idxmax(axis=1)
    key = fav.map(rank)
    order = key.sort_values(kind="stable" if stable else "quicksort").index
    return c.loc[order].reset_index(drop=True)


def notebook_collective(R: np.ndarray, fraction: int, majority_item: int = 0) -> np.ndarray:
    """Rows u with favourite == majority_item and u % fraction == 1 (notebook)."""
    best = np.argmax(R, axis=1)
    u = np.arange(R.shape[0])
    return u[(best == majority_item) & (u % fraction == 1)]
