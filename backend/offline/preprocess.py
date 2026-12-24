"""Build one shared catalog and causal event table for both training stages."""

import hashlib
import json

import numpy as np
import pandas as pd
import torch

from recsys import config
from recsys.features import USER_FIELDS, key
from recsys.history import parse_genres


def load_raw_data():
    movies, ratings, users = (
        pd.read_pickle(config.DATA / f"{name}.pkl") for name in ("movies", "ratings", "users")
    )
    # Match the DB history order before replacing raw movie IDs with embedding indices.
    for field in ("user_id", "movie_id", "timestamp", "rating"):
        ratings[field] = pd.to_numeric(ratings[field])
    ratings.sort_values(["user_id", "timestamp", "movie_id"], ignore_index=True, inplace=True)
    movies["genres"] = movies["genres"].map(parse_genres)
    return movies, ratings, users


def build_catalog(movies, users, length):
    vocab = {}

    def encode(field, values):
        keys = [key(field, x) if pd.notna(x) else None for x in values]
        mapping = dict.fromkeys(k for k in keys if k is not None)
        vocab[field] = {v: i for i, v in enumerate(mapping, 1)}
        return [vocab[field].get(v, 0) for v in keys]

    columns = [encode(k, users[k]) for k in USER_FIELDS]
    profiles = [[0] * len(USER_FIELDS), *zip(*columns)]
    mids = encode("movie_id", movies.movie_id)
    if len(vocab["movie_id"]) != len(movies) or len(vocab["user_id"]) != len(users):
        raise ValueError("Duplicate user or movie IDs")
    if len(movies) < 2:
        raise ValueError("At least two movies are required")
    genre_lists = movies.genres.tolist()
    encode("genres", (g for row in genre_lists for g in row if g))
    genres = [[], *[[vocab["genres"][g] for g in row if g] for row in genre_lists]]
    adults = encode("isAdult", movies.isAdult.fillna(0))
    years = encode("startYear", pd.to_numeric(movies.startYear, errors="coerce"))
    items = [[0, 0, 0, 0]] + [
        [m, (genres[m] or [0])[0], a, y] for m, a, y in zip(mids, adults, years)
    ]
    schema = {"vocab": vocab, "items": items, "genres": genres, "length": length}

    return schema, torch.tensor(profiles)


def history_windows(ids, ends, genres, length):
    """Extract the last L movies and the last L genres from those movies."""
    offsets = np.arange(length)
    history = np.pad(ids, (length, 0))[ends[:, None] + offsets]
    tags = [genres[i] for i in ids]
    positions = np.cumsum([0] + list(map(len, tags)))
    tag_ends = positions[ends]
    flat = np.array([0] * length + [g for row in tags for g in row])
    tag_windows = flat[tag_ends[:, None] + offsets]
    starts = positions[(ends - length).clip(min=0)]
    tag_windows[tag_ends[:, None] + offsets < starts[:, None] + length] = 0
    return history, tag_windows


def prepare(movies, ratings, users, *, length=config.DEFAULT_HISTORY_LENGTH):
    if ratings.empty:
        raise ValueError("The ratings table is empty")
    schema, profiles = build_catalog(movies, users, length)
    vocab = schema["vocab"]
    # Redis ingestion still needs the original IDs.
    ratings = ratings.copy(deep=False)
    for field in ("user_id", "movie_id"):
        ids = {int(raw): idx for raw, idx in vocab[field].items()}
        ratings[field] = ratings[field].map(ids).astype("int64")
    n = len(ratings)
    history = np.zeros((n, length), dtype=np.int32)
    hist_genres = np.zeros_like(history)
    bounds = np.empty((n, 2), dtype=np.int64)
    positive = np.empty(n, dtype=bool)
    for _, group in ratings.groupby("user_id", sort=False):
        rows = group.index.to_numpy()
        ids = group.movie_id.to_numpy()
        times = group.timestamp.to_numpy()
        # Events sharing a timestamp cannot observe one another.
        ends = times.searchsorted(times)
        bounds[rows, 0] = rows[0]
        bounds[rows, 1] = rows[0] + ends
        history[rows], hist_genres[rows] = history_windows(ids, ends, schema["genres"], length)
        scores = group.rating.to_numpy()
        means = np.cumsum(np.r_[0.0, scores])[ends] / ends.clip(min=1)
        positive[rows] = scores >= np.maximum(7, means - 1)

    fingerprint = hashlib.sha256(json.dumps(schema, separators=(",", ":")).encode())
    fingerprint.update(profiles.numpy().tobytes())
    fingerprint.update(
        pd.util.hash_pandas_object(
            ratings[["user_id", "movie_id", "timestamp", "rating"]], index=False
        ).values.tobytes()
    )
    schema["dataset_id"] = fingerprint.hexdigest()
    schema["feature_version"] = config.FEATURE_VERSION
    schema["label_policy"] = "max(7, prior_mean - 1)"
    data = {
        "schema": schema,
        "profiles": profiles,
        "user": torch.tensor(ratings.user_id.values),
        "movie": torch.tensor(ratings.movie_id.values),
        "time": torch.tensor(ratings.timestamp.values),
        "hist_movie_id": torch.from_numpy(history),
        "hist_genres": torch.from_numpy(hist_genres),
        "bounds": torch.from_numpy(bounds),
        "rating": torch.tensor(ratings.rating.values),
        "positive": torch.from_numpy(positive),
    }
    config.WORK.mkdir(parents=True, exist_ok=True)
    torch.save(data, config.WORK / "samples.pt")
    print(f"Prepared {n} rating events")
    return data
