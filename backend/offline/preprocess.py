"""Build one shared catalog and causal event table for both training stages."""

import numpy as np
import pandas as pd
import torch

from recsys import config
from recsys.features import USER_FIELDS, key


def load_raw_data():
    movies, ratings, users = (
        pd.read_pickle(config.DATA / f"{name}.pkl") for name in ("movies", "ratings", "users")
    )
    # Match the DB history order before replacing raw movie IDs with embedding indices.
    for field in ("user_id", "movie_id", "timestamp", "rating"):
        ratings[field] = pd.to_numeric(ratings[field])
    ratings.sort_values(["user_id", "timestamp", "movie_id"], ignore_index=True, inplace=True)
    movies["genres"] = movies["genres"].fillna("").str.split("|", regex=False)
    return movies, ratings, users


def build_catalog(movies, users, length):
    vocab = {}

    def encode(field, values):
        keys = [key(field, x) for x in values]
        mapping = dict.fromkeys(keys)
        vocab[field] = {v: i for i, v in enumerate(mapping, 1)}
        return [vocab[field][v] for v in keys]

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
    years = encode("startYear", movies.startYear.fillna(0))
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


def sample_negatives(ids, times, positives, catalog, rng):
    """Use only interactions observed at or before each positive event."""
    first = np.full(len(catalog) + 1, np.inf)
    np.minimum.at(first, ids, times)
    # Fast path for sparse users. Resample collisions from the actual available set.
    draws = rng.integers(1, len(catalog) + 1, size=(len(positives), 2))
    collisions = (draws[:, 0] == draws[:, 1]) | (first[draws] <= times[positives, None]).any(1)
    for i in np.flatnonzero(collisions):
        available = catalog[first[1:] > times[positives[i]]]
        draws[i] = 0
        count = min(2, len(available))
        draws[i, :count] = rng.choice(available, size=count, replace=False)
    valid = draws.ravel() > 0
    return positives.repeat(2)[valid], draws.ravel()[valid]


def prepare(movies, ratings, users, *, length=10):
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
    clicks = np.zeros(n, dtype=np.float32)
    last = np.zeros(n, dtype=bool)
    rng = np.random.default_rng(42)
    neg_rows, neg_ids = [], []
    catalog = np.arange(1, len(schema["items"]))
    for _, group in ratings.groupby("user_id", sort=False):
        rows = group.index.to_numpy()
        ids = group.movie_id.to_numpy()
        times = group.timestamp.to_numpy()
        # Events sharing a timestamp cannot observe one another.
        ends = times.searchsorted(times)
        history[rows], hist_genres[rows] = history_windows(ids, ends, schema["genres"], length)
        scores = group.rating.to_numpy()
        means = np.cumsum(np.r_[0.0, scores])[ends] / ends.clip(min=1)
        clicks[rows] = scores >= means - 1
        last[rows[times == times[-1]]] = True

        indices, sampled = sample_negatives(ids, times, np.flatnonzero(clicks[rows]), catalog, rng)
        neg_rows.append(rows[indices])
        neg_ids.append(sampled)

    data = {
        "schema": schema,
        "profiles": profiles,
        "user": torch.tensor(ratings.user_id.values),
        "movie": torch.tensor(ratings.movie_id.values),
        "time": torch.tensor(ratings.timestamp.values),
        "hist_movie_id": torch.from_numpy(history),
        "hist_genres": torch.from_numpy(hist_genres),
        "click": torch.from_numpy(clicks),
        "last": torch.from_numpy(last),
        "neg_rows": torch.from_numpy(np.concatenate(neg_rows)),
        "neg_ids": torch.from_numpy(np.concatenate(neg_ids)),
    }
    config.WORK.mkdir(parents=True, exist_ok=True)
    torch.save(data, config.WORK / "samples.pt")
    print(f"Prepared {n} events, {len(data['neg_ids'])} sampled negatives")
    return data
