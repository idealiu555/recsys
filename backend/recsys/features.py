"""Shared feature contract. ID 0 is reserved for missing values and padding."""

import torch

USER_FIELDS = ("user_id", "gender", "age", "occupation", "zip_code")
ITEM_FIELDS = ("movie_id", "genres", "isAdult", "startYear")
FIELDS = USER_FIELDS + ITEM_FIELDS


def key(field, value):
    if field == "isAdult":
        return "1" if str(value).lower() in {"1", "1.0", "true"} else "0"
    if field in {"user_id", "movie_id", "age", "startYear", "occupation"}:
        return str(value).removesuffix(".0")
    return str(value)


def padded(values, length):
    tail = values[-length:]
    return [0] * (length - len(tail)) + tail


def online_batch(schema, user, candidates=None):
    vocab = schema["vocab"]
    length = schema["length"]

    def encode(field, value):
        return vocab[field].get(key(field, value), 0) if value is not None else 0

    count = len(candidates) if candidates is not None else 1
    batch = {k: torch.tensor([encode(k, user.get(k))]).expand(count) for k in USER_FIELDS}
    history = [encode("movie_id", mid) for mid in (user.get("hist_movie_ids") or [])[-length:]]
    ids = [schema["items"][mid][0] for mid in history]
    batch["hist_movie_id"] = torch.tensor(padded(ids, length)).expand(count, -1)
    if candidates is None:
        # Only the retrieval tower pools a separate stream of genre IDs.
        genres = [g for mid in history for g in schema["genres"][mid]]
        batch["hist_genres"] = torch.tensor([padded(genres, length)])
    else:
        rows = []
        for item in candidates:
            mid = encode("movie_id", item["movie_id"])
            # Use the training catalog for known IDs and live metadata for new movies.
            if mid:
                rows.append(schema["items"][mid])
            else:
                genre = item.get("genres")
                if isinstance(genre, list):
                    genre = genre[0] if genre else None
                rows.append(
                    [
                        0,
                        encode("genres", genre),
                        encode("isAdult", item.get("isAdult")),
                        encode("startYear", item.get("startYear", item.get("year"))),
                    ]
                )
        batch.update(
            zip(ITEM_FIELDS, torch.tensor(rows, dtype=torch.long).reshape(-1, len(ITEM_FIELDS)).T)
        )
    return batch
