"""Shared chronological splits and indexed views of the event table."""

import torch

from recsys.features import ITEM_FIELDS, USER_FIELDS


def time_split(times):
    # Keep timestamp groups intact, including when a large tie spans both cutoffs.
    order = times.argsort(stable=True)
    _, counts = times[order].unique_consecutive(return_counts=True)
    if len(counts) < 3:
        raise ValueError("Need at least three timestamps for train, validation and test")
    ends = counts.cumsum(0)
    a = min(int(torch.searchsorted(ends, round(len(times) * 0.70))), len(ends) - 3)
    b = min(max(a + 1, int(torch.searchsorted(ends, round(len(times) * 0.85)))), len(ends) - 2)
    return order.tensor_split([int(ends[a]), int(ends[b])])


class Samples:
    def __init__(self, data, retrieval, *, validation_only=False):
        self.data = data
        self.retrieval = retrieval
        self.eval_splits = ("validation",) if validation_only else ("validation", "test")
        self.items = torch.tensor(data["schema"]["items"])
        self.movies = data["movie"]
        self.rows = torch.arange(len(self.movies))
        self.labels = data["positive"].float()
        parts = time_split(data["time"])
        cutoff = int(data["time"][parts[0]].max())
        if retrieval:
            history = data["hist_movie_id"][:, -1].ne(0)
            parts = [rows[history[rows]] for rows in parts]
        self.train, self.validation, self.test = parts
        # Keep raw identities for grouping, seen filtering and ground truth.
        self.warm = torch.zeros(len(data["profiles"]), dtype=torch.bool)
        self.warm[data["user"][self.train]] = True
        self.profiles = data["profiles"].clone()
        vocab = data["schema"]["vocab"].copy()

        def supported_ids(field, observed):
            # Retain catalog indices but never score random embedding rows.
            mapping = torch.zeros(len(vocab[field]) + 1, dtype=torch.long)
            mapping[observed] = observed
            ids = mapping.tolist()
            vocab[field] = {key: ids[i] for key, i in vocab[field].items()}
            return mapping

        for field, column in zip(USER_FIELDS, self.profiles.T):
            column[:] = supported_ids(field, column[self.warm])[column]

        self.known = torch.zeros(len(self.items), dtype=torch.bool)
        self.known[self.movies[self.train]] = True
        genres = data["schema"]["genres"]
        if retrieval:
            # Avoid sorting or materializing the entire training history matrix.
            tags = torch.zeros(len(vocab["genres"]) + 1, dtype=torch.bool)
            for rows in self.train.split(8192):
                self.known[data["hist_movie_id"][rows]] = True
                tags[data["hist_genres"][rows]] = True
            self.known[0] = False
            self.genre_ids = supported_ids("genres", tags.nonzero().flatten())
            ids = self.genre_ids.tolist()
            genres = [[ids[g] for g in row] for row in genres]
        else:
            for field, column in zip(ITEM_FIELDS[1:], self.items.T[1:]):
                column[:] = supported_ids(field, column[self.known])[column]
        self.items[~self.known, 0] = 0
        self.schema = dict(
            data["schema"],
            genres=genres,
            items=self.items.tolist(),
            vocab=vocab,
            training_cutoff=cutoff,
        )

    def batch(self, rows, movies, device, *, retrieval=False):
        profiles = self.profiles[self.data["user"][rows]]
        batch = dict(zip(USER_FIELDS, profiles.T))
        if movies is not None:
            batch.update(zip(ITEM_FIELDS, self.items[movies].T))
        batch["hist_movie_id"] = self.items[self.data["hist_movie_id"][rows].long(), 0]
        if retrieval:
            tags = self.data["hist_genres"][rows].long()
            batch["hist_genres"] = self.genre_ids[tags] if self.retrieval else tags
        return {k: v.to(device) for k, v in batch.items()}

    def batches(self, indices, size, device):
        for idx in indices.split(size):
            yield (
                idx,
                self.batch(self.rows[idx], self.movies[idx], device, retrieval=self.retrieval),
            )
