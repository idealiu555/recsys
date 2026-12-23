"""Index batches directly from the shared event table."""

import torch

from recsys.features import ITEM_FIELDS, USER_FIELDS


class Samples:
    def __init__(self, data, retrieval):
        self.data = data
        self.items = torch.tensor(data["schema"]["items"])
        self.rows = torch.arange(len(data["user"]))
        self.movies = data["movie"]
        if retrieval:
            has_history = data["hist_movie_id"][:, -1] != 0
            self.train = self.rows[has_history & ~data["last"]]
            self.test = self.rows[has_history & data["last"]]
        else:
            self.rows = torch.cat([self.rows, data["neg_rows"]])
            self.movies = torch.cat([self.movies, data["neg_ids"]])
            self.labels = torch.cat([data["click"], torch.zeros(len(data["neg_rows"]))])
            cutoff = data["time"].kthvalue(max(1, int(0.8 * len(data["time"])))).values
            # A tied final timestamp may cover the entire test fraction.
            times = data["time"][self.rows]
            train = times < cutoff if cutoff == times.max() else times <= cutoff
            self.train = torch.where(train)[0]
            self.test = torch.where(~train)[0]
        if not len(self.train) or not len(self.test):
            raise ValueError("Not enough distinct event times for training and evaluation")

    def batches(self, training, size, device):
        indices = self.train[torch.randperm(len(self.train))] if training else self.test
        for idx in indices.split(size):
            rows = self.rows[idx]
            profiles = self.data["profiles"][self.data["user"][rows]]
            batch = dict(zip(USER_FIELDS, profiles.T))
            batch.update(zip(ITEM_FIELDS, self.items[self.movies[idx]].T))
            for name in ("hist_movie_id", "hist_genres"):
                batch[name] = self.data[name][rows].long()
            yield idx, {k: v.to(device) for k, v in batch.items()}
