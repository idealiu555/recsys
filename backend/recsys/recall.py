"""Channel selection and merging shared by serving and chronological replay."""

import math
from itertools import zip_longest

COLD_THRESHOLD = 5
POPULAR_RATING, POPULAR_COUNT, POPULAR_YEAR = 7, 100, 1990
GENRE_RATING, GENRE_COUNT = 6, 20
PREFERENCE_RATING = 5


def ucb_genres(stats, genres):
    total = sum(n for n, _ in stats.values())

    def score(tag):
        n, reward = stats.get(tag, (0, 0))
        # One neutral prior keeps unseen genres competitive without crowding out all feedback.
        return (reward + 0.5) / (n + 1) + math.sqrt(math.log1p(total) / (n + 1))

    return sorted(genres, key=score, reverse=True)[:5]


def sources(user, genres):
    stats = user.get("genre_stats")
    preferred = user.get("preferred_genres")
    if stats:
        yield "ucb_genre", 7, ucb_genres(stats, genres)
    if preferred:
        yield "preferred_genre", 1 if stats else 8, preferred
    yield "popular_recent", 2, []


def merge(channels, seen, k):
    """Weighted round robin with deduplication, including for k=1."""
    active = [(weight, iter(items)) for weight, items in channels if items]
    credits = [0] * len(active)
    seen = set(seen)
    result = []
    while active and len(result) < k:
        for i, (weight, _) in enumerate(active):
            credits[i] += weight
        i = max(range(len(active)), key=credits.__getitem__)
        credits[i] -= sum(weight for weight, _ in active)
        for item in active[i][1]:
            if item["movie_id"] not in seen:
                result.append(item)
                seen.add(item["movie_id"])
                break
        else:
            active.pop(i)
            credits.pop(i)
    return result


def round_robin(sources, top_k):
    """Alternate channel order each round, keeping each movie once."""
    result = {}
    for turn, group in enumerate(zip_longest(*sources)):
        for item in reversed(group) if turn % 2 else group:
            if item is not None:
                result.setdefault(item["movie_id"], item)
            if len(result) >= top_k:
                return list(result.values())
    return list(result.values())
