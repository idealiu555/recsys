"""One chronological rating per movie. Break frequency ties by recency."""

import json
from collections import Counter

RECENT = 10


def parse_genres(value):
    """Normalize MovieLens and IMDb tags before storage and training."""
    tags = value.split("|") if isinstance(value, str) else value
    if not isinstance(tags, list):
        return []
    return [tag for tag in map(str.strip, tags) if tag not in ("", r"\N", "(no genres listed)")]


def preferences(feedback):
    """Input is the latest ratings, newest first, as (rating, genre list)."""
    counts = Counter()
    rewards = Counter()
    for rating, genres in feedback:
        for tag in dict.fromkeys(genres or []):
            if tag:
                counts[tag] += 1
                rewards[tag] += rating / 10
    return {
        "frequent_genres": [tag for tag, _ in counts.most_common(3)],
        "genre_stats": {tag: (count, rewards[tag]) for tag, count in counts.items()},
    }


def cached_profile(client, uid):
    # A live snapshot, including an empty one after deletion, supersedes bulk ingestion.
    live, snapshot = client.mget(f"user:{uid}:live", f"user:{uid}:snapshot")
    value = live or snapshot
    return json.loads(value) if value else {}
