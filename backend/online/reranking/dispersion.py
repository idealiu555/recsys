"""Stable, joint genre and decade dispersion."""

from collections import Counter


def genre(item):
    tags = item.get("genres")
    return tags[0] if tags else None


def decade(item):
    year = item.get("year") or item.get("startYear")
    return int(year) // 10 if year else None


def disperse(items, fields=(genre, decade), limit=2):
    """Preserve rank when possible. Reserve separators for overrepresented values."""
    remaining = [(item, tuple(f(item) for f in fields)) for item in items]
    counts = [Counter(keys[j] for _, keys in remaining) for j in range(len(fields))]
    runs = [(None, 0)] * len(fields)
    result = []
    while remaining:
        # If all other items are needed as separators, the dominant value must go next.
        required = []
        for counter in counts:
            value, n = counter.most_common(1)[0]
            required.append(value if n > limit * (len(remaining) - n) else None)

        def penalty(pair, required=required):
            violations = missed = 0
            for value, (last, length), need in zip(pair[1], runs, required):
                violations += value is not None and value == last and length >= limit
                missed += need is not None and need != value
            return violations, missed

        index = min(range(len(remaining)), key=lambda i: penalty(remaining[i]))
        item, keys = remaining.pop(index)
        for j, value in enumerate(keys):
            counts[j][value] -= 1
            last, length = runs[j]
            runs[j] = value, length + 1 if value == last else 1
        result.append(item)
    return result
