"""Select by frontier value; cap new work without excluding large columns."""


def select_source(frontier, acquired, counts, remaining_pairs, *, prefer_complete=False):
    ranked = []
    for source, weight in enumerate(frontier):
        if weight <= 0 or source in acquired:
            continue
        count = int(counts[source])
        if count and remaining_pairs <= 0:
            continue
        ranked.append((float(weight)/(1+count), float(weight), -source, source, count))
    if not ranked:
        return None
    if prefer_complete:
        # This is an optional bounded completion pass. The supervisor must
        # alternate it with ordinary passes, which retain large-column progress.
        complete = [row for row in ranked if row[-1] <= remaining_pairs]
        if complete:
            ranked = complete
    *_, source, count = max(ranked)
    return source, count


def budgeted_pairs(needed, remaining_pairs):
    """Keep deterministic pair order and never exceed the remaining stage cap."""
    return needed[:max(0, int(remaining_pairs))]
