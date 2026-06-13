"""Replace entity spans in text with ``[ID:…]`` markers (comma-separated if several)."""

from __future__ import annotations

from typing import Iterable, List, Sequence


def annotate_text(
    text: str,
    entities: Sequence[dict],
    target_ids: Iterable[str],
    *,
    allow_multiple_ids_per_mention: bool = False,
) -> str:
    """Tag mentions that overlap ``target_ids``.

    For each such mention, ``entity_ids`` is restricted to ids that appear in
    ``target_ids``. The span is replaced by ``[ID:x]`` for a single id.

    If ``allow_multiple_ids_per_mention`` is true, one text mention may
    keep several ids and become ``[ID:x,y,...]`` (order follows the filtered
    list). If false, more than one id after filtering raises ``ValueError``.

    Does not mutate entries in ``entities``; builds shallow copies with filtered
    ``entity_ids``.
    """
    targets = {str(x) for x in target_ids}

    to_annotate: List[dict] = []
    for entity in entities:
        ids = entity.get("entity_ids")
        kept = [eid for eid in ids if eid in targets]
        if not kept:
            continue
        to_annotate.append({**entity, "entity_ids": kept})

    to_annotate.sort(key=lambda e: e["span"][0], reverse=True)

    out = text
    for entity in to_annotate:
        start, end = entity["span"]
        ids = entity["entity_ids"]
        if not allow_multiple_ids_per_mention and len(ids) != 1:
            raise ValueError(
                "Expected exactly one id in target set per mention after filtering "
                "(allow_multiple_ids_per_mention is false); "
                f"got {ids!r} at span {entity['span']!r}"
            )
        label = ",".join(str(x) for x in ids)
        out = out[:start] + f"[ID:{label}]" + out[end:]

    return out
