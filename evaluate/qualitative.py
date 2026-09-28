import random
from typing import Any

RelationEdge = tuple[str, str, str]
PairKey = tuple[str, RelationEdge]
RelationKey = tuple[str, str, RelationEdge]
EvaluationKey = PairKey | RelationKey


def sample_items(items: list[str], n: int, seed: int) -> list[str]:
    """Deterministic random sample of up to n items."""
    ordered = sorted(items)
    rng = random.Random(seed)
    if n >= len(ordered):
        rng.shuffle(ordered)
        return ordered
    if n <= 0:
        return []
    return rng.sample(ordered, n)


def format_key(key: EvaluationKey, names_by_id: dict[str, str]) -> str:
    """Format a PairKey or RelationKey as a human-readable line."""
    if len(key) == 3:
        _, label, edge = key  # RelationKey
        _, left, right = edge
        left_name = names_by_id.get(left, left)
        right_name = names_by_id.get(right, right)
        return f"{left_name} --{label}--> {right_name}"
    _, edge = key  # PairKey
    _, left, right = edge
    left_name = names_by_id.get(left, left)
    right_name = names_by_id.get(right, right)
    return f"{left_name} -- {right_name}"


def keys_for_pmid(keys: set[EvaluationKey], pmid: str) -> list[EvaluationKey]:
    return sorted(
        (key for key in keys if key[0] == pmid),
        key=lambda k: tuple("" if part is None else part for part in k),
    )


def print_section(title: str, lines: list[str]) -> None:
    print(title)
    print("-" * 50)
    if lines:
        for line in lines:
            print(line)
    else:
        print("(none)")
    print()


def build_names_for_doc(doc_body: dict[str, Any]) -> dict[str, str]:
    """Build entity_id -> entity_name for a single document."""
    names: dict[str, str] = {}
    entities = doc_body.get("entities")
    if not isinstance(entities, list):
        return names
    for entity in entities:
        if not isinstance(entity, dict):
            continue
        name = entity.get("entity_name")
        ids = entity.get("entity_ids")
        if not isinstance(name, str) or not isinstance(ids, list):
            continue
        for entity_id in ids:
            if entity_id is not None:
                names[str(entity_id)] = name
    return names


def get_doc_for_pmid(gold_payload: Any, pmid: str) -> dict[str, Any]:
    """Extract a single document dict from gold_payload by pmid."""
    if isinstance(gold_payload, dict) and isinstance(gold_payload.get("results"), list):
        for doc in gold_payload["results"]:
            if not isinstance(doc, dict):
                continue
            doc_pmid = doc.get("pmid") or doc.get("doc_id") or doc.get("id")
            if str(doc_pmid) == pmid:
                return doc
        return {}
    if isinstance(gold_payload, dict):
        doc_body = gold_payload.get(pmid)
        if isinstance(doc_body, dict):
            return doc_body
    return {}


def print_error_examples(
    gold_set: set[EvaluationKey],
    pred_set: set[EvaluationKey],
    *,
    gold_payload: Any,
    n: int,
) -> None:
    true_positives = gold_set & pred_set
    false_positives = pred_set - gold_set
    false_negatives = gold_set - pred_set
    pmids = sorted({key[0] for key in gold_set | pred_set})
    shown_pmids = sample_items(pmids, n, 0)

    print()
    print(
        f"Qualitative analysis ({len(shown_pmids)} documents shown / "
        f"{len(pmids)} total):"
    )

    for pmid in shown_pmids:
        gold_doc = get_doc_for_pmid(gold_payload, pmid)
        text = gold_doc.get("text")
        if not isinstance(text, str):
            text = "(no text)"
        names_by_id = build_names_for_doc(gold_doc)

        gold_lines = [format_key(k, names_by_id) for k in keys_for_pmid(gold_set, pmid)]
        tp_lines = [
            format_key(k, names_by_id) for k in keys_for_pmid(true_positives, pmid)
        ]
        fp_lines = [
            format_key(k, names_by_id) for k in keys_for_pmid(false_positives, pmid)
        ]
        fn_lines = [
            format_key(k, names_by_id) for k in keys_for_pmid(false_negatives, pmid)
        ]

        print()
        print("=" * 50)
        print(f"PMID: {pmid}")
        print()
        print_section("TEXT", [text])
        print_section("GOLD", gold_lines)
        print_section("TP", tp_lines)
        print_section("FP", fp_lines)
        print_section("FN", fn_lines)
