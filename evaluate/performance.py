import argparse
import json
from pathlib import Path
from typing import Any

# Keep order stable for report readability.
VALID_RELATION_TYPES = [
    "Positive",
    "Negative",
    "Bind",
    "Cotreatment",
    "None",
    "Association",
    "Conversion",
    "Comparison",
    "Drug_Interaction",
]

CANONICAL_LABELS = {
    "positive": "Positive",
    "positive_correlation": "Positive",
    "negative": "Negative",
    "negative_correlation": "Negative",
    "bind": "Bind",
    "cotreatment": "Cotreatment",
    "none": "None",
    "association": "Association",
    "conversion": "Conversion",
    "comparison": "Comparison",
    "drug_interaction": "Drug_Interaction",
}

RelationEdge = tuple[str, str, str]
PairKey = tuple[str, RelationEdge]
RelationKey = tuple[str, str, RelationEdge]
EvaluationKey = PairKey | RelationKey

from qualitative import print_error_examples


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate RE predictions by relation pair and optionally relation type."
    )
    parser.add_argument(
        "--gold",
        type=Path,
        required=True,
        help="Gold JSON file path",
    )
    parser.add_argument(
        "--pred",
        type=Path,
        required=True,
        help="Prediction JSON file path",
    )
    parser.add_argument(
        "--ignore-classes",
        nargs="+",
        default=[],
        metavar="LABEL",
        help="Relation labels/classes to ignore.",
    )
    parser.add_argument(
        "--eval_rt",
        dest="eval_rt",
        action="store_true",
        help="Also evaluate relation types.",
    )
    parser.add_argument(
        "--list_errors",
        type=int,
        default=None,
        metavar="N",
        help="Show N example documents with errors for qualitative analysis.",
    )
    return parser.parse_args()


def load_json(path: Path) -> Any:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def canonical_label(value: str | None) -> str | None:
    """Normalize labels to expected title-cased values."""
    if value is None:
        return None
    return CANONICAL_LABELS.get(str(value).strip().lower())


def normalize_documents(payload: Any) -> list[dict[str, Any]]:
    """Convert supported payload shapes into a minimal common schema.

    Output schema per document:
    - `pmid`: string document identifier
    - `relations`: list of relation entries
    """
    if isinstance(payload, dict) and isinstance(payload.get("results"), list):
        # Prediction shape: {"results": [{"pmid": ..., "relations": [...]}, ...]}
        documents: list[dict[str, Any]] = []
        for doc in payload["results"]:
            if not isinstance(doc, dict):
                continue
            pmid = doc.get("pmid") or doc.get("doc_id") or doc.get("id")
            if pmid is None:
                continue
            relations = doc.get("relations")
            if not isinstance(relations, list):
                relations = doc.get("pairs")  # legacy
            if not isinstance(relations, list):
                relations = []
            documents.append({"pmid": str(pmid), "relations": relations})
        return documents

    # Gold shape: {"<pmid>": {"relations": [...], ...}, ...}
    if (
        isinstance(payload, dict)
        and payload
        and all(isinstance(value, dict) for value in payload.values())
    ):
        documents: list[dict[str, Any]] = []
        for doc_id, doc_body in payload.items():
            relations = doc_body.get("relations")
            if not isinstance(relations, list):
                relations = []
            documents.append({"pmid": str(doc_id), "relations": relations})
        return documents

    raise ValueError(
        "Unsupported JSON shape. Expected dict with `results` or dict keyed by document IDs."
    )


def relation_keys_for_entry(
    doc_id: str,
    entry: dict[str, Any],
) -> list[RelationKey]:
    """Build one label-aware normalized relation key for a single entry."""
    label = canonical_label(entry.get("relation_type"))

    entity_pair = entry["entity_pair"]
    if len(entity_pair) != 2:
        raise ValueError(f"Expected entity_pair of length 2, got: {entry}")
    left, right = str(entity_pair[0]), str(entity_pair[1])
    ordered = tuple(sorted((left, right)))
    edge: RelationEdge = ("undirected", ordered[0], ordered[1])
    return [(doc_id, label, edge)]


def build_relation_set(
    documents: list[dict[str, Any]],
    *,
    ignore_classes: set[str] | None = None,
    eval_rt: bool = False,
) -> set[EvaluationKey]:
    """Collect a deduplicated set of normalized relation keys."""
    relation_set: set[EvaluationKey] = set()
    ignored = ignore_classes or set()
    for document in documents:
        pmid = document.get("pmid")
        relations = document.get("relations")
        if pmid is None:
            raise ValueError(f"Document ID is missing: {document}")
        if relations is None:
            raise ValueError(f"Relations are missing: {document}")
        for relation in relations:
            keys = relation_keys_for_entry(pmid, relation)
            if ignored:
                keys = [key for key in keys if key[1] not in ignored]
            if eval_rt:
                relation_set.update(keys)
            else:
                relation_set.update((key[0], key[2]) for key in keys)
    return relation_set


def summarize_token_usage(payload: Any) -> dict[str, int]:
    rows: list[tuple[int, int]] = []
    for result in payload.get("results", []):
        if "subset_calls" in result:
            items = result.get("subset_calls", [])
        else:
            items = result.get("relations", [])
        for item in items:
            usage = item.get("usage", {})
            rows.append(
                (
                    int(usage.get("prompt_tokens", 0) or 0),
                    int(usage.get("completion_tokens", 0) or 0),
                )
            )
    prompt_total = sum(p for p, _ in rows)
    completion_total = sum(c for _, c in rows)
    return {
        "calls": len(rows),
        "prompt_tokens": prompt_total,
        "completion_tokens": completion_total,
        "total_tokens": prompt_total + completion_total,
    }


def prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def evaluate(
    gold_set: set[EvaluationKey], pred_set: set[EvaluationKey]
) -> tuple[int, int, int, float, float, float]:
    tp = len(gold_set & pred_set)
    fp = len(pred_set - gold_set)
    fn = len(gold_set - pred_set)
    precision, recall, f1 = prf(tp, fp, fn)
    return tp, fp, fn, precision, recall, f1


def print_report(
    gold_path: Path,
    pred_path: Path,
    gold_set: set[EvaluationKey],
    pred_set: set[EvaluationKey],
    *,
    ignore_classes: list[str],
    eval_rt: bool,
) -> None:
    tp, fp, fn, precision, recall, f1 = evaluate(gold_set, pred_set)
    if eval_rt:
        print("Evaluation (undirected relation pair + label)")
    else:
        print("Evaluation (undirected relation pair)")
    print(f"Gold file: {gold_path}")
    print(f"Pred file: {pred_path}")
    print(f"Ignoring: {ignore_classes}")
    print()
    print("Overall micro:")
    print(f"  TP = {tp}")
    print(f"  FP = {fp}")
    print(f"  FN = {fn}")
    print(f"  Precision = {precision:.4f}")
    print(f"  Recall    = {recall:.4f}")
    print(f"  F1        = {f1:.4f}")
    if eval_rt:
        print()
        print("Per relation type:")

        per_class_f1: list[float] = []
        for label in VALID_RELATION_TYPES:
            if label in ignore_classes:
                continue
            gold_label = {item for item in gold_set if item[1] == label}
            pred_label = {item for item in pred_set if item[1] == label}
            ltp, lfp, lfn, lp, lr, lf = evaluate(gold_label, pred_label)
            per_class_f1.append(lf)
            print(
                f"  {label:<16} TP={ltp:<5} FP={lfp:<5} FN={lfn:<5} "
                f"P={lp:.4f} R={lr:.4f} F1={lf:.4f}"
            )

        macro_f1 = sum(per_class_f1) / len(per_class_f1) if per_class_f1 else 0.0
        print()
        print("Overall macro:")
        print(f"  F1 (avg per class) = {macro_f1:.4f}")


def main() -> None:
    args = parse_args()

    if not args.gold.is_file():
        raise SystemExit(f"Gold file not found: {args.gold}")
    if not args.pred.is_file():
        raise SystemExit(f"Prediction file not found: {args.pred}")
    if args.list_errors is not None and args.list_errors < 0:
        raise SystemExit(f"--list_errors must be >= 0, got: {args.list_errors}")

    gold_payload = load_json(args.gold)
    gold_documents = normalize_documents(gold_payload)
    pred_payload = load_json(args.pred)
    pred_documents = normalize_documents(pred_payload)

    gold_set = build_relation_set(
        gold_documents,
        ignore_classes=args.ignore_classes,
        eval_rt=args.eval_rt,
    )
    pred_set = build_relation_set(
        pred_documents,
        ignore_classes=args.ignore_classes,
        eval_rt=args.eval_rt,
    )

    print_report(
        args.gold,
        args.pred,
        gold_set,
        pred_set,
        ignore_classes=args.ignore_classes,
        eval_rt=args.eval_rt,
    )

    stats = summarize_token_usage(pred_payload)
    print()
    print("Token usage:")
    print(f"  API calls:         {stats['calls']:,}")
    print(f"  Input tokens:      {stats['prompt_tokens']:,}")
    print(f"  Output tokens:     {stats['completion_tokens']:,}")
    print(f"  Total tokens:      {stats['total_tokens']:,}")

    if args.list_errors is not None:
        print_error_examples(
            gold_set,
            pred_set,
            gold_payload=gold_payload,
            n=args.list_errors,
        )


if __name__ == "__main__":
    main()
