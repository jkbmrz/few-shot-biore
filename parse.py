from __future__ import annotations

import argparse
import json
import os
import re
import sys
from typing import Any, Final

from tqdm import tqdm

# Tab-separated row shapes (field counts including PMID).
_N_FIELDS_ENTITY = 6
_N_FIELDS_RELATION = 5
_N_FIELDS_DIRECTION = 4

# Entity types included in the baseline
ALLOWED_ENTITY_TYPES = {
    "GeneOrGeneProduct",
    "ChemicalEntity",
    "SequenceVariant",
    "DiseaseOrPhenotypicFeature",
}

# Relation types included in the baseline
ALLOWED_RELATION_TYPES = {
    "Positive_Correlation",
    "Negative_Correlation",
    "Bind",
    "Cotreatment",
    "None",
    "Association",
    "Conversion",
    "Comparison",
    "Drug_Interaction",
}


def _parse_args() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--input",
        "-i",
        help=f"Input .pubtator file (default: %(default)s)",
    )
    p.add_argument(
        "--output",
        "-o",
        help=f"Output .json path (default: %(default)s)",
    )
    return p.parse_args()


def _split_documents(raw: str) -> list[str]:
    """Split corpus text on blank lines into one string per document."""
    chunks = re.split(r"\n\s*\n", raw.strip())
    return [c.strip() for c in chunks if c.strip()]


def _parse_title_or_abstract_line(line: str) -> tuple[str, str, str] | None:
    """If ``line`` is ``PMID|t|...`` or ``PMID|a|...``, return ``(pmid, kind, text)``."""
    if "|" not in line:
        return None
    pmid, rest = line.split("|", 1)
    if "|" not in rest:
        return None
    kind, text = rest.split("|", 1)
    if kind not in ("t", "a"):
        return None
    return pmid, kind, text


def _unordered_pair_key(a: str, b: str) -> tuple[str, str]:
    """Hashable key for an unordered pair of identifiers (sorted lexicographically)."""
    x, y = sorted((a, b))
    return (x, y)


def _parse_entity_id_field(field: str) -> list[str]:
    """Split a PubTator ID column on commas; empty tokens are dropped."""
    return list(set([part.strip() for part in field.split(",") if part.strip()]))


def _entity_record(
    mention: str, entity_ids: list[str], etype: str, start: int, end: int
) -> dict[str, Any]:
    return {
        "entity_name": mention,
        "entity_ids": entity_ids,
        "entity_type": etype,
        "span": [start, end],
    }


def _relation_record(
    id_a: str,
    id_b: str,
    relation_type: str,
    direction_origin: str | None,
) -> dict[str, Any]:
    return {
        "entity_pair": sorted((id_a, id_b)),
        "relation_type": relation_type,
        "direction_origin": direction_origin,
    }


def _block_pmid(current: str | None, line_pmid: str) -> str:
    """Return the document PMID for this block, enforcing a single PMID per block."""
    if current is None:
        return line_pmid
    if current != line_pmid:
        raise ValueError(
            f"Inconsistent PMID within one document block: {current!r} vs {line_pmid!r}"
        )
    return current


def _em_for_document(doc: dict[str, Any], doc_id: str) -> dict[str, dict[str, str]]:
    """``entity_id -> {name, type}`` for one doc (same rules as ``entity_metadata.py``)."""
    meta: dict[str, dict[str, str]] = {}
    for mention_idx, ent in enumerate(doc.get("entities") or []):
        if not isinstance(ent, dict):
            continue
        raw = ent.get("entity_ids")
        if raw is None:
            raw = ent.get("entity_id")
        if raw is None:
            eids: list[str] = []
        elif isinstance(raw, list):
            eids = [str(x) for x in raw if x is not None]
        else:
            eids = [str(raw)]
        if not eids:
            continue
        for eid in eids:
            meta.setdefault(eid, {"name": "UNKNOWN", "type": "Unknown"})

        etype = ent.get("entity_type")
        if etype is not None and str(etype).strip() != "":
            etype_str = str(etype)
            for eid in eids:
                rec = meta[eid]
                if rec["type"] == "Unknown":
                    rec["type"] = etype_str
                elif rec["type"] != etype_str:
                    raise ValueError(
                        f"Inconsistent entity_type for entity_id {eid!r} within document "
                        f"{doc_id!r}: {rec['type']!r} vs {etype_str!r} "
                        f"(entity list index {mention_idx})"
                    )

        ename = (ent.get("entity_name") or "").strip()
        if ename:
            for eid in eids:
                rec = meta[eid]
                if rec["name"] == "UNKNOWN" or len(ename) < len(rec["name"]):
                    rec["name"] = ename

    return {eid: meta[eid] for eid in sorted(meta)}


def _attach_entity_metadata(data: dict[str, Any]) -> None:
    for doc_id, doc in data.items():
        if isinstance(doc, dict):
            doc["entity_metadata"] = _em_for_document(doc, str(doc_id))


def parse_pubtator_data(pubtator_path: str) -> dict[str, Any]:
    """Parse a ``.pubtator`` file into a PMID-keyed JSON-serializable dict.

    Args:
        pubtator_path: Path to the corpus file (UTF-8).

    Returns:
        Mapping ``pmid -> {"text", "entities", "relations", "entity_metadata"}``. Field
        definitions are described in the module docstring at the top of this file.

    Raises:
        ValueError: If a line is malformed or PMIDs disagree within one document block.
        OSError: If the file cannot be read.
    """
    with open(pubtator_path, encoding="utf-8") as f:
        raw = f.read()

    data: dict[str, Any] = {}
    blocks = _split_documents(raw)

    for block in tqdm(blocks, desc="PubTator documents", unit="doc"):
        lines = [ln.rstrip("\n") for ln in block.split("\n") if ln.strip()]
        pmid: str | None = None
        title: str | None = None
        abstract: str | None = None
        directions: dict[tuple[str, str], str] = {}
        relations: list[tuple[str, str, str]] = []

        for line in lines:
            passage = _parse_title_or_abstract_line(line)
            if passage is not None:
                doc_pmid, kind, passage_text = passage
                pmid = _block_pmid(pmid, doc_pmid)
                if kind == "t":
                    title = passage_text
                else:
                    abstract = passage_text
                continue

            if "\t" not in line:
                raise ValueError(
                    "Expected a tab-separated row after title/abstract lines; "
                    f"got: {line!r}"
                )

            parts = line.split("\t")

            if len(parts) == _N_FIELDS_ENTITY:
                pmid = _block_pmid(pmid, parts[0])
                start, end = int(parts[1]), int(parts[2])
                ename, etype = parts[3], parts[4]
                entity_ids = _parse_entity_id_field(parts[5])
                if etype not in ALLOWED_ENTITY_TYPES:
                    continue
                if entity_ids == [] or entity_ids == ["-"]:
                    continue  # relations are not labeled for entities without IDs
                rec = _entity_record(ename, entity_ids, etype, start, end)
                bucket = data.setdefault(
                    pmid,
                    {"text": "", "entities": [], "relations": []},
                )
                if rec not in bucket["entities"]:
                    bucket["entities"].append(rec)

            elif len(parts) == _N_FIELDS_RELATION:
                pmid = _block_pmid(pmid, parts[0])
                rel_type = parts[1]
                a, b = parts[2], parts[3]
                if rel_type in ALLOWED_RELATION_TYPES:
                    relations.append((rel_type, a, b))

            elif len(parts) == _N_FIELDS_DIRECTION:
                pmid = _block_pmid(pmid, parts[0])
                a, b = parts[1], parts[2]
                subj = parts[-1].split(":", 1)[1]  # remove "Subject:" prefix
                directions[_unordered_pair_key(a, b)] = subj

            else:
                raise ValueError(
                    f"Expected {_N_FIELDS_ENTITY}, {_N_FIELDS_RELATION}, or "
                    f"{_N_FIELDS_DIRECTION} tab-separated fields; got {len(parts)}: {line!r}"
                )

        if pmid is None:
            continue

        if title is None or abstract is None:
            raise ValueError(
                f"Document block for PMID {pmid!r} is missing title or abstract row."
            )

        text = f"{title} {abstract}".strip()
        doc = data.setdefault(pmid, {"text": "", "entities": [], "relations": []})
        doc["text"] = text

        for rel_type, id_a, id_b in relations:
            rel_origin = directions.get(_unordered_pair_key(id_a, id_b))
            if rel_origin is not None and rel_origin not in (id_a, id_b):
                raise ValueError(
                    f"PMID {pmid}: direction subject {rel_origin!r} is not an endpoint "
                    f"of the relation pair ({id_a!r}, {id_b!r})."
                )
            rel = _relation_record(id_a, id_b, rel_type, rel_origin)
            if rel not in doc["relations"]:
                doc["relations"].append(rel)

    _attach_entity_metadata(data)
    return data


def main() -> None:
    args = _parse_args()

    out_abs = os.path.abspath(args.output)
    out_dir = os.path.dirname(out_abs)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    data = parse_pubtator_data(args.input)

    with open(out_abs, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    print(f"Wrote {len(data)} documents to {out_abs}", file=sys.stderr)


if __name__ == "__main__":
    main()
