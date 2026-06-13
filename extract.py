import argparse
import asyncio
from collections import Counter, defaultdict
from datetime import datetime
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from openai import AsyncOpenAI
from tqdm.asyncio import tqdm_asyncio

from utils.vllm_backend import (
    VLLMOfflineClient,
)
from utils.prompt.annotate_text import annotate_text
from utils.prompt.make import make_chat_prompts
from utils.subset.entities import k_entity_subsets

VALID_ENTITY_PAIR_TYPES = {
    ("GeneOrGeneProduct", "GeneOrGeneProduct"),
    ("GeneOrGeneProduct", "ChemicalEntity"),
    # ("GeneOrGeneProduct", "SequenceVariant"), # not in BioREDirect
    ("GeneOrGeneProduct", "DiseaseOrPhenotypicFeature"),
    ("ChemicalEntity", "ChemicalEntity"),
    ("ChemicalEntity", "SequenceVariant"),
    ("ChemicalEntity", "DiseaseOrPhenotypicFeature"),
    ("SequenceVariant", "SequenceVariant"),
    ("SequenceVariant", "DiseaseOrPhenotypicFeature"),
    # ("DiseaseOrPhenotypicFeature", "DiseaseOrPhenotypicFeature"), # not in BioREDirect
}

RELATION_TYPE_CANONICAL = {
    "positive": "Positive",  # Positive_Correlation
    "negative": "Negative",  # Negative_Correlation
    "bind": "Bind",
    "cotreatment": "Cotreatment",
    "none": "None",
    "association": "Association",
    "conversion": "Conversion",
    "comparison": "Comparison",
    "drug_interaction": "Drug_Interaction",
    "druginteraction": "Drug_Interaction",
}

TRIPLET_RE = re.compile(r"\(\s*([^,\s]+)\s*,\s*([^,\s]+)\s*,\s*([^,\s]+)\s*\)")
MAX_CHAT_COMPLETION_ATTEMPTS = 5


def parse_args() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input-path",
        help="Path to input dataset JSON.",
        required=True,
    )
    parser.add_argument(
        "--output-path",
        help=(
            "Directory: a new .json filename is created from args and start time. "
            "Path ending in .json: that file must already exist (resume)."
        ),
        required=True,
    )
    parser.add_argument(
        "--base-url",
        default="http://localhost:8000/v1",
    )
    parser.add_argument(
        "--model",
        required=True,
    )
    parser.add_argument(
        "--vllm-backend",
        choices=["online", "offline"],
        default="online",
        help="Run against an OpenAI-compatible server or local vLLM offline engine.",
    )
    parser.add_argument(
        "--chat-config-path",
        default=None,
        help="Path to JSON file with kwargs for chat.completions.create.",
    )
    parser.add_argument(
        "--api-key",
        default="none",
    )
    parser.add_argument(
        "--task-type",
        choices=["classification", "generation"],
        help="Run pair classification or full relation generation.",
        required=True,
    )
    parser.add_argument(
        "--subset-k",
        type=int,
        default=999,
        help="Generation only: k for k_entity_subsets (k>n clamped to n).",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        help="Online: max concurrent requests. Offline: vLLM generation batch size.",
        default=16,
    )
    return parser.parse_args()


def _filename_slug(s: str, max_len: int = 96) -> str:
    t = re.sub(r"[^a-zA-Z0-9._-]+", "_", s.strip()).strip("_")
    return t[:max_len] if len(t) > max_len else t


def resolve_output_json_path(
    output_path_arg: str, args: argparse.Namespace, started_at: datetime
) -> Path:
    p = Path(output_path_arg)
    if p.suffix.lower() == ".json":
        if not p.is_file():
            raise FileNotFoundError(
                f"Output file must exist to resume: {p} "
                "(use a directory to start a new run)."
            )
        return p
    p.mkdir(parents=True, exist_ok=True)
    parts = [
        _filename_slug(Path(args.input_path).stem or "input"),
        args.task_type,
        _filename_slug(str(args.model).replace("/", "_")),
        f"c{args.concurrency}",
    ]
    if args.task_type == "generation":
        parts.append(f"k{args.subset_k}")
    if args.chat_config_path:
        parts.append(_filename_slug(Path(args.chat_config_path).stem))
    parts.append(started_at.strftime("%Y%m%d_%H%M%S"))
    return p / ("_".join(parts) + ".json")


def valid_entity_pair(
    pair: Sequence[str],
    entity_metadata: Dict[str, Dict[str, str]],
    entities: Sequence[dict],
) -> bool:
    """True if the pair has an allowed type combination and is not two IDs of the same entity."""
    id_a, id_b = str(pair[0]), str(pair[1])
    ta = str((entity_metadata.get(id_a) or {}).get("type") or "")
    tb = str((entity_metadata.get(id_b) or {}).get("type") or "")
    if (ta, tb) not in VALID_ENTITY_PAIR_TYPES and (
        tb,
        ta,
    ) not in VALID_ENTITY_PAIR_TYPES:
        return False
    for ent in entities:
        eids = ent.get("entity_ids")
        if id_a in eids and id_b in eids:
            return False
    return True


def table_entities(
    ids: Sequence[str], entity_metadata: Dict[str, Dict[str, str]]
) -> str:
    lines = []
    for entity_id in ids:
        rec = entity_metadata.get(entity_id) or {}
        entity_type = rec.get("type")
        entity_name = rec.get("name")
        lines.append(f"{entity_id}|{entity_type}|{entity_name}")
    return "\n".join(lines) + ("\n" if lines else "")


def canonical_relation_type(text: str) -> str | None:
    key = text.strip().lower()
    return RELATION_TYPE_CANONICAL.get(key)


def parse_classification_output(raw_text: str) -> str:
    text = raw_text.strip()
    if not text:
        return "None"
    first_line = text.splitlines()[0].strip()
    first_word = re.sub(r"[^A-Za-z]", "", first_line.split()[0]) if first_line else ""
    return canonical_relation_type(first_word) or "None"


def parse_generation_output(raw_text: str) -> List[dict]:
    results = []
    seen = set()

    for id_a, id_b, relation_type in TRIPLET_RE.findall(raw_text):
        relation_raw = relation_type.strip()
        relation_norm = canonical_relation_type(relation_raw)
        if relation_norm is None:
            continue

        key = (id_a.strip(), id_b.strip(), relation_norm)
        if key in seen:
            continue
        seen.add(key)
        results.append(
            {
                "entity_pair": [str(key[0]), str(key[1])],
                "relation_type": key[2],
            }
        )
    return results


def join_relations_majority_vote(
    all_relations: Sequence[dict],
) -> List[dict]:
    """
    Join relations extracted from multiple subset calls using majority vote.

    For each entity pair:
    - count relation_type votes across all subset outputs
    - keep only if there is a single strict majority winner
    - drop pairs with ties / no clear winner
    """
    pair_counts: defaultdict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    for rel in all_relations:
        ep = rel.get("entity_pair")
        pair = (str(ep[0]), str(ep[1]))
        pair_counts[pair][rel["relation_type"]] += 1

    relations: List[dict] = []
    for pair, counter in pair_counts.items():
        max_count = max(counter.values())
        top_relation_types = [rt for rt, c in counter.items() if c == max_count]
        if len(top_relation_types) != 1:
            continue

        relations.append(
            {
                "entity_pair": [pair[0], pair[1]],
                "relation_type": top_relation_types[0],
            }
        )

    return relations


def load_chat_completion_kwargs(path: str | None) -> Dict[str, Any]:
    if not path:
        return {}

    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    if not isinstance(payload, dict):
        raise ValueError("Chat config must be a JSON object.")

    return payload


async def run_chat_completion(
    client: Any,
    model: str,
    system_prompt: str,
    user_prompt: str,
    chat_completion_kwargs: Dict[str, Any],
    semaphore: asyncio.Semaphore,
) -> Tuple[str, Dict[str, int]]:
    messages = [
        {
            "role": "system",
            "content": [{"type": "text", "text": system_prompt}],
        },
        {
            "role": "user",
            "content": [{"type": "text", "text": user_prompt}],
        },
    ]
    content = ""
    usage = {}
    for attempt in range(MAX_CHAT_COMPLETION_ATTEMPTS):
        try:
            async with semaphore:
                if isinstance(client, VLLMOfflineClient):
                    response = await client.complete(messages)
                else:
                    response = await client.chat.completions.create(
                        model=model,
                        messages=messages,
                        **chat_completion_kwargs,
                    )
        except Exception as e:
            print(f"chat completion error: {e}")
            continue
        content = response.choices[0].message.content or ""
        usage_raw = getattr(response, "usage", None)
        usage = (
            {
                "prompt_tokens": int(getattr(usage_raw, "prompt_tokens", 0) or 0),
                "completion_tokens": int(
                    getattr(usage_raw, "completion_tokens", 0) or 0
                ),
            }
            if usage_raw is not None
            else {}
        )
        if attempt < MAX_CHAT_COMPLETION_ATTEMPTS - 1 and not content.strip():
            continue  # retrying after empty response
        break

    return content, usage


async def extract_generation_for_pmid(
    client: Any,
    model: str,
    chat_completion_kwargs: Dict[str, Any],
    pmid: str,
    content: dict,
    semaphore: asyncio.Semaphore,
    subset_k: int,
) -> dict:
    text = content["text"]
    entities = content["entities"]
    entity_metadata = content["entity_metadata"]

    unique_ids = entity_metadata.keys()
    k_id_subsets = k_entity_subsets(unique_ids, subset_k)

    async def run_subset(subset: Sequence[str]) -> Tuple[str, dict]:
        text_annotated = annotate_text(
            text, entities, subset, allow_multiple_ids_per_mention=True
        )
        entity_table = table_entities(subset, entity_metadata)
        system_prompt, user_prompt = make_chat_prompts(
            "generation", text_annotated, entity_table
        )
        raw_output, usage = await run_chat_completion(
            client,
            model,
            system_prompt,
            user_prompt,
            chat_completion_kwargs,
            semaphore,
        )
        return raw_output, {"subset": list(subset), "usage": usage}

    results = await asyncio.gather(*[run_subset(subset) for subset in k_id_subsets])

    all_relations = []
    raw_outputs = []
    subset_calls = []
    for raw_output, call_rec in results:
        raw_outputs.append(raw_output.strip())
        subset_calls.append(call_rec)
        all_relations.extend(parse_generation_output(raw_output))

    relations = join_relations_majority_vote(all_relations)
    relations = [
        rel
        for rel in relations
        if valid_entity_pair(rel["entity_pair"], entity_metadata, entities)
    ]

    return {
        "pmid": pmid,
        "task_type": "generation",
        "num_entities": len(unique_ids),
        "num_subsets": len(k_id_subsets),
        "num_relations": len(relations),
        "subset_calls": subset_calls,
        "relations": relations,
        "raw_output": "\n\n".join(raw_outputs),
    }


async def extract_classification_for_pmid(
    client: Any,
    model: str,
    chat_completion_kwargs: Dict[str, Any],
    pmid: str,
    content: dict,
    semaphore: asyncio.Semaphore,
) -> dict:
    text = content["text"]
    entities = content["entities"]
    entity_metadata = content["entity_metadata"]

    unique_ids = entity_metadata.keys()
    pairs = [
        p
        for p in k_entity_subsets(unique_ids, 2)
        if valid_entity_pair(p, entity_metadata, entities)
    ]

    async def classify_pair(pair: Tuple[str, str]) -> dict:
        text_annotated = annotate_text(
            text, entities, pair, allow_multiple_ids_per_mention=False
        )
        entity_table = table_entities(pair, entity_metadata)
        system_prompt, user_prompt = make_chat_prompts(
            "classification",
            text_annotated,
            entity_table,
            pair,
        )

        raw_output, usage = await run_chat_completion(
            client,
            model,
            system_prompt,
            user_prompt,
            chat_completion_kwargs,
            semaphore,
        )
        relation_type = parse_classification_output(raw_output)

        return {
            "entity_pair": pair,
            "relation_type": relation_type,
            "raw_output": raw_output.strip(),
            "usage": usage,
        }

    results = await asyncio.gather(*[classify_pair(p) for p in pairs])

    return {
        "pmid": pmid,
        "task_type": "classification",
        "num_entities": len(unique_ids),
        "num_pairs": len(pairs),
        "relations": results,
    }


async def process_single_pmid(
    semaphore: asyncio.Semaphore,
    client: Any,
    model: str,
    chat_completion_kwargs: Dict[str, Any],
    task_type: str,
    pmid: str,
    content: dict,
    subset_k: int,
) -> dict:
    if task_type == "generation":
        return await extract_generation_for_pmid(
            client,
            model,
            chat_completion_kwargs,
            pmid,
            content,
            semaphore,
            subset_k,
        )
    elif task_type == "classification":
        return await extract_classification_for_pmid(
            client,
            model,
            chat_completion_kwargs,
            pmid,
            content,
            semaphore,
        )
    else:
        raise ValueError(f"Invalid task type: {task_type}")


def load_existing_output(output_path: Path) -> Tuple[List[dict], set]:
    if not output_path.is_file():
        return [], set()
    try:
        with open(output_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
    except (json.JSONDecodeError, OSError):
        return [], set()
    existing = payload.get("results") or []
    if not isinstance(existing, list):
        return [], set()
    done = {r["pmid"] for r in existing if isinstance(r, dict) and "pmid" in r}
    return existing, done


async def main(args: argparse.Namespace) -> None:
    if args.concurrency <= 0:
        raise ValueError("--concurrency must be a positive integer.")

    started_at = datetime.now()
    with open(args.input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    output_path = resolve_output_json_path(args.output_path, args, started_at)

    results, done_pmids = load_existing_output(output_path)
    items = [
        (pmid, content) for pmid, content in data.items() if pmid not in done_pmids
    ]

    skipped = len(data) - len(items)
    if skipped:
        print(f"Resuming: skipping {skipped} PMID(s) already in {output_path}")

    chat_completion_kwargs = load_chat_completion_kwargs(args.chat_config_path)
    if args.vllm_backend == "offline":
        client = VLLMOfflineClient(
            args.model,
            chat_completion_kwargs,
            args.concurrency,
        )
    else:
        client = AsyncOpenAI(base_url=args.base_url, api_key=args.api_key, timeout=None)
    semaphore = asyncio.Semaphore(args.concurrency)

    def write_output() -> None:
        meta = {
            "task_type": args.task_type,
            "model": args.model,
            "vllm_backend": args.vllm_backend,
            "base_url": args.base_url,
            "concurrency": args.concurrency,
            "chat_completion_kwargs": chat_completion_kwargs,
            "num_documents": len(results),
        }
        if args.task_type == "generation":
            meta["subset_k"] = args.subset_k
        output = {
            "meta": meta,
            "results": sorted(results, key=lambda x: x["pmid"]),
        }
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(output, f, ensure_ascii=False, indent=2)

    tasks = [
        asyncio.create_task(
            process_single_pmid(
                semaphore=semaphore,
                client=client,
                model=args.model,
                chat_completion_kwargs=chat_completion_kwargs,
                task_type=args.task_type,
                pmid=pmid,
                content=content,
                subset_k=args.subset_k,
            )
        )
        for pmid, content in items
    ]

    for fut in tqdm_asyncio.as_completed(tasks, total=len(tasks)):
        results.append(await fut)
        write_output()

    print(f"Saved extraction results to: {output_path}")


if __name__ == "__main__":
    args = parse_args()
    asyncio.run(main(args))
