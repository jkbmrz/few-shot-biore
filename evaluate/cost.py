import argparse
import asyncio
import statistics as stats
import time
import uuid
from collections import defaultdict
from typing import Any

from openai import AsyncOpenAI

# Synthetic prompts (fixed workload for comparable runs).
BASE_WARMUP_TEXT = "Warmup prompt. " * 200
BASE_INPUT_TEXT = "Lorem ipsum dolor sit amet, consectetur adipiscing elit. " * 500
BASE_OUTPUT_TEXT = "Repeat the word test exactly 1000 times."


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark vLLM input prefill and output decode throughput."
    )
    parser.add_argument(
        "--base-url",
        default="http://localhost:8000/v1",
    )
    parser.add_argument(
        "--api-key",
        default="none",
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Model name to benchmark.",
    )
    parser.add_argument(
        "--n-runs",
        type=int,
        default=20,
        help="Timed runs per benchmark type (input and output).",
    )
    parser.add_argument(
        "--n-warmup",
        type=int,
        default=5,
        help="Warmup requests per model before timed runs.",
    )
    parser.add_argument(
        "--max-output-tokens",
        type=int,
        default=512,
        help="Max completion tokens for the output/decode benchmark.",
    )
    return parser.parse_args()


def unique_prompt(base_text: str) -> str:
    # Prevents prefix-cache reuse across requests.
    return f"Unique run id: {uuid.uuid4()}\n\n{base_text}"


async def timed_completion(
    client: AsyncOpenAI,
    model: str,
    prompt: str,
    max_tokens: int,
) -> dict[str, Any]:
    t0 = time.perf_counter()

    response = await client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=max_tokens,
    )

    latency = time.perf_counter() - t0
    usage_raw = getattr(response, "usage", None)
    prompt_tokens = int(getattr(usage_raw, "prompt_tokens", 0) or 0) if usage_raw else 0
    completion_tokens = (
        int(getattr(usage_raw, "completion_tokens", 0) or 0) if usage_raw else 0
    )

    return {
        "model": model,
        "latency": latency,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }


async def run_warmup(
    client: AsyncOpenAI,
    model: str,
    n_warmup: int,
) -> None:
    for _ in range(n_warmup):
        await timed_completion(
            client=client,
            model=model,
            prompt=unique_prompt(BASE_WARMUP_TEXT),
            max_tokens=32,
        )


async def benchmark_input_speed(
    client: AsyncOpenAI,
    model: str,
    n_runs: int,
) -> list[dict[str, Any]]:
    rows = []

    for run_id in range(n_runs):
        result = await timed_completion(
            client=client,
            model=model,
            prompt=unique_prompt(BASE_INPUT_TEXT),
            max_tokens=1,
        )

        result["benchmark_type"] = "input_prefill"
        result["run_id"] = run_id
        result["tokens_per_second"] = (
            result["prompt_tokens"] / result["latency"]
            if result["latency"] > 0 and result["prompt_tokens"] > 0
            else None
        )

        rows.append(result)

    return rows


async def benchmark_output_speed(
    client: AsyncOpenAI,
    model: str,
    n_runs: int,
    max_output_tokens: int,
) -> list[dict[str, Any]]:
    rows = []

    for run_id in range(n_runs):
        result = await timed_completion(
            client=client,
            model=model,
            prompt=unique_prompt(BASE_OUTPUT_TEXT),
            max_tokens=max_output_tokens,
        )

        result["benchmark_type"] = "output_decode"
        result["run_id"] = run_id
        result["tokens_per_second"] = (
            result["completion_tokens"] / result["latency"]
            if result["latency"] > 0 and result["completion_tokens"] > 0
            else None
        )

        rows.append(result)

    return rows


def _mean(values: list[float | None]) -> float | None:
    nums = [v for v in values if v is not None]
    return stats.mean(nums) if nums else None


def _median(values: list[float | None]) -> float | None:
    nums = [v for v in values if v is not None]
    return stats.median(nums) if nums else None


def _sec_per_token(tps: float | None) -> float | None:
    if tps is None or tps <= 0:
        return None
    return 1.0 / tps


def summarize(all_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in all_rows:
        by_model[row["model"]].append(row)

    summaries = []
    for model, rows in by_model.items():
        input_rows = [r for r in rows if r["benchmark_type"] == "input_prefill"]
        output_rows = [r for r in rows if r["benchmark_type"] == "output_decode"]

        input_tps = _mean([r["tokens_per_second"] for r in input_rows])
        output_tps = _mean([r["tokens_per_second"] for r in output_rows])

        ci = _sec_per_token(input_tps)
        co = _sec_per_token(output_tps)
        co_ci_ratio = (co / ci) if ci and co else None

        summaries.append(
            {
                "model": model,
                "input_tokens_per_sec_mean": input_tps,
                "input_tokens_per_sec_median": _median(
                    [r["tokens_per_second"] for r in input_rows]
                ),
                "output_tokens_per_sec_mean": output_tps,
                "output_tokens_per_sec_median": _median(
                    [r["tokens_per_second"] for r in output_rows]
                ),
                "ci_sec_per_input_token": ci,
                "co_sec_per_output_token": co,
                "co_ci_ratio": co_ci_ratio,
                "input_latency_mean": _mean([r["latency"] for r in input_rows]),
                "output_latency_mean": _mean([r["latency"] for r in output_rows]),
                "input_prompt_tokens_mean": _mean(
                    [r["prompt_tokens"] for r in input_rows]
                ),
                "output_completion_tokens_mean": _mean(
                    [r["completion_tokens"] for r in output_rows]
                ),
            }
        )

    return summaries


def print_summary_table(summaries: list[dict[str, Any]]) -> None:
    if not summaries:
        print("(no results)")
        return

    cols = list(summaries[0].keys())
    str_rows = [[str(s[c]) for c in cols] for s in summaries]
    widths = [
        max(len(cols[i]), *(len(r[i]) for r in str_rows)) for i in range(len(cols))
    ]
    print("  ".join(cols[i].ljust(widths[i]) for i in range(len(cols))))
    for row in str_rows:
        print("  ".join(row[i].ljust(widths[i]) for i in range(len(cols))))


async def benchmark_model(
    client: AsyncOpenAI,
    model: str,
    n_warmup: int,
    n_runs: int,
    max_output_tokens: int,
) -> list[dict[str, Any]]:
    print(f"\nRunning warmup for {model}...")
    await run_warmup(client, model, n_warmup)

    print(f"Benchmarking input/prefill speed for {model}...")
    input_rows = await benchmark_input_speed(client, model, n_runs)

    print(f"Benchmarking output/decode speed for {model}...")
    output_rows = await benchmark_output_speed(client, model, n_runs, max_output_tokens)

    return input_rows + output_rows


async def main(args: argparse.Namespace) -> None:
    client = AsyncOpenAI(base_url=args.base_url, api_key=args.api_key, timeout=None)

    all_rows = await benchmark_model(
        client,
        args.model,
        args.n_warmup,
        args.n_runs,
        args.max_output_tokens,
    )

    print("\n=== SUMMARY ===")
    print_summary_table(summarize(all_rows))


if __name__ == "__main__":
    args = parse_args()
    asyncio.run(main(args))
