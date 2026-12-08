# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Compare the answers of one precision between two orders of the same questions.

The order experiment (`.github/workflows/order.yml`) asks the questions of
the first run twice under each condition: alone, as in the first run, and inside
the full development set, as in the accuracy run. The questions keep their relative
order; what changes is which question comes right before each of them, and with
it what llama.cpp still holds in its cache.
"""

from typing import Any

from sqlbench.report import FULL_DEV_QUESTIONS
from sqlbench.settings import FULL_QUESTIONS

HEADER = (
    "| Condition | Start of the prompt | Weights | Other answer text | Other outcome "
    f"| Correct of the {FULL_QUESTIONS}: alone / inside the {FULL_DEV_QUESTIONS} "
    f"| Correct of all {FULL_DEV_QUESTIONS} "
    "| Seconds per question: alone / inside | Prompt tokens read per question: alone / inside |\n"
    "|---|---|---|---|---|---|---|---|---|\n"
)


def _by_index(result: dict[str, Any]) -> dict[int, dict[str, Any]]:
    return {int(row["index"]): row for row in result["per_question"]}


def _shared(alone: dict[str, Any], inside: dict[str, Any]) -> list[int]:
    return sorted(_by_index(alone).keys() & _by_index(inside).keys())


def compare(alone: dict[str, Any], inside: dict[str, Any]) -> dict[str, int]:
    """Count, on the questions both runs asked, the answers that differ between the two runs.

    `read_differently` counts the questions whose prompt llama.cpp read with another
    number of tokens, because another part of it was still in the cache;
    `other_text_read_differently` counts the answers with another text among them.
    """
    one, two = _by_index(alone), _by_index(inside)
    shared = _shared(alone, inside)
    other_text = {index for index in shared if one[index]["answer"] != two[index]["answer"]}
    read_differently = {
        index for index in shared if one[index]["prompt_tokens_read"] != two[index]["prompt_tokens_read"]
    }
    return {
        "shared": len(shared),
        "other_text": len(other_text),
        "other_outcome": sum(one[index]["correct"] != two[index]["correct"] for index in shared),
        "read_differently": len(read_differently),
        "other_text_read_differently": len(other_text & read_differently),
    }


def other_predecessor(alone: dict[str, Any], inside: dict[str, Any]) -> int:
    """Count the questions of both runs that come right after another question in one run than in the other."""

    def predecessors(result: dict[str, Any]) -> dict[int, int | None]:
        order = [int(row["index"]) for row in result["per_question"]]
        return dict(zip(order, [None, *order[:-1]], strict=True))

    one, two = predecessors(alone), predecessors(inside)
    return sum(one[index] != two[index] for index in _shared(alone, inside))


def same_relative_order(alone: dict[str, Any], inside: dict[str, Any]) -> bool:
    """Return True if the questions that both runs asked come in the same order in both."""
    shared = set(_shared(alone, inside))

    def order(result: dict[str, Any]) -> list[int]:
        return [int(row["index"]) for row in result["per_question"] if row["index"] in shared]

    return order(alone) == order(inside)


def weights(load_log: str) -> str:
    """Say from llama.cpp's own load log whether it kept a re-arranged copy of the weights."""
    if "model buffer size" not in load_log:
        return "no load log"
    return "repacked" if "CPU_REPACK model buffer" in load_log else "not repacked"


def start_of_prompt(result: dict[str, Any]) -> str:
    """Say whether llama.cpp could reuse the start of the prompt from the question before."""
    return "read in full" if result["settings"].get("reset_before_every_question") else "reused"


def _both(first: str, second: str) -> str:
    return first if first == second else f"{first} / {second}"


def _mean_on(result: dict[str, Any], indices: list[int], key: str) -> float:
    rows = _by_index(result)
    return float(sum(rows[index][key] for index in indices) / len(indices))


def order_row(
    condition: str,
    alone: dict[str, Any],
    inside: dict[str, Any],
    alone_weights: str,
    inside_weights: str,
) -> str:
    """Return one row of the table: the sampled questions alone, and those same questions inside the full set."""
    counts = compare(alone, inside)
    shared = _shared(alone, inside)
    n = counts["shared"]

    def correct(result: dict[str, Any]) -> int:
        rows = _by_index(result)
        return int(sum(rows[index]["correct"] for index in shared))

    def per_question(key: str, digits: int) -> str:
        return f"{_mean_on(alone, shared, key):.{digits}f} / {_mean_on(inside, shared, key):.{digits}f}"

    return (
        f"| {condition} "
        f"| {_both(start_of_prompt(alone), start_of_prompt(inside))} "
        f"| {_both(alone_weights, inside_weights)} "
        f"| {counts['other_text']} of {n} "
        f"| {counts['other_outcome']} of {n} "
        f"| {correct(alone)} / {correct(inside)} "
        f"| {inside['correct']} of {inside['questions']} "
        f"| {per_question('seconds', 1)} "
        f"| {per_question('prompt_tokens_read', 0)} |"
    )


def describe_reading(condition: str, alone: dict[str, Any], inside: dict[str, Any]) -> str:
    """Return one line that relates the answers with another text to how the prompts were read."""
    counts = compare(alone, inside)
    return (
        f"- {condition}: {counts['read_differently']} of {counts['shared']} prompts were read with another "
        f"number of tokens in the two orders. {counts['other_text_read_differently']} of the "
        f"{counts['other_text']} answers with another text are among them.\n"
    )


def describe_model_file(results: dict[str, dict[str, Any]]) -> str:
    """Return one line if all runs used the same model file, else one line per run."""
    checksums = {result.get("model_sha256") for result in results.values()}
    if len(checksums) == 1 and None not in checksums:
        return f"- All {len(results)} runs used the same model file, SHA-256 {checksums.pop()}.\n"
    return "".join(f"- {name}: SHA-256 {result.get('model_sha256')}\n" for name, result in results.items())


def describe_machines(results: dict[str, dict[str, Any]]) -> str:
    """Return one line per run: its CPU, how many CPUs the machine had and how many threads llama.cpp used."""
    return "".join(
        f"- {name}: {result['runner']['cpu_model']}, {result['runner']['cpu_count']} vCPU, "
        f"{result['settings']['threads']} threads\n"
        for name, result in results.items()
    )
