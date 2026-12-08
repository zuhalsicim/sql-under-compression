# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Turn the result files of one run into a Markdown table.

The accuracy run asked all 1034 questions of the Spider development set.
File size and tokens per second come from a different run of 200 questions.
Those two files stay separate: the full-dev summary refuses the shorter one.
"""

from typing import Any

from sqlbench.settings import BASELINE, PRECISIONS
from sqlbench.stats import most_even_split_below, sign_test, wilson_interval

# Every question of the Spider development set. The speed run asked 200 of them.
FULL_DEV_QUESTIONS = 1034

HEADER = (
    "| Precision | File size | Peak memory | Tokens per second | Seconds per question "
    "| Execution accuracy (95 % interval) | Change against f16 |\n"
    "|---|---|---|---|---|---|---|\n"
)


def full_dev_accuracy_summary(result: dict[str, Any]) -> dict[str, int]:
    """Return the correct-answer count of the full Spider development run.

    The 200-question run measured size and speed. That file has an accuracy
    of its own, and passing it here would report the shorter run as the
    full-dev result, so it raises instead of being added to the 1034.
    """
    questions = result.get("questions")
    rows = result.get("per_question")
    if questions != FULL_DEV_QUESTIONS:
        raise ValueError(f"full-dev accuracy needs {FULL_DEV_QUESTIONS} questions, got {questions}")
    if not isinstance(rows, list) or len(rows) != FULL_DEV_QUESTIONS:
        count = len(rows) if isinstance(rows, list) else 0
        raise ValueError(f"full-dev accuracy needs {FULL_DEV_QUESTIONS} answers, got {count}")
    correct = sum(1 for row in rows if row["correct"])
    if correct != result.get("correct"):
        raise ValueError(f"correct count {result.get('correct')} does not match the {correct} correct answers")
    return {"correct": correct, "questions": FULL_DEV_QUESTIONS}


def make_table(results: dict[str, dict[str, Any]], accuracy_results: dict[str, dict[str, Any]] | None = None) -> str:
    """Return the results table. `results` maps a precision to its result file.

    File size, memory and speed always come from `results`. The two accuracy
    columns come from `accuracy_results` if it is given. Whenever a second
    mapping is supplied, it has to be the full development set: a 200-question
    file is the speed run and is refused.
    """
    require_full_dev = accuracy_results is not None
    accuracy_source = results if accuracy_results is None else accuracy_results
    lines = [
        _row(
            precision,
            results.get(precision),
            accuracy_source.get(precision),
            accuracy_source.get(BASELINE),
            require_full_dev=require_full_dev,
        )
        for precision in PRECISIONS
    ]
    return HEADER + "\n".join(lines) + "\n"


def _row(
    precision: str,
    result: dict[str, Any] | None,
    accuracy_result: dict[str, Any] | None,
    baseline: dict[str, Any] | None,
    *,
    require_full_dev: bool = False,
) -> str:
    if result is None or accuracy_result is None:
        return f"| {precision} | no result in this run | | | | | |"
    correct, questions = _accuracy_counts(accuracy_result, require_full_dev=require_full_dev)
    low, high = wilson_interval(correct, questions)
    accuracy = f"{correct}/{questions} = {correct / questions:.1%} ({low:.1%} to {high:.1%})"
    return (
        f"| {precision} "
        f"| {result['file_size_bytes'] / 1e9:.2f} GB "
        f"| {result['peak_memory_bytes'] / 1e9:.2f} GB "
        f"| {result['tokens_per_second']:.1f} "
        f"| {result['mean_seconds_per_question']:.1f} "
        f"| {accuracy} "
        f"| {_change(precision, accuracy_result, baseline)} |"
    )


def _accuracy_counts(accuracy: dict[str, Any], *, require_full_dev: bool) -> tuple[int, int]:
    """Return the accuracy file's own correct count and question count.

    When a second accuracy mapping was supplied (`require_full_dev=True`),
    it always goes through `full_dev_accuracy_summary` regardless of question
    count, so a 200-question file is refused even when the speed run also has
    200 questions. Single-run tables (`require_full_dev=False`) keep reading
    the run's own counts directly.
    """
    if not require_full_dev:
        return int(accuracy["correct"]), int(accuracy["questions"])
    summary = full_dev_accuracy_summary(accuracy)
    return summary["correct"], summary["questions"]


def _lost_and_gained(before: dict[Any, Any], after: dict[Any, Any]) -> tuple[int, int]:
    """Questions the baseline got right and this run got wrong, and the reverse."""
    lost = sum(1 for index in before if before[index] and not after[index])
    gained = sum(1 for index in before if after[index] and not before[index])
    return lost, gained


def _change(precision: str, result: dict[str, Any], baseline: dict[str, Any] | None) -> str:
    """Describe the accuracy of one precision against the baseline, question by question.

    The p-value comes from the sign test on the lost and gained questions.
    """
    if precision == BASELINE:
        return "baseline"
    if baseline is None:
        return "no baseline"
    before = {row["index"]: row["correct"] for row in baseline["per_question"]}
    after = {row["index"]: row["correct"] for row in result["per_question"]}
    if before.keys() != after.keys():
        return "not comparable: different questions"
    lost, gained = _lost_and_gained(before, after)
    points = 100 * (gained - lost) / len(before)
    return f"{points:+.1f} points (lost {lost}, gained {gained}, {_p_value(lost, gained)})"


def _p_value(lost: int, gained: int) -> str:
    """Return the p-value of the sign test as text. A very small value is not printed as 0.000."""
    p = sign_test(lost, gained)
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def describe_runners(results: dict[str, dict[str, Any]]) -> str:
    """Return one line per machine, with the precisions measured on it."""
    precisions_on: dict[str, list[str]] = {}
    for precision in PRECISIONS:
        if precision in results:
            runner = results[precision]["runner"]
            machine = (
                f'runner "{runner["name"]}", {runner["cpu_model"]}, {runner["cpu_count"]} vCPU, '
                f"{runner['memory_bytes'] / 1e9:.1f} GB RAM, {runner['image']}"
            )
            precisions_on.setdefault(machine, []).append(precision)
    return "".join(f"- {', '.join(names)}: {machine}\n" for machine, names in precisions_on.items())


def describe_memory(results: dict[str, dict[str, Any]]) -> str:
    """Return one line per precision that splits the memory held after generation into two parts."""
    lines = []
    for precision in PRECISIONS:
        if precision in results:
            memory = results[precision]["memory_after_generation"]
            lines.append(
                f"- {precision}: {memory['RssFile'] / 1e9:.2f} GB model file mapped into memory, "
                f"{memory['RssAnon'] / 1e9:.2f} GB allocated by the process\n"
            )
    return "".join(lines)


def describe_second_pass(results: dict[str, dict[str, Any]], second_passes: dict[str, dict[str, Any]]) -> str:
    """Return one line per precision that compares evaluate.py with the second pass through pruna."""
    lines = []
    for precision in PRECISIONS:
        if precision in results and precision in second_passes:
            first, second = results[precision], second_passes[precision]
            accuracy = second["execution_accuracy_with_pruna"]
            if not accuracy["works"]:
                lines.append(f"- {precision}: pruna's EvaluationAgent failed: {accuracy['error']}\n")
                continue
            questions = first["questions"]
            lines.append(
                f"- {precision}: evaluate.py {first['correct']} correct, "
                f"pruna {round(accuracy['value'] * questions)} correct, "
                f"{second['questions_with_a_different_outcome']} questions with a different outcome; "
                f"{second['seconds_for_all_questions_with_evaluate_py'] / questions:.1f} s per question "
                f"in the first pass, {second['seconds_for_all_questions_with_pruna'] / questions:.1f} s in the second\n"
            )
    return "".join(lines)


def describe_differences(results: dict[str, dict[str, Any]]) -> str:
    """Return one line per precision that says how its answers differ from the baseline's.

    The last sentence of a line says how clear a difference would have to be
    before the sign test could see it.
    """
    lines = []
    baseline = results.get(BASELINE)
    for precision in PRECISIONS:
        if precision == BASELINE or precision not in results or baseline is None:
            continue
        before = {row["index"]: row for row in baseline["per_question"]}
        after = {row["index"]: row for row in results[precision]["per_question"]}
        if before.keys() != after.keys():
            continue
        other_text = sum(1 for index in before if before[index]["sql"] != after[index]["sql"])
        lost, gained = _lost_and_gained(
            {index: row["correct"] for index, row in before.items()},
            {index: row["correct"] for index, row in after.items()},
        )
        split = most_even_split_below(lost + gained)
        if split:
            needed = f"the split would have to be at least {split[0]} to {split[1]} to fall below 0.05"
        else:
            needed = "no split can fall below 0.05"
        lines.append(
            f"- {precision}: {other_text} of {len(before)} answers have another SQL text than {BASELINE}. "
            f"{lost + gained} of them change the outcome: {lost} lost, {gained} gained, "
            f"{_p_value(lost, gained)}. With {lost + gained} such questions {needed}.\n"
        )
    return "".join(lines)


def describe_agreement(first: dict[str, dict[str, Any]], second: dict[str, dict[str, Any]]) -> str:
    """Return one line per precision that compares two runs on the questions both asked."""
    lines = []
    for precision in PRECISIONS:
        if precision in first and precision in second:
            one = {row["index"]: row for row in first[precision]["per_question"]}
            two = {row["index"]: row for row in second[precision]["per_question"]}
            shared = sorted(one.keys() & two.keys())
            same_answer = sum(1 for index in shared if one[index]["answer"] == two[index]["answer"])
            same_outcome = sum(1 for index in shared if one[index]["correct"] == two[index]["correct"])
            lines.append(
                f"- {precision}: {len(shared)} questions are in both runs. "
                f"{same_answer} got the same answer text, {same_outcome} got the same outcome.\n"
            )
    return "".join(lines)


def describe_model_files(first: dict[str, dict[str, Any]], second: dict[str, dict[str, Any]]) -> str:
    """Return one line per precision that says whether two runs used exactly the same model file.

    The result files of the first two published runs hold no checksum.
    """
    lines = []
    for precision in PRECISIONS:
        if precision in first and precision in second:
            one = first[precision].get("model_sha256")
            two = second[precision].get("model_sha256")
            if one is None or two is None:
                lines.append(f"- {precision}: cannot be compared, a run without checksum is involved.\n")
            elif one == two:
                lines.append(f"- {precision}: the same model file in both runs (SHA-256 {one}).\n")
            else:
                lines.append(f"- {precision}: different model files (SHA-256 {one} and {two}).\n")
    return "".join(lines)
