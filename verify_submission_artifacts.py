#!/usr/bin/env python3
"""Verify the local, machine-checkable DACRI submission artifacts."""

from __future__ import annotations

import ast
import csv
import hashlib
import json
import re
import statistics
import subprocess
from pathlib import Path


def _find_root(start: Path) -> Path:
    """Walk up from this file until the stored outputs are in view.

    Lets the same script sit in paper/ next to the manuscript, or at the top of a
    code-and-outputs distribution that ships no manuscript at all.
    """
    for candidate in (start, *start.parents):
        if (candidate / "dacri" / "outputs" / "tables").is_dir():
            return candidate
    raise SystemExit("cannot locate dacri/outputs/tables above this script")


ROOT = _find_root(Path(__file__).resolve().parent)
PAPER = ROOT / "paper"
TABLES = ROOT / "dacri" / "outputs" / "tables"
PROMPT_SCRIPT = (
    ROOT / "dacri" / "scripts" / "research_scripts"
    / "20_guarded_explanation_study.py"
)
# Manuscript basename. Change this one constant if the .tex is renamed; the
# .pdf and .log are expected to sit beside it under the same stem.
MANUSCRIPT = "DACRI_paper_IEEE_official"
TEX_PATH = PAPER / f"{MANUSCRIPT}.tex"
PDF_PATH = PAPER / f"{MANUSCRIPT}.pdf"
LOG_PATH = PAPER / f"{MANUSCRIPT}.log"
ARTIFACT_URL = "https://github.com/dyshang/dacri-criticalscm-bench"


def check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)
    print(f"PASS  {message}")


def read_csv(name: str) -> list[dict[str, str]]:
    with (TABLES / name).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def evaluate_prompt_constants(source: str) -> dict[str, object]:
    env: dict[str, object] = {}

    def evaluate(node: ast.AST) -> object:
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            return env[node.id]
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            return evaluate(node.left) + evaluate(node.right)  # type: ignore[operator]
        if isinstance(node, ast.Dict):
            if any(key is None for key in node.keys):
                raise ValueError("dictionary unpacking is not supported in prompt constants")
            return {
                evaluate(key): evaluate(value)
                for key, value in zip(node.keys, node.values, strict=True)
                if key is not None
            }
        raise ValueError(f"Unsupported prompt expression: {ast.dump(node)}")

    for statement in ast.parse(source).body:
        if not isinstance(statement, ast.Assign) or len(statement.targets) != 1:
            continue
        target = statement.targets[0]
        if not isinstance(target, ast.Name):
            continue
        if target.id in {"PROMPT_VERSION", "JSON_SCHEMA", "PROMPTS"}:
            env[target.id] = evaluate(statement.value)
    return env


def git_show(commit: str, path: str) -> str | None:
    """Return the file at `commit`, or None if this clone lacks that commit."""
    result = subprocess.run(
        ["git", "show", f"{commit}:{path}"],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    return result.stdout if result.returncode == 0 else None


def verify_numerical_summaries(tex: str | None) -> None:
    """Check the stored tables, and the manuscript wording when the .tex is here.

    A distribution that ships only the code and outputs still gets every
    table-level check; the wording assertions are skipped instead of failing.
    """
    normalized_tex = " ".join(tex.split()) if tex is not None else ""

    def check_tex(condition: bool, message: str) -> None:
        if tex is None:
            print(f"SKIP  {message} (manuscript not in this distribution)")
        else:
            check(condition, message)
    feasibility = read_csv("table_x_feasibility_sensitivity.csv")
    expected_feasibility = {
        "DI": (0.897, 0.997),
        "SE": (0.973, 1.000),
        "CM": (0.570, 0.743),
    }
    for archetype, expected in expected_feasibility.items():
        values = [
            float(row["disagreement"])
            for row in feasibility
            if row["archetype"] == archetype
        ]
        actual = (round(min(values), 3), round(max(values), 3))
        check(actual == expected, f"{archetype} feasibility range {actual}")
    check_tex(
        "97.3--100\\% (SE)" in normalized_tex,
        "SE feasibility range appears in TeX",
    )

    stochastic = [
        row
        for row in read_csv("table_x_stochastic_intervention.csv")
        if row["regime"] != "full_clamp"
    ]
    no_positive = [float(row["no_action_optimal_rate"]) for row in stochastic]
    actual_stochastic = (round(min(no_positive), 2), round(max(no_positive), 2))
    check(
        actual_stochastic == (0.45, 0.99),
        f"stochastic no-positive range {actual_stochastic}",
    )
    check_tex("45--99\\% of episodes" in normalized_tex, "stochastic range appears in TeX")

    matched_wins = [
        row
        for row in stochastic
        if float(row["matched_net_median"]) > float(row["frozen_net_median"])
    ]
    frozen_wins = [
        row
        for row in stochastic
        if float(row["frozen_net_median"]) > float(row["matched_net_median"])
    ]
    check(
        bool(matched_wins) and bool(frozen_wins),
        "stochastic matched retraining has mixed results against the frozen ranker",
    )
    check_tex(
        "does not consistently outperform the frozen full-clamp ranker"
        in normalized_tex
        and "never beats the frozen" not in normalized_tex,
        "TeX describes the mixed stochastic retraining result without overclaiming",
    )

    circular = [
        row
        for row in read_csv("table_x_circular_eval_frozen.csv")
        if row["scenario"] != "full_hard_clamp"
    ]
    grouped = {
        archetype: [
            float(row["frozen_vs_matched_retention"])
            for row in circular
            if row["archetype"] == archetype
        ]
        for archetype in ("DI", "SE", "CM")
    }
    check(
        (round(min(grouped["DI"]), 2), round(max(grouped["DI"]), 2))
        == (1.02, 1.13),
        "DI circular-control range is 1.02--1.13",
    )
    check(
        (round(min(grouped["SE"]), 2), round(max(grouped["SE"]), 2))
        == (0.93, 1.21),
        "SE circular-control range is 0.93--1.21",
    )
    check(
        round(statistics.mean(grouped["CM"]), 2) == 0.83,
        "CM circular-control mean is 0.83",
    )
    check(
        round(min(grouped["CM"]), 2) == 0.49,
        "CM circular-control worst case is 0.49",
    )
    check_tex(
        "from 0.93 to 1.21 on SE" in normalized_tex
        and "CM mean across specifications is 0.83" in normalized_tex
        and "ratio 0.49" in normalized_tex,
        "circular-control summary appears in TeX",
    )


def verify_prompt_provenance() -> None:
    provenance = json.loads(
        (TABLES / "table_x_guarded_prompt_provenance.json").read_text(
            encoding="utf-8"
        )
    )
    current = evaluate_prompt_constants(PROMPT_SCRIPT.read_text(encoding="utf-8"))
    check(
        current["PROMPT_VERSION"] == provenance["prompt_version"],
        "prompt version matches provenance",
    )
    # The generation commit is only reachable in a clone that carries the full
    # history. A history-free artifact export still verifies the prompts through
    # the recorded SHA-256 hashes below, which are computed from the same strings.
    historical_source = git_show(
        provenance["generation_commit"], provenance["source_path"]
    )
    if historical_source is None:
        print(
            "SKIP  generation commit "
            f"{provenance['generation_commit'][:12]} not in this clone; "
            "prompts verified by recorded hash only"
        )
    else:
        historical = evaluate_prompt_constants(historical_source)
        check(
            current["JSON_SCHEMA"] == historical["JSON_SCHEMA"]
            and current["PROMPTS"] == historical["PROMPTS"],
            "current prompt text matches the generation commit",
        )
    expected_hashes = provenance["sha256"]
    actual_hashes = {
        "json_schema": sha256(str(current["JSON_SCHEMA"]).encode("utf-8")),
        "generic_system_prompt": sha256(
            current["PROMPTS"]["generic"].encode("utf-8")  # type: ignore[index]
        ),
        "evidence_constrained_system_prompt": sha256(
            current["PROMPTS"]["evidence_constrained"].encode("utf-8")  # type: ignore[index]
        ),
    }
    check(actual_hashes == expected_hashes, "all recorded prompt hashes match")

    rows = read_csv("table_x_guarded_explanation_raw.csv")
    api_rows = [
        row
        for row in rows
        if row["condition"] in {"generic", "evidence_constrained"}
    ]
    check(len(rows) == 1080, "guarded-study raw output has 1,080 rows")
    check(len({row["packet_id"] for row in rows}) == 90, "guarded study has 90 packets")
    check(len(api_rows) == 540, "guarded study has 540 API generations")
    check(
        sum(row["action_status"] == "no_action" for row in api_rows) == 66,
        "guarded study has 66 no-action model outputs",
    )


def verify_pdf() -> None:
    pdf_bytes = PDF_PATH.read_bytes()
    info = subprocess.run(
        ["pdfinfo", str(PDF_PATH)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    check("Pages:           7" in info, "PDF has 7 pages")
    page_size = next(
        line for line in info.splitlines() if line.startswith("Page size:")
    )
    width, height = (
        float(value)
        for value in re.findall(r"\d+(?:\.\d+)?", page_size)[:2]
    )
    check(
        abs(width - 595.276) < 0.02 and abs(height - 841.89) < 0.02,
        "PDF is A4",
    )
    fonts = subprocess.run(
        ["pdffonts", str(PDF_PATH)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()[2:]
    check(
        bool(fonts) and all(line.split()[-5:-3] == ["yes", "yes"] for line in fonts),
        "all PDF fonts are embedded and subset",
    )
    # The .log is a build artifact, not part of the published tree. Compile with
    # --keep-logs (see README) to enable these two checks.
    log_path = LOG_PATH
    if log_path.is_file():
        log = log_path.read_text(encoding="utf-8", errors="replace")
        check("Overfull" not in log, "LaTeX log has no overfull boxes")
        check(
            "Reference `" not in log and "Citation `" not in log,
            "LaTeX log has no unresolved references or citations",
        )
    else:
        print(
            f"SKIP  {log_path.name} not present; recompile with --keep-logs to "
            "check overfull boxes and unresolved references"
        )
    print(f"INFO  official PDF SHA-256 {sha256(pdf_bytes)}")


def main() -> None:
    # The code-and-outputs distribution ships without the manuscript. Everything
    # that reads the stored tables still runs; the checks that need the .tex or
    # the .pdf report SKIP rather than failing.
    official_tex = (
        TEX_PATH.read_text(encoding="utf-8") if TEX_PATH.is_file() else None
    )
    if official_tex is None:
        print(f"SKIP  {TEX_PATH.name} not in this distribution; "
              "manuscript-wording checks are unavailable")
    else:
        check(
            ARTIFACT_URL in official_tex,
            "TeX carries the Artifact A availability URL",
        )
    verify_numerical_summaries(official_tex)
    verify_prompt_provenance()
    if PDF_PATH.is_file():
        verify_pdf()
    else:
        print(f"SKIP  {PDF_PATH.name} not in this distribution; "
              "page count, page size and font embedding are unavailable")
    print("PASS  all local submission-artifact checks completed")


if __name__ == "__main__":
    main()
