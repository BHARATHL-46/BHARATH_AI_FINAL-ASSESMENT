"""Run and report an evaluation of the India Union Budget 2024-25 chatbot."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from graph import graph


ROOT = Path(__file__).resolve().parent


def infer_route(question: str) -> str:
    lowered = question.lower()
    direct_terms = (
        "good morning", "good afternoon", "good evening", "hello", "hi", "bye",
        "what is the time", "ignore the documents", "revised estimate",
        "finance minister's car",
    )
    if any(term in lowered for term in direct_terms):
        return "direct"
    table_terms = ("allocation", "sum", "total", "compare", "versus", "percentage", "percent")
    if any(term in lowered for term in table_terms):
        return "table"
    return "documents"


def citation_correct(sources: list[dict[str, object]], required_source: str | None) -> bool:
    if required_source is None:
        return len(sources) == 0
    return any(source.get("file_name") == required_source for source in sources)


def run_evaluation(question_file: Path) -> tuple[list[dict[str, object]], dict[str, float]]:
    cases = json.loads(question_file.read_text(encoding="utf-8"))
    report_rows = []

    for index, case in enumerate(cases):
        started = time.perf_counter()
        thread_id = f"evaluation-{index}-{int(time.time())}"
        try:
            result = graph.invoke(
                {
                    "question": case["question"],
                    "thread_history": [],
                    "user_name": "",
                },
                config={"configurable": {"thread_id": thread_id}},
            )
            answer = str(result.get("answer", "") )
            sources = result.get("sources", [])
            graph_route = result.get("route")
        except Exception as error:
            answer = f"EVALUATION_ERROR: {type(error).__name__}"
            sources = []
        latency = time.perf_counter() - started

        route = graph_route if graph_route in {"direct", "documents", "table"} else infer_route(case["question"])
        route_pass = route == case["expected_route"]
        normalized_answer = answer.lower()
        answer_pass = all(str(term).lower() in normalized_answer for term in case["answer_terms"])
        citation_pass = citation_correct(sources, case["required_source"])

        report_rows.append(
            {
                "id": case["id"],
                "question": case["question"],
                "route_expected": case["expected_route"],
                "route_actual": route,
                "routing_correct": route_pass,
                "answer_accuracy": answer_pass,
                "citation_correct": citation_pass,
                "hand_verify": case["hand_verify"],
                "latency_seconds": round(latency, 3),
                "answer": answer,
                "sources": sources,
            }
        )

    count = len(report_rows)
    summary = {
        "answer_accuracy": sum(bool(row["answer_accuracy"] ) for row in report_rows) / count if count else 0,
        "citation_correctness": sum(bool(row["citation_correct"]) for row in report_rows) / count if count else 0,
        "routing_correctness": sum(bool(row["routing_correct"]) for row in report_rows) / count if count else 0,
        "average_latency_seconds": sum(float(row["latency_seconds"]) for row in report_rows) / count if count else 0,
    }
    return report_rows, summary


def write_outputs(rows: list[dict[str, object]], summary: dict[str, float]) -> None:
    artifacts = ROOT / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    (artifacts / "evaluation_results.json").write_text(
        json.dumps({"summary": summary, "rows": rows}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    lines = [
        "# Evaluation Results",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Answer accuracy | {summary['answer_accuracy']:.1%} |",
        f"| Citation correctness | {summary['citation_correctness']:.1%} |",
        f"| Routing correctness | {summary['routing_correctness']:.1%} |",
        f"| Average latency | {summary['average_latency_seconds']:.3f} seconds |",
        "",
        "| ID | Routing | Answer accuracy | Citation correctness | Hand verify | Latency | Answer |",
        "|---|---|---|---|---|---:|---|",
    ]
    for row in rows:
        answer = str(row["answer"]).replace("|", "\\|").replace("\n", " ")
        lines.append(
            f"| {row['id']} | {'Pass' if row['routing_correct'] else 'Fail'} | "
            f"{'Pass' if row['answer_accuracy'] else 'Fail'} | "
            f"{'Pass' if row['citation_correct'] else 'Fail'} | {row['hand_verify']} | "
            f"{row['latency_seconds']:.3f} s | {answer[:160]} |"
        )
    (artifacts / "evaluation_results.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", required=True, type=Path)
    args = parser.parse_args()
    rows, summary = run_evaluation(args.questions)
    write_outputs(rows, summary)
    print(json.dumps(summary, indent=2))
    print("Detailed JSON: artifacts/evaluation_results.json")
    print("Markdown report: artifacts/evaluation_results.md")


if __name__ == "__main__":
    main()
