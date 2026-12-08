from __future__ import annotations

import argparse
import json
from pathlib import Path

from .evaluator import BixBenchEvaluator
from .models import EvalItem


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate BixBench predictions (JSONL with question_id, question, ideal, eval_mode, predicted)."
    )
    parser.add_argument("--input", type=Path, required=True, help="Input JSONL file of EvalItems")
    parser.add_argument("--results-out", type=Path, default=None, help="Optional per-item results JSONL output")
    parser.add_argument("--summary-out", type=Path, default=None, help="Optional summary JSON output")
    parser.add_argument("--dotenv", type=Path, default=None, help="Optional path to .env file")
    parser.add_argument("--model", type=str, default=None, help="Override LLM verifier model")
    parser.add_argument("--base-url", type=str, default=None, help="Override OpenAI-compatible base URL")
    args = parser.parse_args(argv)

    items: list[EvalItem] = []
    for line in args.input.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        items.append(
            EvalItem(
                question_id=str(row["question_id"]),
                question=str(row["question"]),
                ideal=str(row["ideal"]),
                eval_mode=str(row["eval_mode"]),
                predicted=row.get("predicted"),
            )
        )

    needs_llm = any(
        it.eval_mode == "llm_verifier" and it.predicted is not None and str(it.predicted).strip()
        for it in items
    )
    if needs_llm:
        evaluator = BixBenchEvaluator.from_env(
            dotenv_path=args.dotenv,
            model=args.model,
            base_url=args.base_url,
        )
    else:
        evaluator = BixBenchEvaluator(llm_verifier=None)

    results, summary = evaluator.evaluate_all(items)

    if args.results_out:
        args.results_out.write_text(
            "\n".join(json.dumps(r.to_dict(), ensure_ascii=False) for r in results) + "\n",
            encoding="utf-8",
        )
    summary_text = json.dumps(summary.to_dict(), indent=2, ensure_ascii=False)
    if args.summary_out:
        args.summary_out.write_text(summary_text + "\n", encoding="utf-8")
    print(summary_text)


if __name__ == "__main__":
    main()
