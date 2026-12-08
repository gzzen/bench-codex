from __future__ import annotations

import argparse
import json
from pathlib import Path

from .extractor import LLMAnswerExtractor
from .models import ExtractionQuestion


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Extract per-question answers from an unconstrained agent response."
    )
    parser.add_argument("--response-file", type=Path, required=True, help="Raw agent response text file")
    parser.add_argument(
        "--questions-file",
        type=Path,
        required=True,
        help="JSON file containing a list of {id, question} objects",
    )
    parser.add_argument("--output", type=Path, default=None, help="Optional output JSON path")
    parser.add_argument("--dotenv", type=Path, default=None, help="Optional path to .env file")
    parser.add_argument("--model", type=str, default=None, help="Override extractor LLM model")
    parser.add_argument("--base-url", type=str, default=None, help="Override OpenAI-compatible base URL")
    args = parser.parse_args(argv)

    raw_output = args.response_file.read_text(encoding="utf-8")
    raw_questions = json.loads(args.questions_file.read_text(encoding="utf-8"))
    questions = [ExtractionQuestion(id=str(q["id"]), question=str(q["question"])) for q in raw_questions]

    extractor = LLMAnswerExtractor.from_env(
        dotenv_path=args.dotenv,
        model=args.model,
        base_url=args.base_url,
    )
    extracted = extractor.extract(raw_output=raw_output, questions=questions)
    out_payload = {qid: ans.to_dict() for qid, ans in extracted.items()}
    text = json.dumps(out_payload, indent=2, ensure_ascii=False)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)


if __name__ == "__main__":
    main()
