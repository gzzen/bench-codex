from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Sequence

from .models import EvalItem, EvalResult, EvalSummary, ModeSummary
from .verifiers import LLMVerifier, verify_range, verify_str


def summarize_results(results: Sequence[EvalResult]) -> EvalSummary:
    total = len(results)
    correct = sum(1 for r in results if r.correct)
    by_mode_counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for r in results:
        by_mode_counts[r.eval_mode][0] += 1
        if r.correct:
            by_mode_counts[r.eval_mode][1] += 1

    by_mode = {
        mode: ModeSummary(
            total=tot,
            correct=corr,
            accuracy=(corr / tot) if tot else 0.0,
        )
        for mode, (tot, corr) in sorted(by_mode_counts.items())
    }
    return EvalSummary(
        total=total,
        correct=correct,
        accuracy=(correct / total) if total else 0.0,
        by_mode=by_mode,
    )


class BixBenchEvaluator:
    """Evaluates predicted answers against BixBench ground truth across all 3 eval modes."""

    def __init__(self, llm_verifier: LLMVerifier | None = None) -> None:
        self._llm_verifier = llm_verifier

    @classmethod
    def from_env(
        cls,
        dotenv_path: Path | str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        temperature: float = 0.0,
        max_retries: int = 2,
    ) -> BixBenchEvaluator:
        verifier = LLMVerifier.from_env(
            dotenv_path=dotenv_path,
            api_key=api_key,
            base_url=base_url,
            model=model,
            temperature=temperature,
            max_retries=max_retries,
        )
        return cls(llm_verifier=verifier)

    def evaluate_item(self, item: EvalItem) -> EvalResult:
        mode = item.eval_mode
        if mode == "str_verifier":
            correct, reason = verify_str(item.ideal, item.predicted)
        elif mode == "range_verifier":
            correct, reason = verify_range(item.ideal, item.predicted)
        elif mode == "llm_verifier":
            if item.predicted is None or not item.predicted.strip():
                correct, reason = False, "Missing prediction"
            else:
                if self._llm_verifier is None:
                    raise RuntimeError(
                        "LLMVerifier is required to evaluate items with eval_mode='llm_verifier'"
                    )
                correct, reason = self._llm_verifier.verify(
                    question=item.question,
                    ideal=item.ideal,
                    predicted=item.predicted,
                )
        else:
            raise ValueError(f"Unsupported BixBench eval_mode: {mode!r}")

        return EvalResult(
            question_id=item.question_id,
            eval_mode=mode,
            ideal=item.ideal,
            predicted=item.predicted,
            correct=correct,
            reason=reason,
        )

    def evaluate_all(self, items: Sequence[EvalItem]) -> tuple[list[EvalResult], EvalSummary]:
        results = [self.evaluate_item(item) for item in items]
        return results, summarize_results(results)
