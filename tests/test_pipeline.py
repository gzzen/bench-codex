from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

from answer_extractor import LLMAnswerExtractor
from bixbench_evaluator import BixBenchEvaluator, LLMVerifier

from bench_codex.models import AgentRunResult, CapsuleTask, Question
from bench_codex.pipeline import evaluate_run, run_benchmark


class FakeLoader:
    def load_tasks(
        self,
        capsule_ids: Sequence[str] | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[CapsuleTask]:
        return []

    def prepare_workspace(self, task: CapsuleTask, dest_dir: Path) -> Path:
        (dest_dir / "data.csv").write_text("x\n1\n", encoding="utf-8")
        return dest_dir


class FakeRunner:
    def run(
        self,
        task: CapsuleTask,
        workspace_dir: Path,
        prompt: str,
        output_dir: Path,
        on_activity=None,
    ) -> AgentRunResult:
        assert (workspace_dir / "data.csv").exists()
        if on_activity:
            on_activity("running analysis...")
        output = "For Q1 the value is 0.0002. For Q2 the odds ratio is 1.52. For Q3 it is Canonical glycolysis."
        (output_dir / "last_message.md").write_text(output + "\n", encoding="utf-8")
        return AgentRunResult(
            capsule_id=task.capsule_id,
            short_id=task.short_id,
            exit_code=0,
            timed_out=False,
            duration_sec=1.2,
            final_output=output,
            output_dir=str(output_dir),
        )


class StaticClient:
    def __init__(self, payload: dict) -> None:
        self.payload = payload
        self.calls = 0

    def complete_json(self, system_prompt: str, user_prompt: str) -> str:
        self.calls += 1
        return json.dumps(self.payload)


def test_run_and_evaluate_pipeline(tmp_path: Path) -> None:
    task = CapsuleTask(
        capsule_id="uuid-1",
        short_id="bix-test",
        data_archive="test.zip",
        questions=(
            Question("bix-test-q1", "Q1?", "0.0002", "str_verifier"),
            Question("bix-test-q2", "Q2?", "(1.50,1.54)", "range_verifier"),
            Question("bix-test-q3", "Q3?", "Canonical glycolysis", "llm_verifier"),
        ),
    )

    run_dir, run_results = run_benchmark(
        tasks=[task],
        loader=FakeLoader(),
        runner=FakeRunner(),
        runs_dir=tmp_path / "runs",
        run_id="test-run",
    )
    assert len(run_results) == 1
    assert (run_dir / "run_manifest.json").exists()
    assert (run_dir / "capsules" / "bix-test" / "task.json").exists()
    assert (run_dir / "capsules" / "bix-test" / "prompt.txt").exists()

    ext_client = StaticClient(
        {
            "answers": [
                {"id": "bix-test-q1", "answer": "0.0002", "evidence": "0.0002"},
                {"id": "bix-test-q2", "answer": "1.52", "evidence": "1.52"},
                {"id": "bix-test-q3", "answer": "Canonical glycolysis", "evidence": "Canonical glycolysis"},
            ]
        }
    )
    judge_client = StaticClient({"correct": True, "reason": "Exact semantic match"})

    results, summary = evaluate_run(
        run_dir=run_dir,
        extractor=LLMAnswerExtractor(client=ext_client),
        evaluator=BixBenchEvaluator(llm_verifier=LLMVerifier(client=judge_client)),
    )
    assert len(results) == 3
    assert summary.correct == 3
    assert summary.accuracy == 1.0
    assert (run_dir / "results.jsonl").exists()
    assert (run_dir / "summary.json").exists()

    # Re-evaluating with reuse_extracted=True should not call extractor again
    _, summary2 = evaluate_run(
        run_dir=run_dir,
        extractor=LLMAnswerExtractor(client=ext_client),
        evaluator=BixBenchEvaluator(llm_verifier=LLMVerifier(client=judge_client)),
        reuse_extracted=True,
    )
    assert ext_client.calls == 1
    assert summary2.correct == 3
