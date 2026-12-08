from __future__ import annotations

import json
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

from answer_extractor import ExtractedAnswer, ExtractionQuestion, LLMAnswerExtractor
from bixbench_evaluator import BixBenchEvaluator, EvalItem, EvalResult, EvalSummary

from .agents.base import AgentRunner
from .benchmarks.base import BenchmarkLoader
from .config import EvalLLMConfig
from .models import AgentRunResult, CapsuleTask
from .prompts import format_capsule_prompt
from .ui import ActivityCallback, RunMonitor


def run_capsule(
    task: CapsuleTask,
    loader: BenchmarkLoader,
    runner: AgentRunner,
    capsule_out_dir: Path,
    keep_workspace: bool = False,
    on_activity: ActivityCallback | None = None,
) -> AgentRunResult:
    capsule_out_dir.mkdir(parents=True, exist_ok=True)
    prompt = format_capsule_prompt(task.questions)

    (capsule_out_dir / "task.json").write_text(
        json.dumps(task.to_dict(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (capsule_out_dir / "prompt.txt").write_text(prompt + "\n", encoding="utf-8")

    if keep_workspace:
        workspace_dir = capsule_out_dir / "workspace"
        if workspace_dir.exists():
            shutil.rmtree(workspace_dir)
        workspace_dir.mkdir(parents=True, exist_ok=True)
        cleanup = False
    else:
        workspace_dir = Path(tempfile.mkdtemp(prefix=f"bench-codex-ws-{task.short_id}-"))
        cleanup = True

    try:
        if on_activity:
            on_activity("extracting capsule data...")
        loader.prepare_workspace(task, workspace_dir)
        return runner.run(
            task=task,
            workspace_dir=workspace_dir,
            prompt=prompt,
            output_dir=capsule_out_dir,
            on_activity=on_activity,
        )
    finally:
        if cleanup:
            shutil.rmtree(workspace_dir, ignore_errors=True)


def run_benchmark(
    tasks: Sequence[CapsuleTask],
    loader: BenchmarkLoader,
    runner: AgentRunner,
    runs_dir: Path,
    run_id: str | None = None,
    concurrency: int = 1,
    keep_workspace: bool = False,
    monitor: RunMonitor | None = None,
) -> tuple[Path, list[AgentRunResult]]:
    resolved_run_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = runs_dir / resolved_run_id
    capsules_root = run_dir / "capsules"
    capsules_root.mkdir(parents=True, exist_ok=True)

    results_by_id: dict[str, AgentRunResult] = {}
    owns_monitor = monitor is None
    active_monitor = monitor or RunMonitor()

    def _exec(task: CapsuleTask) -> AgentRunResult:
        out_dir = capsules_root / task.short_id
        active_monitor.on_capsule_start(task)
        res = run_capsule(
            task=task,
            loader=loader,
            runner=runner,
            capsule_out_dir=out_dir,
            keep_workspace=keep_workspace,
            on_activity=lambda msg: active_monitor.on_activity(task.short_id, msg),
        )
        active_monitor.on_capsule_finish(task, res)
        return res

    try:
        workers = max(1, concurrency)
        if workers == 1:
            for task in tasks:
                res = _exec(task)
                results_by_id[task.capsule_id] = res
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = {pool.submit(_exec, task): task for task in tasks}
                for fut in as_completed(futures):
                    res = fut.result()
                    results_by_id[res.capsule_id] = res
    finally:
        if owns_monitor:
            active_monitor.close()

    ordered_results = [results_by_id[t.capsule_id] for t in tasks]
    (run_dir / "run_manifest.json").write_text(
        json.dumps(
            {
                "run_id": resolved_run_id,
                "capsule_count": len(ordered_results),
                "question_count": sum(len(t.questions) for t in tasks),
                "capsules": [r.to_dict() for r in ordered_results],
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    return run_dir, ordered_results


def evaluate_run(
    run_dir: Path,
    eval_llm_config: EvalLLMConfig | None = None,
    extractor: LLMAnswerExtractor | None = None,
    evaluator: BixBenchEvaluator | None = None,
    reuse_extracted: bool = False,
) -> tuple[list[EvalResult], EvalSummary]:
    cfg = eval_llm_config or EvalLLMConfig()
    capsules_root = run_dir / "capsules"
    if not capsules_root.exists():
        raise FileNotFoundError(f"No capsules directory found in {run_dir}")

    capsule_dirs = sorted(p for p in capsules_root.iterdir() if p.is_dir())
    if not capsule_dirs:
        raise ValueError(f"No capsule run directories found under {capsules_root}")

    resolved_extractor = extractor
    eval_items: list[EvalItem] = []

    for cap_dir in capsule_dirs:
        task = CapsuleTask.from_dict(
            json.loads((cap_dir / "task.json").read_text(encoding="utf-8"))
        )
        extracted_path = cap_dir / "extracted_answers.json"

        if reuse_extracted and extracted_path.exists():
            raw_ext = json.loads(extracted_path.read_text(encoding="utf-8"))
            extracted_map = {
                qid: ExtractedAnswer(
                    question_id=qid,
                    answer=entry.get("answer"),
                    evidence=entry.get("evidence", ""),
                )
                for qid, entry in raw_ext.items()
            }
        else:
            last_msg_path = cap_dir / "last_message.md"
            raw_output = (
                last_msg_path.read_text(encoding="utf-8", errors="replace").strip()
                if last_msg_path.exists()
                else ""
            )
            ext_questions = [
                ExtractionQuestion(id=q.question_id, question=q.question)
                for q in task.questions
            ]
            if not raw_output:
                extracted_map = {
                    q.id: ExtractedAnswer(question_id=q.id, answer=None, evidence="")
                    for q in ext_questions
                }
            else:
                if resolved_extractor is None:
                    resolved_extractor = LLMAnswerExtractor.from_env(
                        dotenv_path=cfg.dotenv_path,
                        base_url=cfg.base_url,
                        model=cfg.extractor_model,
                    )
                print(f"[eval] Extracting answers for {task.short_id}...", flush=True)
                extracted_map = resolved_extractor.extract(raw_output, ext_questions)

            extracted_path.write_text(
                json.dumps(
                    {qid: ans.to_dict() for qid, ans in extracted_map.items()},
                    indent=2,
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )

        for q in task.questions:
            ans = extracted_map.get(q.question_id)
            eval_items.append(
                EvalItem(
                    question_id=q.question_id,
                    question=q.question,
                    ideal=q.ideal,
                    eval_mode=q.eval_mode,
                    predicted=ans.answer if ans else None,
                )
            )

    needs_llm_verifier = any(
        it.eval_mode == "llm_verifier" and it.predicted is not None and it.predicted.strip()
        for it in eval_items
    )
    resolved_evaluator = evaluator
    if resolved_evaluator is None:
        if needs_llm_verifier:
            resolved_evaluator = BixBenchEvaluator.from_env(
                dotenv_path=cfg.dotenv_path,
                base_url=cfg.base_url,
                model=cfg.verifier_model,
            )
        else:
            resolved_evaluator = BixBenchEvaluator(llm_verifier=None)

    print(f"[eval] Verifying {len(eval_items)} question(s)...", flush=True)
    results, summary = resolved_evaluator.evaluate_all(eval_items)

    (run_dir / "results.jsonl").write_text(
        "\n".join(json.dumps(r.to_dict(), ensure_ascii=False) for r in results) + "\n",
        encoding="utf-8",
    )
    (run_dir / "summary.json").write_text(
        json.dumps(summary.to_dict(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return results, summary
