from __future__ import annotations

import argparse
import json
import subprocess
from collections import Counter
from pathlib import Path

from .agents.codex_docker import CodexDockerRunner
from .benchmarks.bixbench import BixBenchLoader
from .config import DockerConfig, EvalLLMConfig
from .pipeline import evaluate_run, run_benchmark


def _cmd_build_image(args: argparse.Namespace) -> None:
    dockerfile = args.dockerfile.resolve()
    context_dir = dockerfile.parent
    cmd = ["docker", "build", "-t", args.image, "-f", str(dockerfile), str(context_dir)]
    print(f"[docker] Running: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


def _cmd_list_capsules(args: argparse.Namespace) -> None:
    loader = BixBenchLoader(args.bixbench_dir)
    tasks = loader.load_tasks(limit=args.limit, offset=args.offset)
    for t in tasks:
        modes = Counter(q.eval_mode for q in t.questions)
        mode_str = ", ".join(f"{k}={v}" for k, v in sorted(modes.items()))
        print(f"{t.short_id:8s}  {t.capsule_id}  q={len(t.questions):2d}  ({mode_str})")
    print(
        f"\nTotal: {len(tasks)} capsule(s), {sum(len(t.questions) for t in tasks)} question(s)"
    )


def _cmd_run(args: argparse.Namespace) -> None:
    loader = BixBenchLoader(args.bixbench_dir)
    tasks = loader.load_tasks(
        capsule_ids=args.capsule,
        limit=args.limit,
        offset=args.offset,
    )
    if not tasks:
        raise SystemExit("No capsules matched the given filters.")

    runner = CodexDockerRunner(
        codex_bin=args.codex_bin,
        codex_home=args.codex_home,
        profile=args.profile,
        docker_config=DockerConfig(
            image=args.image,
            memory=args.memory,
            cpus=args.cpus,
            timeout_sec=args.timeout,
        ),
        allow_web_search=args.allow_web_search,
    )

    run_dir, _ = run_benchmark(
        tasks=tasks,
        loader=loader,
        runner=runner,
        runs_dir=args.runs_dir,
        run_id=args.run_id,
        concurrency=args.concurrency,
        keep_workspace=args.keep_workspace,
    )
    print(f"\n[run] Saved run artifacts to {run_dir}", flush=True)

    if not args.no_eval:
        _, summary = evaluate_run(
            run_dir=run_dir,
            eval_llm_config=EvalLLMConfig(
                dotenv_path=args.dotenv,
                extractor_model=args.extractor_model,
                verifier_model=args.verifier_model,
                base_url=args.eval_base_url,
            ),
        )
        print("\n=== Evaluation Summary ===")
        print(json.dumps(summary.to_dict(), indent=2, ensure_ascii=False))


def _cmd_eval(args: argparse.Namespace) -> None:
    _, summary = evaluate_run(
        run_dir=args.run_dir,
        eval_llm_config=EvalLLMConfig(
            dotenv_path=args.dotenv,
            extractor_model=args.extractor_model,
            verifier_model=args.verifier_model,
            base_url=args.eval_base_url,
        ),
        reuse_extracted=args.reuse_extracted,
    )
    print("\n=== Evaluation Summary ===")
    print(json.dumps(summary.to_dict(), indent=2, ensure_ascii=False))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bench-codex",
        description="Minimal, extensible Docker-isolated benchmark harness for Codex on BixBench.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser("build-image", help="Build the minimal Docker execution image")
    p_build.add_argument("--image", default="bench-codex:minimal", help="Docker image tag")
    p_build.add_argument("--dockerfile", type=Path, default=Path("docker/Dockerfile"))
    p_build.set_defaults(func=_cmd_build_image)

    p_list = sub.add_parser("list-capsules", help="List capsules in BixBench.jsonl")
    p_list.add_argument("--bixbench-dir", type=Path, default=Path("../bixbench"))
    p_list.add_argument("--limit", type=int, default=None)
    p_list.add_argument("--offset", type=int, default=0)
    p_list.set_defaults(func=_cmd_list_capsules)

    p_run = sub.add_parser("run", help="Run Codex in Docker on BixBench capsules")
    p_run.add_argument("--bixbench-dir", type=Path, default=Path("../bixbench"))
    p_run.add_argument("--runs-dir", type=Path, default=Path("runs"))
    p_run.add_argument("--run-id", type=str, default=None)
    p_run.add_argument(
        "--capsule",
        action="append",
        default=None,
        help="Capsule short_id (e.g. bix-1) or capsule_uuid; repeatable",
    )
    p_run.add_argument("--limit", type=int, default=None)
    p_run.add_argument("--offset", type=int, default=0)
    p_run.add_argument("--concurrency", type=int, default=1)
    p_run.add_argument("--image", default="bench-codex:minimal")
    p_run.add_argument("--memory", default="8g")
    p_run.add_argument("--cpus", default="4")
    p_run.add_argument("--timeout", type=int, default=1800)
    p_run.add_argument("--codex-bin", type=Path, default=Path.home() / ".local" / "bin" / "codex")
    p_run.add_argument("--codex-home", type=Path, default=Path.home() / ".codex")
    p_run.add_argument("--profile", default="deepseek")
    p_run.add_argument("--allow-web-search", action="store_true", default=False)
    p_run.add_argument("--keep-workspace", action="store_true", default=False)
    p_run.add_argument("--no-eval", action="store_true", default=False)
    p_run.add_argument("--dotenv", type=Path, default=None)
    p_run.add_argument("--extractor-model", type=str, default=None)
    p_run.add_argument("--verifier-model", type=str, default=None)
    p_run.add_argument("--eval-base-url", type=str, default=None)
    p_run.set_defaults(func=_cmd_run)

    p_eval = sub.add_parser("eval", help="Extract answers and evaluate a completed run directory")
    p_eval.add_argument("run_dir", type=Path, help="Path to a run directory (e.g. runs/<run_id>)")
    p_eval.add_argument("--reuse-extracted", action="store_true", default=False)
    p_eval.add_argument("--dotenv", type=Path, default=None)
    p_eval.add_argument("--extractor-model", type=str, default=None)
    p_eval.add_argument("--verifier-model", type=str, default=None)
    p_eval.add_argument("--eval-base-url", type=str, default=None)
    p_eval.set_defaults(func=_cmd_eval)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
