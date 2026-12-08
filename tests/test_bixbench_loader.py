from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest

from bench_codex.benchmarks.bixbench import BixBenchLoader, extract_capsule_data


def _make_capsule_zip(zip_path: Path, entries: dict[str, bytes]) -> None:
    with zipfile.ZipFile(zip_path, "w") as zf:
        for name, content in entries.items():
            zf.writestr(name, content)


def test_extract_capsule_data_excludes_notebooks_and_flattens(tmp_path: Path) -> None:
    zp = tmp_path / "CapsuleFolder-abc.zip"
    _make_capsule_zip(
        zp,
        {
            "CapsuleFolder-abc/CapsuleData-abc/counts.csv": b"a,b\n1,2\n",
            "CapsuleFolder-abc/CapsuleData-abc/nested/meta.tsv": b"x\ty\n",
            "CapsuleFolder-abc/CapsuleNotebook-abc/CapsuleNotebook-abc_executed.ipynb": b"SECRET",
            "__MACOSX/CapsuleFolder-abc/CapsuleData-abc/._counts.csv": b"MAC",
        },
    )

    ws = tmp_path / "ws"
    extracted = extract_capsule_data(zp, ws)
    rel_paths = sorted(p.relative_to(ws).as_posix() for p in extracted)
    assert rel_paths == ["counts.csv", "nested/meta.tsv"]
    assert (ws / "counts.csv").read_bytes() == b"a,b\n1,2\n"
    assert not any("Notebook" in p.as_posix() or ".ipynb" in p.as_posix() for p in ws.rglob("*"))


def test_extract_capsule_data_without_outer_folder(tmp_path: Path) -> None:
    zp = tmp_path / "CapsuleFolder-xyz.zip"
    _make_capsule_zip(
        zp,
        {
            "CapsuleData-xyz/data.csv": b"1,2,3\n",
            "CapsuleNotebook-xyz/solution.ipynb": b"{}",
        },
    )
    ws = tmp_path / "ws"
    extracted = extract_capsule_data(zp, ws)
    assert [p.relative_to(ws).as_posix() for p in extracted] == ["data.csv"]


def test_loader_groups_and_filters(tmp_path: Path) -> None:
    bix_dir = tmp_path / "bixbench_root"
    (bix_dir / "bixbench").mkdir(parents=True)
    rows = [
        {
            "capsule_uuid": "uuid-1",
            "short_id": "bix-1",
            "question_id": "bix-1-q1",
            "question": "Q1?",
            "ideal": "0.1",
            "eval_mode": "str_verifier",
            "data_folder": "c1.zip",
        },
        {
            "capsule_uuid": "uuid-1",
            "short_id": "bix-1",
            "question_id": "bix-1-q2",
            "question": "Q2?",
            "ideal": "(1,2)",
            "eval_mode": "range_verifier",
            "data_folder": "c1.zip",
        },
        {
            "capsule_uuid": "uuid-2",
            "short_id": "bix-2",
            "question_id": "bix-2-q1",
            "question": "Q3?",
            "ideal": "foo",
            "eval_mode": "llm_verifier",
            "data_folder": "c2.zip",
        },
    ]
    (bix_dir / "BixBench.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )

    loader = BixBenchLoader(bix_dir)
    all_tasks = loader.load_tasks()
    assert len(all_tasks) == 2
    assert all_tasks[0].short_id == "bix-1"
    assert [q.question_id for q in all_tasks[0].questions] == ["bix-1-q1", "bix-1-q2"]

    filtered = loader.load_tasks(capsule_ids=["bix-2"])
    assert len(filtered) == 1
    assert filtered[0].capsule_id == "uuid-2"

    with pytest.raises(ValueError, match="Unknown capsule ID"):
        loader.load_tasks(capsule_ids=["bix-999"])
