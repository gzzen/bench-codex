from __future__ import annotations

import json
import shutil
import zipfile
from collections import OrderedDict
from pathlib import Path, PurePosixPath
from typing import Sequence

from ..models import CapsuleTask, Question


def _relative_capsule_data_path(member_name: str) -> Path | None:
    """Return the relative destination path for a file inside CapsuleData-*, or None to skip."""
    if not member_name or member_name.endswith("/"):
        return None
    posix = PurePosixPath(member_name)
    parts = posix.parts
    if any(p == "__MACOSX" or p.startswith("CapsuleNotebook-") for p in parts):
        return None

    data_idx: int | None = None
    for idx, part in enumerate(parts):
        if part.startswith("CapsuleData-"):
            data_idx = idx
            break
    if data_idx is None:
        return None

    rel_parts = parts[data_idx + 1 :]
    if not rel_parts:
        return None
    if any(p in ("", ".", "..") or p.startswith("/") for p in rel_parts):
        return None
    return Path(*rel_parts)


def extract_capsule_data(zip_path: Path, dest_dir: Path) -> list[Path]:
    """Safely extract ONLY CapsuleData-* files from a BixBench zip into dest_dir."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_root = dest_dir.resolve()
    extracted: list[Path] = []

    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            rel_path = _relative_capsule_data_path(info.filename)
            if rel_path is None:
                continue
            target = (dest_root / rel_path).resolve()
            if not target.is_relative_to(dest_root):
                raise ValueError(f"Unsafe zip member path detected: {info.filename!r}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            extracted.append(target)

    if not extracted:
        raise ValueError(f"No CapsuleData-* files found in {zip_path}")
    return extracted


class BixBenchLoader:
    """Loads BixBench.jsonl grouped by capsule and prepares leak-free CapsuleData workspaces."""

    def __init__(self, bixbench_dir: Path) -> None:
        self.bixbench_dir = Path(bixbench_dir)
        self.jsonl_path = self.bixbench_dir / "BixBench.jsonl"
        self.capsules_dir = self.bixbench_dir / "bixbench"

    def load_tasks(
        self,
        capsule_ids: Sequence[str] | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[CapsuleTask]:
        if not self.jsonl_path.exists():
            raise FileNotFoundError(f"BixBench dataset file not found: {self.jsonl_path}")

        grouped: OrderedDict[str, dict] = OrderedDict()
        with self.jsonl_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                cid = str(row["capsule_uuid"])
                if cid not in grouped:
                    grouped[cid] = {
                        "capsule_id": cid,
                        "short_id": str(row["short_id"]),
                        "data_archive": str(row["data_folder"]),
                        "questions": [],
                        "metadata": {
                            "version": row.get("version"),
                            "categories": row.get("categories"),
                            "paper": row.get("paper"),
                        },
                    }
                grouped[cid]["questions"].append(
                    Question(
                        question_id=str(row["question_id"]),
                        question=str(row["question"]),
                        ideal=str(row["ideal"]),
                        eval_mode=str(row["eval_mode"]),
                        metadata={
                            "id": row.get("id"),
                            "categories": row.get("categories"),
                        },
                    )
                )

        tasks = [
            CapsuleTask(
                capsule_id=g["capsule_id"],
                short_id=g["short_id"],
                data_archive=g["data_archive"],
                questions=tuple(g["questions"]),
                metadata=g["metadata"],
            )
            for g in grouped.values()
        ]

        if capsule_ids:
            wanted = {c.strip() for c in capsule_ids if c.strip()}
            tasks = [
                t for t in tasks if t.capsule_id in wanted or t.short_id in wanted
            ]
            found = {t.capsule_id for t in tasks} | {t.short_id for t in tasks}
            missing = sorted(w for w in wanted if w not in found)
            if missing:
                raise ValueError(f"Unknown capsule ID(s): {', '.join(missing)}")

        if offset:
            tasks = tasks[offset:]
        if limit is not None:
            tasks = tasks[:limit]
        return tasks

    def prepare_workspace(self, task: CapsuleTask, dest_dir: Path) -> Path:
        zip_path = self.capsules_dir / task.data_archive
        if not zip_path.exists():
            raise FileNotFoundError(f"Capsule archive not found: {zip_path}")
        extract_capsule_data(zip_path, dest_dir)
        return dest_dir
