"""Write one JSON descriptor per registered skill.

Usage: python -m vlm_programming_orchestrator.skills.export [out_dir]
"""

import json
import sys
from pathlib import Path

from .base import list_skills

DEFAULT_OUT_DIR = Path("skill_descriptors")


def export_descriptors(out_dir: Path = DEFAULT_OUT_DIR) -> list[Path]:
    """Write `<SkillName>.json` for every registered skill and return the paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for spec in list_skills():
        path = out_dir / f"{spec.name}.json"
        path.write_text(
            json.dumps(spec.descriptor(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8")
        written.append(path)
    return written


if __name__ == "__main__":
    for written_path in export_descriptors(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_OUT_DIR):
        print(written_path)
