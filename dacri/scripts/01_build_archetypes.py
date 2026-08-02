"""Materialize archetype DAGs to configs/dag_{di,se,cm}.json."""
from __future__ import annotations

import argparse
from pathlib import Path

from dacri.archetypes import build_di, build_se, build_cm


def main(out_dir: str = "configs") -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pairs = [("dag_di.json", build_di()), ("dag_se.json", build_se()), ("dag_cm.json", build_cm())]
    for name, dag in pairs:
        path = out / name
        dag.to_json(path)
        print(f"wrote {path}  (nodes={len(dag.nodes)} edges={len(dag.edges)} ar={dag.ar_order})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="configs")
    args = parser.parse_args()
    main(args.out_dir)
