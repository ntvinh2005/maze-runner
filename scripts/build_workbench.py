"""Validate JavaScript syntax and package a static workbench with measured artifacts."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from maze.__main__ import index_artifacts, index_v4, index_v5, index_v52


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out",default=str(ROOT/"dist"))
    args = parser.parse_args()
    target = Path(args.out).resolve()
    local_builds = {ROOT/"dist", ROOT/"artifacts"/"production"/"dist"}
    if target == ROOT or target in ROOT.parents or (ROOT in target.parents and target not in local_builds):
        raise ValueError("Choose dist or an independent output directory")
    if target.exists() and any(target.iterdir()):
        manifest = target/"manifest.json"
        if not manifest.is_file() or not {"runs","replays","evaluations","tournaments"} <= set(
                json.loads(manifest.read_text(encoding="utf8"))):
            raise ValueError("Choose an empty directory or an existing workbench build.")
    for script in (ROOT/"workbench").glob("*.mjs"):
        subprocess.run(["node","--check",str(script)],check=True)
    index = index_artifacts()
    v4 = index_v4()
    v4["matches"] = False
    v5 = index_v5()
    v5["matches"] = False
    v52 = index_v52()
    v52["matches"] = False
    shutil.copytree(ROOT/"workbench",target/"workbench",dirs_exist_ok=True)
    shutil.copyfile(ROOT/"workbench/index.html",target/"index.html")
    (target/"manifest.json").write_text(json.dumps(index),encoding="utf8")
    (target/"v4-manifest.json").write_text(json.dumps(v4),encoding="utf8")
    (target/"v5-manifest.json").write_text(json.dumps(v5),encoding="utf8")
    (target/"v52-manifest.json").write_text(json.dumps(v52),encoding="utf8")
    vendor = Path("node_modules/three")
    for relative in ("build/three.module.js","build/three.core.js",
                     "examples/jsm/controls/OrbitControls.js","LICENSE"):
        path = vendor/relative
        if not (ROOT/path).exists():
            parser.error("Install the pinned Three.js dependency with npm ci")
        (target/path).parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(ROOT/path,target/path)
    for path in {p for paths in index.values() for p in paths} | {
            p.replace("run.json","metrics.jsonl") for p in index["runs"]} | set(v4["recordings"]) | set(v5["recordings"]) | set(v52["recordings"]):
        if (ROOT/path).is_file():
            (target/path).parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(ROOT/path,target/path)
    print(f"Static workbench built at {target}")


if __name__=="__main__":
    main()

