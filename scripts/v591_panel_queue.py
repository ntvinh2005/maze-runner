"""Continue the frozen development panel as training milestones become available."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from time import sleep

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from v591_continue import RUN, STOP, alive
from maze.v591_panel import ARMS


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--after-pid",type=int,required=True)
    cli.add_argument("--workers",type=int,default=4)
    args=cli.parse_args()
    while alive(args.after_pid):
        if STOP.exists():
            return
        sleep(20)
    for arm in ("100k","250k"):
        while not ARMS[arm].is_file():
            if STOP.exists():
                return
            path=RUN/"status.json"
            if path.is_file():
                state=json.loads(path.read_text(encoding="utf-8"))
                if state["phase"] in ("stage_b_gate_closed","stopped_before_stage_b","trainer_failed","finished"):
                    return
            sleep(20)
        subprocess.run([sys.executable,"-u","-m","maze.v591_panel","--arm",arm,
                        "--workers",str(args.workers)],check=True)


if __name__=="__main__":
    main()
