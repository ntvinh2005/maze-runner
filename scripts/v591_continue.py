"""Supervise detached Stage A -> B, preserve recovery copies and report progress."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from time import sleep, time

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from maze.v591 import CHECKPOINT,ROOT

RUN=ROOT/"continuation"
STOP=RUN/"stop-training"


def atomic(path,body):
    work=path.with_suffix(".tmp")
    work.write_text(json.dumps(body,indent=2,allow_nan=False),encoding="utf-8")
    work.replace(path)


def alive(pid):
    if os.name=="nt":
        from ctypes import WinDLL, wintypes
        library=WinDLL("kernel32",use_last_error=True)
        library.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD]
        library.OpenProcess.restype=wintypes.HANDLE
        library.WaitForSingleObject.argtypes=[wintypes.HANDLE,wintypes.DWORD]
        library.WaitForSingleObject.restype=wintypes.DWORD
        library.CloseHandle.argtypes=[wintypes.HANDLE]
        handle=library.OpenProcess(0x00100000,False,pid)
        if not handle:
            return False
        try:
            return library.WaitForSingleObject(handle,0)==258
        finally:
            library.CloseHandle(handle)
    try:
        os.kill(pid,0)
    except ProcessLookupError:
        return False
    return True


def checkpoint_metadata(path):
    """Reject the short window between a complete model write and its manifest."""
    try:
        data=path.read_bytes()
        manifest=json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    except (FileNotFoundError,PermissionError,json.JSONDecodeError):
        return None
    if sha256(data).hexdigest()!=manifest["sha256"]:
        return None
    return manifest,data


def preserve(label,checkpoint,slot):
    state,data=checkpoint
    target=RUN/f"{label}.recovery-{slot}.pt"
    temp=target.with_suffix(".tmp")
    temp.write_bytes(data)
    temp.replace(target)
    atomic(target.with_suffix(".json"),state)


def gate(previous,checkpoint):
    data=torch.load(checkpoint,map_location="cpu",weights_only=True)
    if data["ticks"]!=previous["manifest"][-1]["ticks"]:
        return dict(pass_gate=False,reason="checkpoint and manifest disagree")
    metrics=previous["manifest"][-5:]
    scores=[batch.get(key,float("nan")) for batch in metrics for key in ("policy","value","entropy")]
    valid=all(math.isfinite(x) for x in scores)
    tensors=all(torch.isfinite(t).all().item() for key in ("actor","critic") for t in data[key].values())
    rows=[r for b in metrics for r in b["runs"] if r["terminated"] and not r["reset"]]
    full=sum(r["full"] for r in rows)
    unlocked=sum(r["opened"] for r in rows)
    opened=bool(rows and unlocked/len(rows)>=.45)
    return dict(pass_gate=valid and tensors and opened and full>0,normal_episodes=len(rows),
                full_escapes=full,key_deliveries=unlocked,finite_metrics=valid,finite_weights=tensors)


def late_progress(meta):
    """Check like-for-like Light strata before using the remaining budget."""
    recent=defaultdict(list)
    early=defaultdict(list)
    for b in meta["manifest"]:
        if not b["runs"] or not any(r["preset"]=="light" for r in b["runs"]):
            continue
        for r in b["runs"]:
            if r["preset"]!="light" or not r["terminated"] or r["reset"]:
                continue
            if 100000<b["ticks"]<=140000:
                early[r["size"]].append(r)
            elif b["ticks"]>=210000:
                recent[r["size"]].append(r)
    results=[]
    for size in sorted(set(early)&set(recent)):
        left,right=early[size],recent[size]
        if min(len(left),len(right))<8:
            continue
        def rates(episodes):
            n=len(episodes)
            return dict(n=n,full=sum(r["full"] for r in episodes)/n,
                        delivery=sum(r["opened"] for r in episodes)/n,
                        deaths=sum(r["deaths"] for r in episodes)/n)
        a,b=rates(left),rates(right)
        results.append(dict(size=size,early=a,recent=b,improves=b["deaths"]<=a["deaths"]+.25 and
                            b["full"]>=a["full"]-.05 and
                            (b["full"]>=a["full"]+.10 or b["delivery"]>=a["delivery"]+.15)))
    return dict(pass_gate=bool(results) and any(x["improves"] for x in results) and
                all(x["recent"]["full"]>=x["early"]["full"]-.15 for x in results),strata=results)


def monitor(label,pid,path,status,proc=None):
    last=-1
    slot=0
    while True:
        loaded=checkpoint_metadata(path)
        if loaded and loaded[0]["manifest"]:
            state,_=loaded
            tail=state["manifest"][-1]
            if tail["ticks"]!=last:
                last=tail["ticks"]
                preserve(label,loaded,slot)
                slot=(slot+1)%3
                status.update(phase=label,pid=pid,ticks=last,updates=tail["updates"],jobs=tail["jobs"],
                              elapsed_local_seconds=tail["seconds"],updated=time())
                atomic(RUN/"status.json",status)
        if (proc is not None and proc.poll() is not None) or not alive(pid):
            return checkpoint_metadata(path)
        sleep(20)


def launch_stage(path,target,seconds,suffix):
    args=[sys.executable,"-u","-m","maze.v591_train","--out",str(path),"--ticks",str(target),
          "--seconds",str(max(1,int(seconds))),"--workers","8","--batch","8","--epochs","1",
          "--stage","b","--resume","--stop-file",str(STOP)]
    saved=torch.load(path,weights_only=True,map_location="cpu")
    if saved["config"]["stage"]=="a":
        args.append("--advance-stage")
    with (RUN/f"{suffix}.log").open("a",encoding="utf-8") as stdout, (
            RUN/f"{suffix}.stderr.log").open("a",encoding="utf-8") as stderr:
        proc=subprocess.Popen(args,stdout=stdout,stderr=stderr)
    (RUN/f"{suffix}.pid").write_text(str(proc.pid),encoding="ascii")
    return proc


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--stage-a-pid",type=int,required=True)
    cli.add_argument("--budget",type=int,default=28800)
    cli.add_argument("--hold-after-250k",action="store_true")
    args=cli.parse_args()
    RUN.mkdir(parents=True,exist_ok=True)
    started=(RUN/"stage-a.pid").stat().st_mtime
    status=dict(budget_seconds=args.budget,started=started)
    last=monitor("stage-a",args.stage_a_pid,CHECKPOINT,status)
    if not last or status.get("ticks",0)<100000 or STOP.exists():
        status.update(phase="stopped_before_stage_b",updated=time())
        atomic(RUN/"status.json",status)
        return
    choice=gate(last[0],CHECKPOINT)
    status["stage_b_gate"]=choice
    remaining=args.budget-(time()-started)
    if not choice["pass_gate"] or remaining<=0:
        status.update(phase="stage_b_gate_closed",updated=time())
        atomic(RUN/"status.json",status)
        return
    dest=RUN/"stage-b.pt"
    if not dest.exists():
        temp=dest.with_suffix(".tmp")
        temp.write_bytes(last[1])
        temp.replace(dest)
        atomic(dest.with_suffix(".json"),last[0])
    proc=launch_stage(dest,250000,remaining,"stage-b")
    status["stage_b_pid"]=proc.pid
    final=monitor("stage-b",proc.pid,dest,status,proc)
    proc.wait()
    remaining=args.budget-(time()-started)
    progress=late_progress(final[0]) if final else {"pass_gate":False}
    status["continuation_gate"]=progress
    if (proc.returncode==0 and status.get("ticks",0)>=250000 and progress["pass_gate"]
            and not STOP.exists() and not args.hold_after_250k and remaining>0):
        proc=launch_stage(dest,500000,remaining,"stage-b-extension")
        monitor("stage-b-extension",proc.pid,dest,status,proc)
        proc.wait()
    status.update(phase="finished" if proc.returncode==0 else "trainer_failed",
                  exit_code=proc.returncode,updated=time())
    atomic(RUN/"status.json",status)


if __name__=="__main__":
    main()
