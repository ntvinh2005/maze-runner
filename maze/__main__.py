"""Local command line for training, evaluation, replay and workbench."""
import argparse
from dataclasses import asdict
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import time
from urllib.parse import urlsplit

import torch

from .evaluate import evaluate, verify_replay, write_json
from .policies import Administrator, Runner
from .train import Training, hardware, load_policy, source_device, train
from .world import Rules

ROOT = Path(__file__).resolve().parents[1]


def load_config(path):
    data = json.loads(Path(path).read_text(encoding="utf8"))
    return Rules(**data.get("world",{})),Training(**data.get("training",{})),data.get("budget",{})


def parser():
    main = argparse.ArgumentParser(prog="python -m maze")
    commands = main.add_subparsers(dest="command",required=True)
    for name in ("train","evaluate","tournament","benchmark"):
        cmd = commands.add_parser(name)
        cmd.add_argument("--config",default=None if name=="train" else str(ROOT/"configs/full.json"))
        cmd.add_argument("--device",choices=["cpu","cuda","auto"],default="auto")
        cmd.add_argument("--threads",type=int,default=2)
        cmd.add_argument("--out",required=True)
        if name in {"train","evaluate","tournament"}:
            cmd.add_argument("--runner-checkpoint",action="append" if name=="tournament" else "store")
            cmd.add_argument("--admin-checkpoint",action="append" if name=="tournament" else "store")
        if name in {"train","benchmark"}:
            cmd.add_argument("--seed",type=int,default=None)
            cmd.add_argument("--steps",type=int)
            cmd.add_argument("--seconds",type=float)
        if name=="train":
            cmd.add_argument("--resume")
        if name in {"evaluate","tournament"}:
            cmd.add_argument("--episodes",type=int,default=16)
            cmd.add_argument("--split",choices=["validation","test"],default="validation")
            cmd.add_argument("--offset",type=int,default=0)
            cmd.add_argument("--replays")
            cmd.add_argument("--stochastic",action="store_true")
        if name=="evaluate":
            cmd.add_argument("--runner",choices=["reference","random","local","local-radio","shelter"],default="reference")
            cmd.add_argument("--admin",choices=["static","random","delay"],default="random")
            cmd.add_argument("--no-memory",action="store_true")
            cmd.add_argument("--communication",choices=["normal","disabled","shuffled","fresh"],default="normal")
    check = commands.add_parser("verify-replay")
    check.add_argument("path")
    serve = commands.add_parser("workbench")
    serve.add_argument("--port",type=int,default=8765)
    return main


def identifier(path):
    return f"learned:{Path(path).parent.name}/{Path(path).name}"


def index_artifacts():
    artifacts = ROOT/"artifacts"
    patterns = {"replays":"replays/**/*.json","runs":"runs/**/run.json",
                "evaluations":"evaluations/**/*.json","tournaments":"tournaments/**/*.json"}
    return {kind:sorted(str(p.relative_to(ROOT).as_posix()) for p in artifacts.glob(pattern))
            for kind,pattern in patterns.items()}


class Handler(SimpleHTTPRequestHandler):
    def do_GET(self):
        path = urlsplit(self.path).path
        if path=="/api/artifacts":
            payload = json.dumps(index_artifacts()).encode()
            self.send_response(200)
            self.send_header("Content-Type","application/json")
            self.send_header("Cache-Control","no-store")
            self.send_header("Content-Length",str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        elif path=="/":
            self.path = "/workbench/index.html"
            super().do_GET()
        else:
            super().do_GET()


def main():
    args = parser().parse_args()
    if args.command=="verify-replay":
        verify_replay(json.loads(Path(args.path).read_text(encoding="utf8")))
        print("Replay verified")
        return
    if args.command=="workbench":
        with ThreadingHTTPServer(("127.0.0.1",args.port),partial(Handler,directory=ROOT)) as server:
            print(f"Workbench at http://127.0.0.1:{args.port}",flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
        return
    torch.set_num_threads(args.threads)
    device = source_device(args.device)
    resume = torch.load(args.resume,map_location="cpu",weights_only=True) if args.command=="train" and args.resume else None
    if resume and not args.config:
        rules,cfg,budget = Rules(**resume["rules"]),Training(**resume["training"]),{}
    else:
        rules,cfg,budget = load_config(args.config or ROOT/"configs/smoke.json")
    if args.command in {"train","benchmark"}:
        seed = args.seed if args.seed is not None else (resume["seed"] if resume else 42)
        steps = args.steps if args.steps is not None else budget.get("steps",2048)
        seconds = args.seconds if args.seconds is not None else budget.get("seconds",60)
        if args.command=="train":
            train(rules,cfg,args.out,seed=seed,device=device,steps=steps,seconds=seconds,threads=args.threads,
                  resume=args.resume,runner_path=args.runner_checkpoint,admin_path=args.admin_checkpoint)
        else:
            from .train import collect
            import numpy as np
            runner,admin = Runner(cfg.width).to(device),Administrator(cfg.width).to(device)
            elapsed = total = agents = decisions = episodes = 0
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            start = time.perf_counter()
            while total < steps and elapsed < seconds:
                _,row = collect(rules,cfg,range(seed+episodes,seed+episodes+cfg.envs),
                                runner,admin,"runner",device,rng)
                total += row["env_steps"]
                agents += row["agent_transitions"]
                decisions += row["admin_decisions"]
                episodes += row["episodes"]
                elapsed = time.perf_counter()-start
            report = dict(hardware=hardware(device,runner,admin), rules=asdict(rules), seed=seed, episodes=episodes,
                          env_steps=total, agent_transitions=agents, decisions=decisions, seconds=elapsed,
                          env_steps_per_second=total/elapsed, transitions_per_second=agents/elapsed,
                          scope="Batched rollout and simulation, including legality checks, without optimization")
            write_json(args.out,report)
            print(json.dumps(report,indent=2))
        return
    settings = dict(episodes=args.episodes,split=args.split,offset=args.offset,device=device,greedy=not args.stochastic)
    if args.command=="evaluate":
        r,a = args.runner_checkpoint,args.admin_checkpoint
        labels = dict(runner=identifier(r) if r else f"scripted:{args.runner}",
                      admin=identifier(a) if a else f"scripted:{args.admin}")
        report = evaluate(rules,load_policy(r,"runner",device) if r else args.runner,
                          load_policy(a,"admin",device) if a else args.admin, labels=labels,replay_dir=args.replays,
                          memory=not args.no_memory,communication=args.communication,**settings)
        write_json(args.out,report)
        print(json.dumps(report["summary"],indent=2))
    else:
        rs = dict([(f"scripted:{x}",x) for x in ("random","local","reference")]+
                  [(identifier(p),load_policy(p,"runner",device)) for p in args.runner_checkpoint or []])
        ads = dict([(f"scripted:{x}",x) for x in ("static","random","delay")]+
                   [(identifier(p),load_policy(p,"admin",device)) for p in args.admin_checkpoint or []])
        cells = []
        for i,(rn,r) in enumerate(rs.items()):
            for j,(an,a) in enumerate(ads.items()):
                report = evaluate(rules,r,a,labels={"runner":rn,"admin":an},
                                  replay_dir=Path(args.replays)/f"{i}-{j}" if args.replays else None,**settings)
                cells.append(dict(row=i,column=j,**report))
                write_json(args.out,dict(schema=1,runners=list(rs),administrators=list(ads),
                                         complete=len(cells)==len(rs)*len(ads),cells=cells))
                print(rn,an,report["summary"]["escape_rate"],flush=True)


if __name__=="__main__":
    main()

