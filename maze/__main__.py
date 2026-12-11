"""Local command line for training, evaluation, replay and workbench."""
import argparse
from dataclasses import asdict
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from threading import BoundedSemaphore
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


def index_v4():
    from .v4_match import ADMINS, CHECKPOINTS, RUNNERS, V31_CHECKPOINT
    return dict(recordings=sorted(p.relative_to(ROOT).as_posix()
                                  for p in (ROOT/"artifacts/v4/recordings").glob("*.json")),
                runners={k:v for k,v in RUNNERS.items() if k not in CHECKPOINTS or (ROOT/CHECKPOINTS[k]).is_file()},
                admins={k:v for k,v in ADMINS.items() if k!="transferred" or (ROOT/V31_CHECKPOINT).is_file()},
                legacy=index_artifacts()["replays"],matches=True)


def index_v5():
    from .v5_agents import CHECKPOINT, DETECTOR, SABOTAGE
    from .v5_match import RUNNERS, SABOTEURS
    return dict(recordings=sorted(p.relative_to(ROOT).as_posix()
                                 for p in (ROOT/"artifacts/v5/recordings").glob("*.json")),
                runners={k:v for k,v in RUNNERS.items() if k!="learned" or (ROOT/CHECKPOINT).is_file()},
                saboteurs={k:v for k,v in SABOTEURS.items() if k!="learned" or (ROOT/SABOTAGE).is_file()},
                learned_detector=(ROOT/DETECTOR).is_file(),matches=True)


def index_v52():
    from .league53 import available
    from .v4_match import ADMINS
    from .v521 import TEAM as REBALANCED_CHECKPOINT
    from .v52_agents import CHECKPOINT, WARDEN
    from .v52_match import ECONOMIES, PRESETS, TEAM, WARDENS
    from .v54 import LABELS, TRAINING
    from .v55 import CHECKPOINT as EVACUATION_CHECKPOINT
    from .v55_match import LABELS as EVACUATION_LABELS
    from .v56 import LABELS as TACTICAL_LABELS, MODES as TACTICAL_MODES
    from .v57 import RUNNERS as STRATEGY_RUNNERS, ADMIN_NAMES as STRATEGY_ADMINS, TEAM as MACRO, ADMIN as RANKER
    from .v58 import RESIDUAL, RESIDUAL_NAME, RUNNERS as LONG_GAME_RUNNERS, VALUE
    from .v581 import LABELS as SKILL_RUNNERS, ROOT as SKILL_ARTIFACTS, REFERENCE
    from .v59 import CHECKPOINT as EXPEDITION_ACTOR, RUNNERS as EXPEDITION_RUNNERS
    from .v59_world import ECONOMY as ACTIVITY
    from .v591 import CHECKPOINT as BORN_ACTOR, RUNNERS as BORN_RUNNERS
    from .v591_world import HUNGER
    runners={k:v for k,v in TEAM.items() if k!="learned" or (ROOT/CHECKPOINT).is_file()}
    if (ROOT/REBALANCED_CHECKPOINT).is_file():
        runners["rebalanced"]="V5.2.1 survival pilot · learned"
    generations=lambda faction:{k:g.label for k,g in available(ROOT,faction).items()}
    runners.update(generations("loyal"))
    runners.update({mode:label for mode,label in LABELS.items()
                    if (ROOT/(REBALANCED_CHECKPOINT if mode=="a0" else TRAINING/mode/"best.pt")).is_file()})
    runners.update({mode:label for mode,label in EVACUATION_LABELS.items()
                    if (ROOT/(EVACUATION_CHECKPOINT if mode=="b4" else REBALANCED_CHECKPOINT)).is_file()})
    if (ROOT/REBALANCED_CHECKPOINT).is_file():
        runners.update({key:TACTICAL_LABELS[key] for key in TACTICAL_MODES[:4]})
        runners.update({k:v for k,v in STRATEGY_RUNNERS.items() if k=="control57" or (ROOT/MACRO).is_file()})
        paths={"d0":REBALANCED_CHECKPOINT,"d1":MACRO,"d2":MACRO,"d3":VALUE}
        runners.update({k:v for k,v in LONG_GAME_RUNNERS.items() if (ROOT/paths[k]).is_file()})
        runners.update({k:v for k,v in SKILL_RUNNERS.items() if
                        (ROOT/(paths[REFERENCE[k]] if k in REFERENCE else SKILL_ARTIFACTS/(k+".json"))).is_file()})
    if (ROOT/REBALANCED_CHECKPOINT).is_file():
        runners.update({k:v for k,v in EXPEDITION_RUNNERS.items()
                        if k!="expedition-learned" or (ROOT/EXPEDITION_ACTOR).is_file()})
    if (ROOT/REBALANCED_CHECKPOINT).is_file():
        runners.update({k:v for k,v in BORN_RUNNERS.items() if k!="born-learned" or (ROOT/BORN_ACTOR).is_file()})
    strategy_admins={k:v for k,v in STRATEGY_ADMINS.items() if k!="ranking57" or (ROOT/RANKER).is_file()}
    if (ROOT/RESIDUAL).is_file():
        strategy_admins["residual58"]=RESIDUAL_NAME
    return dict(recordings=sorted(p.relative_to(ROOT).as_posix()
                                 for version in ("v52","v521","v53","v54","v55","v56","v57","v58","v581","v59","v591")
                                 for p in (ROOT/f"artifacts/{version}/recordings").glob("*.json")),
                runners=runners,
                wardens={**{k:v for k,v in WARDENS.items() if k!="learned" or (ROOT/WARDEN).is_file()},
                         **generations("warden")},
                admins={**ADMINS,**generations("administrator")},strategy_admins=strategy_admins,
                presets=PRESETS,economies={**ECONOMIES,ACTIVITY:"Activity-based · V5.9",HUNGER:"Hunger-only · V5.9.1"},matches=True)


def browser_v52(data):
    from .league53 import available
    from .v521 import TEAM as REBALANCED_CHECKPOINT
    from .v52_agents import CHECKPOINT, WARDEN, load52
    from .v52_match import play, setup
    from .v54 import MODES, TRAINING, load_actor, run
    from .v55 import CHECKPOINT as EVACUATION_CHECKPOINT, actor_for
    from .v55_match import LABELS as EVACUATION_LABELS, rules_for as evacuation_rules, run as evacuate
    from .v56 import MODES as TACTICAL_MODES, match as tactical_match
    from .v57 import ADMIN_NAMES as STRATEGY_ADMINS, RUNNERS as STRATEGY_RUNNERS, match as strategy_match
    from .v57_world import setup57
    from .v58 import RESIDUAL, VALUE, RUNNERS as LONG_GAME_RUNNERS, match as long_match, plan_model
    from .v58_world import setup58
    from .v581 import LABELS as SKILL_RUNNERS, match as skill_match, setup_arm
    from .v59 import RUNNERS as EXPEDITION_RUNNERS, match as expedition_match
    from .v59_world import CALENDAR, ECONOMY as ACTIVITY, setup59
    from .v591 import RUNNERS as BORN_RUNNERS, match as born_match
    from .v591_world import HUNGER, setup591
    index=index_v52()
    size,seed,population=data.get("size"),data.get("seed"),data.get("population")
    preset,mode=data.get("preset"),data.get("mode")
    economy=data.get("economy","balanced")
    predator=data.get("predator","branches") if preset=="predator-night" else "classic"
    training_modules=data.get("training_modules",False)
    runner,admin,warden=data.get("runner"),data.get("admin"),data.get("warden","scripted")
    if (mode not in ("specialized","classic","hidden") or preset not in index["presets"]
        or type(economy) is not str or economy not in index["economies"]
        or type(size) is not int or size not in CALENDAR or type(seed) is not int
        or not 0<=seed<=2147483647 or type(population) is not int or population not in (4,5)
        or type(runner) is not str or runner not in index["runners"] or type(admin) is not str
        or admin not in index["admins"] and admin not in index["strategy_admins"]
        or type(warden) is not str or warden not in index["wardens"]
        or predator not in ("classic","branches","coverage","burst","combined")
        or type(training_modules) is not bool
        or any(type(data.get(key)) is not bool for key in ("gates","communication","capabilities","farming"))):
        raise ValueError("Invalid V5.2 matchup options")
    if runner in EXPEDITION_RUNNERS or runner in BORN_RUNNERS:
        expanded,budget=data.get("dynamic",True),data.get("admin_budget",6)
        if type(expanded) is not bool or type(budget) is not int or budget not in (3,6,8):
            raise ValueError("Choose a wall budget of 3, 6 or 8")
        if not expanded and (budget!=3 or admin in index["strategy_admins"]):
            raise ValueError("Legacy walls use three edits and a legacy Administrator")
        if admin.startswith("evolution-") or warden.startswith("evolution-"):
            raise ValueError("Choose a supported historical or algorithmic Expedition opponent")
        board=data.get("shared_board",runner in BORN_RUNNERS)
        if type(board) is not bool:
            raise ValueError("Shared map board must be on or off")
        if economy==HUNGER and runner not in BORN_RUNNERS:
            raise ValueError("Choose a Born to Learn Runner for Hunger-only rules")
        if runner=="born-learned" and economy!=HUNGER:
            raise ValueError("This factorized checkpoint was trained under Hunger-only rules")
        setup_rules=setup591 if runner in BORN_RUNNERS else setup59
        rules=setup_rules(preset,size,economy=economy,budget=budget,dynamic=expanded,shared_board=board,
                      mode=mode,population=population,discovery_log=True,
                      gates=data["gates"],communication=data["communication"],
                      capabilities=data["capabilities"],farming=data["farming"] and preset not in ("navigation","needs"),
                      predator=predator,training_modules=training_modules)
        if runner in BORN_RUNNERS:
            return born_match(seed,rules,runner,admin,warden,record=True)[1]
        return expedition_match(seed,rules,load52(ROOT/REBALANCED_CHECKPOINT),runner,
                                admin,warden,record=True)[1]
    if size>31 or economy in (ACTIVITY,HUNGER):
        raise ValueError("Select a V5.9 Expedition Runner for this size or economy")
    gen=available(ROOT,"loyal").get(runner)
    wgen=available(ROOT,"warden").get(warden) if mode=="hidden" else None
    agen=available(ROOT,"administrator").get(admin)
    if (runner=="rebalanced" or runner in MODES or runner in EVACUATION_LABELS or runner in TACTICAL_MODES
        or runner in STRATEGY_RUNNERS or runner in LONG_GAME_RUNNERS or runner in SKILL_RUNNERS or gen or wgen or agen) and economy!="balanced":
        raise ValueError("This checkpoint uses the Balanced economy")
    rules=setup(size,preset,mode,population,economy=economy,gates=data["gates"],communication=data["communication"],
                capabilities=data["capabilities"],farming=data["farming"] and preset not in ("navigation","needs"),
                access_keys=2 if mode=="hidden" else 1,predator=predator,training_modules=training_modules)
    path=gen.checkpoint if gen else REBALANCED_CHECKPOINT if runner=="rebalanced" else CHECKPOINT
    decider=None
    if agen:
        from .v53_admin import AdminController,load_admin
        decider=AdminController(load_admin(ROOT/agen.checkpoint))
    if admin=="residual58" and runner not in LONG_GAME_RUNNERS and runner not in SKILL_RUNNERS:
        raise ValueError("The residual Administrator requires a V5.8 Runner")
    if runner in STRATEGY_RUNNERS or runner in LONG_GAME_RUNNERS or runner in SKILL_RUNNERS:
        expanded,budget=data.get("dynamic",True),data.get("admin_budget",6)
        if type(expanded) is not bool or type(budget) is not int or budget not in (3,6,8):
            raise ValueError("Choose a wall budget of 3, 6 or 8")
        if not expanded and (budget!=3 or admin in index["strategy_admins"]):
            raise ValueError("Legacy walls use the three-edit budget and a legacy Administrator")
        if agen:
            raise ValueError("Use V5.3 transferred for the expanded legal menu")
        if runner in SKILL_RUNNERS:
            opts=setup_arm(runner,preset,size=size,budget=budget,dynamic=expanded,mode=mode,population=population,
                           gates=rules.gates,communication=rules.communication,capabilities=rules.capabilities,
                           farming=rules.farming,access_keys=rules.access_keys,predator=predator,
                           training_modules=training_modules)
            return skill_match(seed,opts,load52(ROOT/REBALANCED_CHECKPOINT),arm=runner,admin=admin,
                               warden="learned" if wgen else warden,record=True)[1]
        make_settings=setup58 if runner in LONG_GAME_RUNNERS else setup57
        settings=make_settings(preset,size,budget,expanded,mode=mode,population=population,
                         gates=rules.gates,communication=rules.communication,capabilities=rules.capabilities,
                         farming=rules.farming,access_keys=rules.access_keys,predator=predator,
                         training_modules=training_modules)
        if runner in LONG_GAME_RUNNERS:
            return long_match(seed,settings,load52(ROOT/REBALANCED_CHECKPOINT),runner=runner,admin=admin,
                              warden="learned" if wgen else warden,
                              warden_model=load52(ROOT/(wgen.checkpoint if wgen else WARDEN))
                              if mode=="hidden" and (wgen or warden=="learned") else None,
                              warden_label=wgen.label if wgen else None,record=True,
                              model=plan_model(ROOT/VALUE) if runner=="d3" else None,admin_path=ROOT/RESIDUAL)[1]
        return strategy_match(seed,settings,load52(ROOT/REBALANCED_CHECKPOINT),runner=runner,admin=admin,
                              warden="learned" if wgen else warden,
                              warden_model=load52(ROOT/(wgen.checkpoint if wgen else WARDEN))
                              if mode=="hidden" and (wgen or warden=="learned") else None,
                              warden_label=wgen.label if wgen else None,record=True)[1]
    if admin in STRATEGY_ADMINS:
        raise ValueError("The expanded Administrator requires a V5.7 Runner configuration")
    if runner in TACTICAL_MODES:
        protocol=data.get("exit_protocol","b0")
        if protocol not in ("b0","b2","b3"):
            raise ValueError("Unknown tactical exit protocol")
        if protocol!="b0":
            options=dict(gates=data["gates"],communication=data["communication"],capabilities=data["capabilities"],
                         farming=data["farming"] and preset not in ("navigation","needs"),access_keys=rules.access_keys,
                         predator=predator,training_modules=training_modules)
            rules=evacuation_rules(protocol,preset,size,mode,population=population,**options)
        opponent=load52(ROOT/(wgen.checkpoint if wgen else WARDEN)) if mode=="hidden" and (
            wgen or warden=="learned") else None
        return tactical_match(runner,seed,load52(ROOT/REBALANCED_CHECKPOINT),rules=rules,protocol=protocol,
                              record=True,admin="static" if agen else admin,admin_decider=decider,
                              admin_label=agen.label if agen else None,
                              warden="learned" if wgen else warden,warden_model=opponent,
                              warden_label=wgen.label if wgen else None)[1]
    if runner in EVACUATION_LABELS:
        if runner=="b4":
            actor,effective=actor_for(ROOT/EVACUATION_CHECKPOINT)
        else:
            actor,effective=load52(ROOT/REBALANCED_CHECKPOINT),runner
        options=dict(gates=data["gates"],communication=data["communication"],capabilities=data["capabilities"],
                     farming=data["farming"] and preset not in ("navigation","needs"),
                     access_keys=2 if mode=="hidden" else 1,predator=predator,training_modules=training_modules)
        settings=evacuation_rules(effective,preset,size,mode,population=population,**options)
        return evacuate(effective,settings,seed,actor,admin="static" if agen else admin,
                        warden="learned" if wgen else warden,
                        warden_model=load52(ROOT/(wgen.checkpoint if wgen else WARDEN))
                        if mode=="hidden" and (wgen or warden=="learned") else None,
                        warden_label=wgen.label if wgen else None,
                        admin_decider=decider,admin_label=agen.label if agen else None,record=True,
                        policy_label=EVACUATION_LABELS[runner])[1]
    if runner in MODES:
        actor=load_actor(runner,ROOT/(REBALANCED_CHECKPOINT if runner=="a0" else TRAINING/runner/"best.pt"))
        opponent=load52(ROOT/(wgen.checkpoint if wgen else WARDEN)) if mode=="hidden" and (
            wgen or warden=="learned") else None
        return run(rules,seed,runner,actor,admin="static" if agen else admin,
                   warden="learned" if wgen else warden,warden_model=opponent,
                   warden_label=wgen.label if wgen else None,
                   admin_decider=decider,admin_label=agen.label if agen else None,record=True)[1]
    return play(rules,seed,"teacher" if runner=="teacher" else "learned","static" if agen else admin,
                "learned" if wgen else warden,record=True,model=load52(ROOT/path) if runner!="teacher" else None,
                control_label=index["runners"][runner],admin_decider=decider,admin_label=agen.label if agen else None,
                warden_label=wgen.label if wgen else None,
                warden_model=load52(ROOT/(wgen.checkpoint if wgen else WARDEN))
                if mode=="hidden" and (wgen or warden=="learned") else None)[1]


def browser_v5(data):
    from dataclasses import replace
    from .admin31 import read_model
    from .v5_agents import CHECKPOINT, DETECTOR, SABOTAGE, load5
    from .v5_match import V31_CHECKPOINT, play, setup
    index = index_v5()
    mode, size, seed = data.get("mode"), data.get("size"), data.get("seed")
    runner, admin, saboteur = data.get("runner"),data.get("admin"),data.get("saboteur","scripted")
    population,difficulty = data.get("population"),data.get("difficulty")
    if (mode not in ("classic","specialized","hidden") or type(size) is not int or size not in (13,17,25,31)
        or type(population) is not int or population not in (4,5)
        or type(seed) is not int or not 0<=seed<=2147483647
        or type(runner) is not str or runner not in index["runners"]
        or type(admin) is not str or admin not in index_v4()["admins"]
        or type(saboteur) is not str or saboteur not in index["saboteurs"]
        or difficulty not in ("calm","standard","hunt")
        or data.get("schedule","standard") not in ("standard","long")
        or any(type(data.get(key)) is not bool for key in ("gates","food","communication","capabilities"))):
        raise ValueError("Invalid V5 matchup. Choose an available checkpoint and a compatible population.")
    rules = setup(size,mode,population,difficulty,gates=data["gates"],food=data["food"],
                  communication=data["communication"],capabilities=data["capabilities"])
    if data.get("schedule")=="long":
        rules = replace(rules,ticks=84,daylight=60)
    return play(rules,seed,runner,admin,saboteur,
                "learned" if index["learned_detector"] else "heuristic",
                model=load5(ROOT/CHECKPOINT) if runner=="learned" else None,
                sab_model=load5(ROOT/SABOTAGE) if mode=="hidden" and saboteur=="learned" else None,
                detector=load5(ROOT/DETECTOR,detector=True) if index["learned_detector"] else None,
                admin_model=read_model(ROOT/V31_CHECKPOINT) if admin=="transferred" else None,
                record=True)[1]


class Handler(SimpleHTTPRequestHandler):
    match_slot = BoundedSemaphore(1)

    def send_json(self,value,status=200):
        payload = json.dumps(value,separators=(",",":")).encode()
        self.send_response(status)
        self.send_header("Content-Type","application/json")
        self.send_header("Cache-Control","no-store")
        self.send_header("Content-Length",str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        path = urlsplit(self.path).path
        if path=="/api/artifacts":
            self.send_json(index_artifacts())
        elif path=="/api/v4":
            self.send_json(index_v4())
        elif path=="/api/v5":
            self.send_json(index_v5())
        elif path=="/api/v52":
            self.send_json(index_v52())
        elif path=="/":
            self.path = "/workbench/index.html"
            super().do_GET()
        else:
            super().do_GET()

    def do_POST(self):
        path = urlsplit(self.path).path
        if path not in ("/api/v4/matches","/api/v5/matches","/api/v52/matches"):
            self.send_json({"error":"Unknown endpoint"},404)
            return
        host = self.headers.get("Host","")
        origin = self.headers.get("Origin")
        if origin is not None and origin!=f"http://{host}":
            self.send_json({"error":"Open the Arena on the same local server"},403)
            return
        if not self.match_slot.acquire(blocking=False):
            self.send_json({"error":"The simulator is already running a match"},409)
            return
        try:
            from dataclasses import replace
            from .v4 import settings
            from .v4_agents import load_v4
            from .v4_match import CHECKPOINTS, V31_CHECKPOINT, run
            length = int(self.headers.get("Content-Length","0"))
            if not 1<=length<=4096:
                raise ValueError("Invalid match request length")
            data = json.loads(self.rfile.read(length))
            if not isinstance(data,dict):
                raise ValueError("Expected a match configuration")
            if path=="/api/v5/matches":
                self.send_json(browser_v5(data),201)
                return
            if path=="/api/v52/matches":
                self.send_json(browser_v52(data),201)
                return
            size,seed = data.get("size"),data.get("seed")
            runner,admin = data.get("runner"),data.get("admin")
            difficulty = data.get("difficulty")
            gate,food = data.get("gates"),data.get("food")
            schedule = data.get("schedule","standard")
            index = index_v4()
            if (type(size) is not int or size not in (17,25,31) or type(seed) is not int
                or not 0<=seed<=2147483647 or type(runner) is not str or runner not in index["runners"]
                or type(admin) is not str or admin not in index["admins"]
                or difficulty not in ("calm","standard","hunt") or schedule not in ("standard","long")
                or type(gate) is not bool or type(food) is not bool):
                raise ValueError("Invalid match options")
            model = load_v4(ROOT/CHECKPOINTS[runner]) if runner in CHECKPOINTS else None
            admin_model = None
            if admin=="transferred":
                from .admin31 import read_model
                admin_model = read_model(ROOT/V31_CHECKPOINT)
            rules = replace(settings(size,difficulty,food),gates=gate)
            if schedule=="long":
                rules = replace(rules,ticks=84,daylight=60)
            _, replay, _ = run(rules,seed,runner,admin,record=True,model=model,admin_model=admin_model)
            self.send_json(replay,201)
        except (ValueError,TypeError,UnicodeError) as exc:
            self.send_json({"error":str(exc)},400)
        except (OSError,RuntimeError):
            self.send_json({"error":"A recording or checkpoint could not be read"},500)
        finally:
            self.match_slot.release()


def main():
    args = parser().parse_args()
    if args.command=="verify-replay":
        verify_replay(json.loads(Path(args.path).read_text(encoding="utf8")))
        print("Replay verified")
        return
    if args.command=="workbench":
        torch.set_num_threads(1)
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
