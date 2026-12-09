"""Full-episode recurrent PPO with truncated backpropagation and sparse Administrator GAE."""
from dataclasses import asdict, dataclass
from pathlib import Path
import hashlib
import json
import os
import platform
import time

import numpy as np
import torch
from torch.distributions import Categorical

from .baselines import reference, scripted_admin
from .evaluate import evaluate, write_json
from .policies import Runner, Administrator, sample, tensors
from .world import Rules, World


@dataclass(frozen=True)
class Training:
    mode: str = "runner"
    stage: int = 1
    width: int = 64
    envs: int = 8
    sequence: int = 32
    epochs: int = 4
    minibatch: int = 24
    learning_rate: float = .0003
    clip: float = .2
    gae: float = .95
    entropy: float = .01
    value_weight: float = .5
    max_grad: float = .5
    admin_gamma: float = .99
    opponent: str = "static"
    segment_updates: int = 4
    historical: float = .25
    scripted: float = .15
    keep: int = 8
    gate_episodes: int = 16
    gate_escape: float = .65
    target_kl: float = 0.


def gae(reward, value, gamma, lam, terminal=None, bootstrap=0.):
    advantage = np.zeros_like(value,dtype=np.float32)
    following = np.zeros_like(value[0],dtype=np.float32)
    for i in range(len(value)-1,-1,-1):
        continuation = 1-float(terminal[i]) if terminal is not None else float(i+1<len(value))
        next_value = value[i+1] if i+1<len(value) else bootstrap
        delta = reward[i] + gamma*next_value*continuation-value[i]
        following = delta + gamma*lam*following*continuation
        advantage[i] = following
    return advantage, advantage+value


def source_digest():
    return hashlib.sha256(b"".join(p.read_bytes() for p in sorted(Path(__file__).parent.glob("*.py")))).hexdigest()


def source_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this PyTorch installation")
    return name


def load_policy(path, faction, device):
    state = torch.load(path,map_location="cpu",weights_only=True)
    model = (Runner if faction=="runner" else Administrator)(state["training"]["width"])
    model.load_state_dict(state[faction])
    return model.to(device).eval()


def hardware(device, runner, admin):
    cpu = os.environ.get("PROCESSOR_IDENTIFIER",platform.processor())
    ram = None
    rss = None
    try:
        import psutil
        ram = psutil.virtual_memory().total
        rss = psutil.Process().memory_info().rss
    except ImportError:
        pass
    return dict(os=platform.platform(), cpu=cpu, logical_cpus=os.cpu_count(), ram_bytes=ram,
                rss_bytes=rss, torch=str(torch.__version__), device=device, threads=torch.get_num_threads(),
                cuda_available=torch.cuda.is_available(),
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                peak_cuda_bytes=torch.cuda.max_memory_allocated() if device=="cuda" else None,
                parameters={"runner":sum(p.numel() for p in runner.parameters()),
                            "admin":sum(p.numel() for p in admin.parameters())})


@torch.no_grad()
def collect(rules, config, seeds, runner, admin, faction, device, rng):
    worlds = [World(rules,s) for s in seeds]
    n = rules.runners
    hidden = torch.zeros((1,len(seeds)*n,runner.width),device=device) if isinstance(runner,Runner) else None
    runner_data = [[] for _ in seeds]
    admin_data = [[] for _ in seeds]
    admin_decisions = 0
    env_steps = agent_steps = 0
    while True:
        ids = [i for i,w in enumerate(worlds) if not w.done]
        if not ids:
            break
        pending = [i for i in ids if worlds[i].needs_admin]
        admin_decisions += len(pending)
        if pending and isinstance(admin,Administrator):
            inputs = [worlds[i].global_observation() for i in pending]
            obs = tensors([np.stack(column) for column in zip(*inputs)],device)
            logits,values = admin(*obs)
            distribution,actions = sample(logits)
            logp = distribution.log_prob(actions).tolist()
            for j,(i,action,value) in enumerate(zip(pending,actions.tolist(),values.tolist())):
                cost = worlds[i].administer(action)
                if faction=="admin":
                    admin_data[i].append([*inputs[j],action,logp[j],value,cost])
        elif pending:
            for i in pending:
                if admin is not None:
                    worlds[i].administer(scripted_admin(worlds[i],admin,rng))
        if isinstance(runner,Runner):
            observations = [worlds[i].local() for i in ids]
            board,scalar = tensors([np.concatenate(column) for column in zip(*observations)],device)
            index = [i*n+j for i in ids for j in range(n)]
            starts = hidden[:,index]
            logits,signals,values,next_hidden = runner(board[:,None],scalar[:,None],starts)
            hidden[:,index] = next_hidden
            dist,moves = sample(logits[:,0])
            signal_dist,signal = sample(signals[:,0])
            logp = dist.log_prob(moves)
            if rules.communication:
                logp += signal_dist.log_prob(signal)
            moves, signal = moves.cpu().numpy().reshape(-1,n),signal.cpu().numpy().reshape(-1,n)
            values,logp = (x[:,0].cpu().numpy().reshape(-1,n) if x.ndim==2 else
                           x.cpu().numpy().reshape(-1,n) for x in (values,logp))
            starts = starts[0].cpu().numpy().reshape(len(ids),n,-1)
        for j,i in enumerate(ids):
            world = worlds[i]
            active = np.array([world.active(i) for i in range(n)],dtype=bool)
            env_steps += 1
            agent_steps += int(active.sum())
            movement = moves[j] if isinstance(runner,Runner) else reference(world)
            message = signal[j] if isinstance(runner,Runner) else None
            reward,admin_reward = world.step(movement,message)
            if faction=="runner":
                runner_data[i].append((*observations[j],starts[j],movement,signal[j],
                                       logp[j],values[j],active,reward))
            else:
                admin_data[i][-1][-1] += admin_reward
    report = dict(env_steps=env_steps,agent_transitions=agent_steps,admin_decisions=admin_decisions,
                  episodes=len(worlds), escape_rate=sum(w.won for w in worlds)/len(worlds),
                  team_return=np.mean([w.team_return for w in worlds]).item(),
                  admin_return=np.mean([w.admin_return for w in worlds]).item())
    report["reward_components"] = {key:float(np.mean([w.reward_components.get(key,0.) for w in worlds]))
                                   for key in ("terminal","potential","damage","shelter")}
    return (runner_data if faction=="runner" else admin_data),report


def runner_batches(episodes, rules, cfg):
    chunks = []
    for trajectory in episodes:
        board,scalar,hidden,move,signal,logs,values,active,rewards = map(np.stack,zip(*trajectory))
        advantages,returns = gae(rewards[:,None],values,rules.gamma,cfg.gae)
        for i in range(rules.runners):
            for start in range(0,len(board),cfg.sequence):
                end = min(len(board),start+cfg.sequence)
                sl = slice(start,end)
                if not active[sl,i].any():
                    continue
                data = [a[sl,i] for a in (board,scalar,move,signal,logs,advantages,returns,active)]
                chunks.append([np.pad(a,[(0,cfg.sequence-len(a))]+[(0,0)]*(a.ndim-1))
                               for a in data]+[hidden[start,i]])
    return list(map(np.stack,zip(*chunks)))


def admin_batches(episodes,cfg):
    rows = []
    for trajectory in episodes:
        *_,values,reward = map(np.stack,zip(*trajectory))
        advantage,returns = gae(reward,values,cfg.admin_gamma,cfg.gae)
        rows.extend([*row[:5],a,r] for row,a,r in zip(trajectory,advantage,returns))
    return list(map(np.stack,zip(*rows)))


def optimize(episodes, rules, cfg, model, optimizer, faction, device, rng):
    runner = faction=="runner"
    data = runner_batches(episodes,rules,cfg) if runner else admin_batches(episodes,cfg)
    adv_index = 5
    valid = data[7] if runner else np.ones_like(data[adv_index],dtype=bool)
    adv = data[adv_index][valid]
    data[adv_index] = (data[adv_index]-adv.mean())/(adv.std()+1e-8)
    stats = []
    for _ in range(cfg.epochs):
        ordering = rng.permutation(len(data[0]))
        for offset in range(0,len(ordering),cfg.minibatch):
            batch = tensors([d[ordering[offset:offset+cfg.minibatch]] for d in data],device)
            if runner:
                board,scalar,move,signal,old,adv,returns,valid,hidden = batch
                logits,signal_logits,value,_ = model(board,scalar,hidden[None].contiguous())
                dist = Categorical(logits=logits)
                logp,entropy = dist.log_prob(move),dist.entropy()
                if rules.communication:
                    dist = Categorical(logits=signal_logits)
                    logp,entropy = logp+dist.log_prob(signal),entropy+dist.entropy()
                old,adv,returns,value,logp,entropy = (x[valid] for x in (old,adv,returns,value,logp,entropy))
            else:
                board,features,mask,action,old,adv,returns = batch
                logits,value = model(board,features,mask)
                dist = Categorical(logits=logits)
                logp,entropy = dist.log_prob(action),dist.entropy()
            change = logp-old
            ratio = change.exp()
            approx_kl = ((ratio-1)-change).mean()
            if stats and cfg.target_kl and approx_kl.detach().item()>cfg.target_kl:
                return summarize_updates(stats, stopped=True),len(stats)
            loss = -torch.minimum(ratio*adv,ratio.clamp(1-cfg.clip,1+cfg.clip)*adv).mean()
            value_loss = (returns-value).square().mean()
            entropy = entropy.mean()
            optimizer.zero_grad(set_to_none=True)
            (loss+cfg.value_weight*value_loss-cfg.entropy*entropy).backward()
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(),cfg.max_grad)
            optimizer.step()
            with torch.no_grad():
                explained = (1-(returns-value).var(unbiased=False)/returns.var(unbiased=False)
                             if returns.var(unbiased=False)>1e-8 else torch.zeros((),device=device))
                stats.append([x.item() for x in (loss,value_loss,entropy,((ratio-1)-change).mean(),
                                  ((ratio-1).abs()>cfg.clip).float().mean(),grad,explained)])
    return summarize_updates(stats),len(stats)


def summarize_updates(stats,stopped=False):
    return dict(zip(("policy_loss","value_loss","entropy","approx_kl","clip_fraction","grad_norm",
                     "explained_variance"), np.mean(stats,axis=0).tolist()),kl_stopped=stopped)


def train(rules,cfg,output,*,seed,device,steps,seconds,threads,resume=None,runner_path=None,admin_path=None):
    if not 0 <= seed < 10000 or steps < 1 or seconds <= 0 or threads < 1:
        raise ValueError("Invalid seed, step, time, or thread budget")
    if cfg.mode not in {"runner","admin","selfplay"} or min(cfg.envs,cfg.sequence,cfg.epochs,cfg.minibatch,
                                                          cfg.segment_updates,cfg.keep,cfg.gate_episodes)<1:
        raise ValueError("Invalid training configuration")
    if min(cfg.historical,cfg.scripted)<0 or cfg.historical+cfg.scripted>1:
        raise ValueError("Invalid opponent sampling probabilities")
    device = source_device(device)
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    output = Path(output)
    output.mkdir(parents=True,exist_ok=True)
    if (output/"metrics.jsonl").exists() and not resume:
        raise FileExistsError("Run exists. Choose a new output or use --resume.")
    runner = load_policy(runner_path,"runner",device) if runner_path else Runner(cfg.width).to(device)
    admin = load_policy(admin_path,"admin",device) if admin_path else Administrator(cfg.width).to(device)
    if runner.width!=cfg.width or admin.spatial[-2].out_features!=cfg.width:
        raise ValueError("Checkpoint width must match the training configuration")
    optimizer = {name:torch.optim.Adam(model.parameters(),lr=cfg.learning_rate)
                 for name,model in (("runner",runner),("admin",admin))}
    counters = dict(env_steps=0,agent_transitions=0,admin_decisions=0,episodes=0,updates=0,optimizer_steps=0)
    history = []
    revision = source_digest()
    if resume:
        state = torch.load(resume,map_location="cpu",weights_only=True)
        if Rules(**state["rules"])!=rules or Training(**state["training"])!=cfg or state["seed"]!=seed:
            raise ValueError("Resume requires the checkpoint configuration and seed")
        for name, model in (("runner",runner),("admin",admin)):
            model.load_state_dict(state[name])
            optimizer[name].load_state_dict(state["optimizers"][name])
        runner_path = state.get("runner_initial", runner_path)
        admin_path = state.get("admin_initial", admin_path)
        counters.update(state["counters"])
        history = [str(p) for p in state["history"] if Path(p).is_file()]
        rng.bit_generator.state = state["numpy_rng"]
        torch.set_rng_state(state["torch_rng"])
        if device=="cuda" and state["cuda_rng"]:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        metrics_file = output/"metrics.jsonl"
        if metrics_file.is_file():
            rows = [json.loads(line) for line in metrics_file.read_text(encoding="utf8").splitlines()]
            if rows and rows[-1]["updates"] > counters["updates"]:
                raise ValueError("Output already has later updates. Resume into a new directory.")
    metadata = dict(schema=1, id=output.name, seed=seed, rules=asdict(rules), training=asdict(cfg),
                    source_sha256=revision, device=device, hardware=hardware(device,runner,admin),
                    runner_initial=runner_path, admin_initial=admin_path, status="running")
    write_json(output/"run.json",metadata)
    start = time.perf_counter()
    first_step = counters["env_steps"]
    checkpoint = None
    try:
        while counters["env_steps"] < steps and time.perf_counter()-start < seconds:
            began = time.perf_counter()
            segment = counters["updates"]//cfg.segment_updates
            faction = cfg.mode if cfg.mode!="selfplay" else ("runner" if segment%2==0 else "admin")
            train_model = runner if faction=="runner" else admin
            r,rival = runner,admin
            opponent = "latest"
            if cfg.mode=="runner":
                rival = admin if admin_path else cfg.opponent
                opponent = admin_path or str(rival)
            elif cfg.mode=="admin" and not runner_path:
                r,opponent = "reference","scripted:reference"
            elif cfg.mode=="selfplay":
                roll = rng.random()
                if roll < cfg.scripted:
                    if faction=="runner":
                        rival,opponent = "random","scripted:random"
                    else:
                        r,opponent = "reference","scripted:reference"
                elif roll < cfg.scripted+cfg.historical and history:
                    opponent = history[int(rng.integers(len(history)))]
                    if faction=="runner":
                        rival = load_policy(opponent,"admin",device)
                    else:
                        r = load_policy(opponent,"runner",device)
            count = counters["episodes"]
            if count+cfg.envs >= 100_000_000:
                raise RuntimeError("Training seed range exhausted")
            seeds = [((seed*1_000_003+count+i)%100_000_000) for i in range(cfg.envs)]
            samples,batch = collect(rules,cfg,seeds,r,rival,faction,device,rng)
            scores,optim_steps = optimize(samples,rules,cfg,train_model,optimizer[faction],faction,device,rng)
            for key in ("env_steps","agent_transitions","admin_decisions","episodes"):
                counters[key] += batch[key]
            counters["updates"] += 1
            counters["optimizer_steps"] += optim_steps
            duration = time.perf_counter()-began
            metric = dict(**scores,**counters, batch=batch,faction=faction, opponent=opponent, generation=segment//2,
                          stage=cfg.stage, elapsed=time.perf_counter()-start, steps_per_second=batch["env_steps"]/duration,
                          transitions_per_second=batch["agent_transitions"]/duration)
            checkpoint = output/f"update-{counters['updates']:06d}.pt"
            retained = history+[str(checkpoint.resolve())]
            if len(retained)>cfg.keep:
                retained = retained[-cfg.keep:]
            payload = dict(schema=1, runner=runner.state_dict(), admin=admin.state_dict(),
                           optimizers={name:opt.state_dict() for name,opt in optimizer.items()},
                           counters=counters.copy(), seed=seed,rules=asdict(rules),training=asdict(cfg),
                           torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if device=="cuda" else [],
                           numpy_rng=rng.bit_generator.state, history=retained,
                           runner_initial=runner_path,admin_initial=admin_path,
                           generation=segment//2,source_sha256=revision)
            temporary = checkpoint.with_suffix(".tmp")
            torch.save(payload,temporary)
            temporary.replace(checkpoint)
            for old in history:
                path = Path(old)
                if old not in retained and path.parent == output.resolve():
                    path.unlink(missing_ok=True)
            history = retained
            metric["checkpoint"] = checkpoint.name
            with (output/"metrics.jsonl").open("a",encoding="utf8") as stream:
                stream.write(json.dumps(metric,allow_nan=False)+"\n")
            print(json.dumps({"run":output.name, **counters, "faction":faction,
                              "escape":batch["escape_rate"], "sps":round(metric["steps_per_second"])}),flush=True)
    except KeyboardInterrupt:
        metadata["interrupted"] = True
    except Exception:
        metadata["status"] = "error"
        raise
    finally:
        metadata.update(counters=counters, hardware=hardware(device,runner,admin),
                        elapsed=time.perf_counter()-start, latest=checkpoint.name if checkpoint else None,
                        environment_steps_this_session=counters["env_steps"]-first_step)
        if metadata["status"]!="error":
            metadata["status"] = "interrupted" if metadata.get("interrupted") else "completed"
        write_json(output/"run.json",metadata)
    if checkpoint and cfg.stage in {1,2,3} and not metadata.get("interrupted"):
        validation = evaluate(rules,runner,"static",episodes=cfg.gate_episodes,split="validation",device=device,
                              labels={"runner":checkpoint.name,"admin":"scripted:static"})
        validation["gate"] = dict(threshold=cfg.gate_escape,
                                  qualified=validation["summary"]["escape_rate"]>=cfg.gate_escape)
        write_json(output/"validation.json",validation)
    return checkpoint

