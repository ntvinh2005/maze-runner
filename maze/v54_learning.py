"""Semi-Markov PPO with tick-level tactical credit and truncated GRU unrolls."""
from collections import defaultdict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .v52 import batch
from .v53_learning import faction_rewards

GAMMA = .997
LAMBDA = .97


def gae(reward, values, gamma=GAMMA, lam=LAMBDA):
    """Complete episodes only. The value after termination is zero."""
    out = np.empty(len(reward), dtype=np.float32)
    carry = 0.
    for t in range(len(reward)-1, -1, -1):
        carry = reward[t] + gamma*values[t+1] - values[t] + gamma*lam*carry
        out[t] = carry
    return out


def option_advantages(reward, values, decisions, gamma=GAMMA, lam=LAMBDA):
    out = {}
    carry = 0.
    for (start, stop) in reversed(list(zip(decisions, [*decisions[1:], len(reward)]))):
        duration = stop-start
        subtotal = np.dot(reward[start:stop], np.power(gamma, np.arange(duration)))
        delta = subtotal + gamma**duration*values[stop] - values[start]
        carry = delta + (gamma*lam)**duration*carry
        out[start] = float(carry)
    return out


def terminal_warden(row, population=5):
    """Every death outcome ranks below every zero-death outcome."""
    deaths = population-row["survived"]
    if deaths:
        return -2.-deaths/population
    if row["saboteur_win"] and not row["escaped"] and not row["exposed"]:
        return 1.
    return -.65*row["escaped"]/population-.35*bool(row["exposed"])


def sequences(episodes, critic, rng, *, span=12, cap=1600, rewarder=None):
    chunks = []
    for episode in episodes:
        row,events,central,samples,population=episode[:5]
        rewards = (rewarder(row,events,population) if rewarder else faction_rewards(row,events,population,"loyal"))
        with torch.no_grad():
            before = critic(torch.from_numpy(central)).squeeze(-1).numpy()
            bootstrap=float(critic(torch.from_numpy(episode[5])).item()) if len(episode)>5 and episode[5] is not None else 0.
        values = np.r_[before, bootstrap]
        tactical = gae(rewards, values)
        actors = defaultdict(list)
        for tick, agent, sample in samples:
            actors[agent].append((tick, sample))
        for trajectory in actors.values():
            starts = [tick for tick, sample in trajectory if sample[1]]
            options = option_advantages(rewards, values, starts)
            path = [(sample, central[tick], tactical[tick], options.get(tick, 0.), tactical[tick]+values[tick])
                    for tick,sample in trajectory]
            chunks.extend(path[k:k+span] for k in range(0,len(path),span))
    indices = rng.permutation(len(chunks))
    chosen = []
    n = 0
    for j in indices:
        chosen.append(chunks[j])
        n += len(chunks[j])
        if n >= cap:
            break
    return chosen


def head_inputs(model, chunks):
    flat = [row for chunk in chunks for row in chunk]
    entries = [row[0][0] for row in flat]
    (goals, state, extra, options, gm, om), split, speech = batch(entries)
    hidden = None
    if model.recurrent:
        previous = torch.from_numpy(np.stack([chunk[0][0][4] for chunk in chunks]))
        offsets = np.cumsum([0]+[len(c) for c in chunks[:-1]])
        steps = []
        order = []
        for tick in range(max(map(len,chunks))):
            active = [i for i,c in enumerate(chunks) if tick<len(c)]
            indexes = offsets[active]+tick
            previous_active = model.advance(state[indexes], extra[indexes], previous[active])
            previous = previous.index_copy(0,torch.tensor(active),previous_active)
            steps.append(previous_active)
            order.extend(indexes)
        hidden = torch.cat(steps)[np.argsort(order)]
    gl, _ = model.strategic_logits(goals, state, extra, gm, hidden)
    ol = model.options(options, state, extra, om)
    logits = (gl, ol.masked_fill(~speech,-torch.inf), ol.masked_fill(speech,-torch.inf))
    labels = (torch.tensor([e[8] for e in entries]), torch.tensor([e[9] for e in entries]),
              split+torch.tensor([e[10] for e in entries]))
    masks = (gm, om & speech, om & ~speech)
    return logits, labels, masks, flat, (goals,state,extra,options)


def divergence(logits, reference, mask):
    estimated = logits.masked_fill(~mask,-1e9).log_softmax(-1)
    wanted = reference.masked_fill(~mask,-1e9).log_softmax(-1)
    return (wanted.exp()*(wanted-estimated)).sum(-1)


def optimize(model, critic, anchor, optimizer, episodes, rng, *, clip=.12, strength=.18, epochs=2, cap=1600,
             rewarder=None):
    chunks = sequences(episodes, critic, rng, cap=cap,rewarder=rewarder)
    flat = [row for chunk in chunks for row in chunk]
    strategic = np.array([row[3] for row in flat if row[0][1]] or [0.])
    tactical = np.array([row[2] for row in flat])
    logs = []
    for _ in range(epochs):
        for start in range(0,len(chunks),14):
            selected = chunks[start:start+14]
            logits, labels, masks, flat, inputs = head_inputs(model,selected)
            samples = [r[0] for r in flat]
            allowed = torch.tensor([r[1] for r in samples])
            learn_tool = torch.tensor([r[0][11] for r in samples])
            dist = [torch.distributions.Categorical(logits=head) for head in logits]
            pg, ps, pt = [d.log_prob(label) for d,label in zip(dist,labels)]
            log_goal = pg[allowed]-torch.tensor([r[2] for r in samples])[allowed]
            log_tactical = ps+torch.where(learn_tool,pt,0.)-torch.tensor([r[3] for r in samples])
            gs = torch.tensor([(r[3]-strategic.mean())/max(strategic.std(),1e-5) for r in flat],
                              dtype=torch.float32)[allowed]
            ts = torch.tensor([(r[2]-tactical.mean())/max(tactical.std(),1e-5) for r in flat],dtype=torch.float32)
            lr = torch.cat((log_goal,log_tactical))
            ratio = lr.exp()
            approx_kl = float((ratio-1-lr).mean().detach())
            if approx_kl>.025 and logs:
                return reductions(logs,True,len(chunks))
            adv = torch.cat((gs,ts))
            surrogate = torch.minimum(ratio*adv,ratio.clamp(1-clip,1+clip)*adv)
            # Weight both levels equally, without giving committed ticks an invented goal ratio.
            ng = len(gs)
            actor = -surrogate[ng:].mean()
            if ng:
                actor = .5*(actor-surrogate[:ng].mean())
            g,s,x,o = inputs
            with torch.no_grad():
                old_logits,_ = anchor.goals(g,s,x,masks[0])
                old_options = anchor.options(o,s,x,masks[1] | masks[2])
            anchor_loss = divergence(logits[1],old_options,masks[1]).mean()
            anchor_loss += torch.where(learn_tool,divergence(logits[2],old_options,masks[2]),0.).mean()
            if ng:
                anchor_loss += divergence(logits[0],old_logits,masks[0])[allowed].mean()
            value = critic(torch.from_numpy(np.stack([r[1] for r in flat]))).squeeze(-1)
            fit = F.smooth_l1_loss(value,torch.tensor([r[4] for r in flat],dtype=torch.float32))
            entropy = (dist[1].entropy()+torch.where(learn_tool,dist[2].entropy(),0.)).mean()
            if ng:
                entropy += dist[0].entropy()[allowed].mean()
            loss = actor + .5*fit + strength*anchor_loss - .001*entropy
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite strategic PPO objective")
            optimizer.zero_grad()
            loss.backward()
            norm = nn.utils.clip_grad_norm_(model.parameters(),.65,error_if_nonfinite=True)
            nn.utils.clip_grad_norm_(critic.parameters(),.65,error_if_nonfinite=True)
            optimizer.step()
            logs.append((float(actor.detach()),float(fit.detach()),approx_kl,float(anchor_loss.detach()),
                         float(norm),ng,len(flat)))
    return reductions(logs,False,len(chunks))


def reductions(logs, stopped, chunks):
    names = ("actor","critic","kl","anchor_kl","gradient_norm")
    return dict(zip(names,np.mean(logs,axis=0)[:len(names)].tolist()), updates=len(logs), early_stop=stopped,
                sequences=chunks, goal_samples=sum(r[-2] for r in logs), tactical_samples=sum(r[-1] for r in logs))
