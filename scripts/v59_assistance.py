"""Controlled one-tick versus sustained food-delivery intervention on cloned worlds."""
from copy import deepcopy
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from maze.v4_layout import flood, neighbors
from maze.v4_match import save
from maze.v4_world import manhattan
from maze.v5_world import Action
from maze.v59_world import loyal_reward, make_world, reward_snapshot, setup59
from maze.world import MOVES


def step(world,*choices):
    actions=[Action() for _ in world.positions]
    for i,a in choices:
        actions[i]=a
    previous=reward_snapshot(world)
    world.step5(actions)
    return loyal_reward(world,previous)[0]


def move_toward(world,i,target):
    here=world.positions[i]
    cost=flood(world.board,target,world.edge)
    next_cell=next(p for p in neighbors(here) if world.edge(here,p) and cost[p]<cost[here])
    return Action(move=MOVES.index(tuple(b-a for a,b in zip(here,next_cell))))


def fixture(seed):
    world=make_world(setup59(size=17),seed)
    donor,recipient=0,1
    # Start at the normal spawn and physically obtain the single ration.
    while world.positions[donor]!=world.store:
        step(world,(donor,move_toward(world,donor,world.store)))
    step(world,(donor,Action(tool=world.tools(donor).index(("pack",None)))))
    meeting=next(p for p,d in flood(world.board,world.store,world.edge).items()
                 if d==3 and manhattan(p,world.store)>1)
    while world.positions[recipient]!=meeting:
        step(world,(recipient,move_toward(world,recipient,meeting)))
    # Explicit low-need intervention models the rare starting opportunity.
    world.satiety[recipient]=0.
    world.starved[recipient]=True
    world.local=world.scan()
    speech=next((j for j,m in enumerate(world.dialogue.offers(world,recipient))
                 if m.kind=="FOOD_REQUEST"),None)
    if speech is not None:
        step(world,(recipient,Action(speak=speech)))
    return world,donor,recipient


def branch(source,donor,recipient,variant):
    world=deepcopy(source)
    since=len(world.events)
    clock=world.tick
    total=0.
    for tick in range(8):
        d=Action()
        r=Action()
        if variant=="sustained" or variant=="one_tick" and tick==0:
            inventory=world.tools(donor)
            if ("give_food",recipient) in inventory:
                d=Action(tool=inventory.index(("give_food",recipient)))
            elif world.rations[donor] and manhattan(world.positions[donor],world.positions[recipient])>1:
                d=move_toward(world,donor,world.positions[recipient])
        inventory=world.tools(recipient)
        if world.rations[recipient] and ("eat_ration",None) in inventory:
            r=Action(tool=inventory.index(("eat_ration",None)))
        elif not world.starved[recipient] and world.positions[recipient]!=world.store:
            r=move_toward(world,recipient,world.store)
        total+=step(world,(donor,d),(recipient,r))
    events=world.events[since:]
    return dict(variant=variant,start=clock,transfers=sum(e["kind"]=="give_food" for e in events),
                recovery=sum(e["kind"]=="recovered" and e.get("runner")==recipient for e in events),
                recipient_distance=world.distance[recipient]-source.distance[recipient],reward=total,
                ending_satiety=world.satiety[recipient],events=events)


def main():
    rows=[]
    for seed in range(6539100,6539108):
        state,donor,recipient=fixture(seed)
        rows.append(dict(seed=seed,branches=[branch(state,donor,recipient,tag)
                    for tag in ("independent","one_tick","sustained")]))
    save(Path("artifacts/v59/controlled-assistance.json"),
         dict(label="scripted fixture, low satiety intervention, legal pack and movement",
              rows=rows))
    print([(v,sum(r["branches"][i]["transfers"] for r in rows)) for i,v in
           enumerate(("independent","one_tick","sustained"))],flush=True)


if __name__=="__main__":
    main()
