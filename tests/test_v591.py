import pytest

from maze.v4_layout import flood, neighbors
from maze.v5_world import Action
from maze.v52_match import verify52
from maze.v55 import actor_for
from maze.v59_world import loyal_reward, reward_snapshot
from maze.v591 import Session591, match
from maze.v591_actor import EXTRAS, WIDTH, FactorPolicy, distribution
from maze.v591_train import job_at
from maze.v591_world import make_world, setup591
from maze.world import MOVES


def step(w,i=0,action=Action()):
    batch=[Action() for _ in w.positions]
    batch[i]=action
    w.step5(batch)


def pantry_goal(w):
    distance=flood(w.board,w.store,w.edge)
    return max(range(len(w.positions)),key=lambda i:distance[w.positions[i]]),distance


def toward(w,i,distance):
    p=w.positions[i]
    q=next(q for q in neighbors(p) if w.edge(p,q) and distance[q]<distance[p])
    return MOVES.index(tuple(b-a for a,b in zip(p,q)))


def test_starving_actor_can_slowly_reach_food():
    w=make_world(setup591(size=17,initial_satiety=0),391)
    i,distance=pantry_goal(w)
    initial=distance[w.positions[i]]
    for t in range(2*initial+1):
        if w.positions[i]==w.store:
            break
        before=w.positions[i]
        step(w,i,Action(move=toward(w,i,distance)))
        assert (w.positions[i]!=before)==(t%2==0)
    assert w.positions[i]==w.store
    eat=w.tools(i).index(("eat_store",None))
    step(w,i,Action(tool=eat))
    assert w.satiety[i]>40 and not w.starved[i] and not w.exhausted[i]
    assert w.energy==[100.]*len(w.positions)
    assert w.metrics["hunger_recoveries"]==1


def test_frozen_starvation_control_cannot_move():
    w=make_world(setup591(initial_satiety=0,starvation_stride=0),390)
    i,paths=pantry_goal(w)
    p=w.positions[i]
    step(w,i,Action(move=toward(w,i,paths)))
    assert w.positions[i]==p


def test_severe_hunger_disables_strenuous_actions_and_sprint():
    w=make_world(setup591(initial_satiety=12),391)
    sprinter=w.capabilities.index("sprinter")
    assert not w.local[sprinter]["sprint"]
    assert not any(t in ("hold","climb","tend","plant","harvest","sleep") for i in range(5) for t,_ in w.tools(i))
    for _ in range(2):
        step(w)
    p=w.positions[sprinter]
    move=next(j for j,d in enumerate(MOVES[1:],1) if w.edge(p,tuple(a+b for a,b in zip(p,d))))
    step(w,sprinter,Action(move=move,boost=move))
    assert len(w.walks[sprinter])==1


def test_health_rest_has_no_energy_dependency():
    w=make_world(setup591(),391)
    i=0
    w.health[i]-=1
    w.energy[i]=0
    t=w.tools(i).index(("rest",None))
    step(w,i,Action(tool=t))
    for _ in range(15):
        step(w)
    assert w.health[i]==w.max_health[i]
    assert w.energy[i]==0 and not w.exhausted[i]


def test_recording_does_not_change_physical_outcome_or_observations():
    worlds=[make_world(setup591(discovery_log=record),391) for record in (False,True)]
    for _ in range(12):
        for w in worlds:
            step(w)
        assert worlds[0].local==worlds[1].local
        assert worlds[0].snapshot()==worlds[1].snapshot()
        assert worlds[0].events==worlds[1].events


def test_actor_joint_logp_reconstructs_and_is_energy_independent():
    rules=setup591()
    policy=FactorPolicy(actor_for()).eval()
    s=Session591(rules,391,"born-learned",model=policy,interval=5,training=True)
    w=s.world
    a,_=s.actions(policy,None,"learned","scripted",None,"none")
    for i,m in enumerate(s.minds):
        assert len({h.kind for h in m.trace591})==len(m.trace591)
        expected=0.
        for h in m.trace591:
            assert h.context[21+len(h.context[21:-8])-7]==0
            scores=distribution(policy,h.kind,h.rows,h.context,h.partners,h.team,.55)
            expected+=scores[h.chosen]
            assert h.chosen<len(h.rows)
        assert expected==pytest.approx(sum(h.logp for h in m.trace591))
        assert a[i].tool<len(w.tools(i))
        assert a[i].speak<len(w.dialogue.offers(w,i))


def test_speech_and_tools_do_not_clear_an_active_commitment():
    policy=FactorPolicy(actor_for()).eval()
    s=Session591(setup591(),391,"born-learned",model=policy)
    actions,_=s.actions(policy,None,"learned","scripted",None,"none")
    w=s.world
    index=next(i for i,m in enumerate(s.minds) if m.last_goal.route)
    m=s.minds[index]
    token=m.commitment
    w.step5([Action() for _ in actions])
    s.actions(policy,None,"learned","scripted",None,"none")
    assert m.commitment==token
    assert all(h.kind not in ("goal","commitment") for h in m.trace591)


def test_board_affordance_reaches_the_learned_tool_head():
    model=FactorPolicy(actor_for()).eval()
    s=Session591(setup591(),391,"born-learned",model=model)
    w=s.world
    w.positions[0]=w.board_cell
    w.dialogue.notice(0,"EXIT_FOUND",w.layout.exit,w.tick)
    w.local=w.scan()
    s.actions(model,None,"learned","scripted",None,"none")
    head=next(h for h in s.minds[0].trace591 if h.kind=="tool")
    idx=w.tools(0).index(("board_write","EXIT_FOUND"))
    assert head.rows[idx,WIDTH-20+EXTRAS.index("board_write")]==1.
    assert ("board_write","EXIT_FOUND") not in w.tools(1)


def test_reconstruct_legal_actions_and_new_evidence():
    rules=setup591(ticks=12,daylight=8,days=1,discovery_log=True)
    _,data=match(391,rules,"born-learned",record=True,model=FactorPolicy(actor_for()))
    assert data["schema"]==591
    assert verify52(data)
    assert any(frame["options"][0]["heads"] for frame in data["expedition"]["records"] if frame["options"][0])


def test_no_reward_for_energy_satiety_or_carrying_food():
    w=make_world(setup591(mode="hidden"),391)
    before=reward_snapshot(w)
    w.energy[0]=0
    w.satiety[0]=5
    w.rations[0]=1
    w.escaped[w.saboteur]=True
    _,parts=loyal_reward(w,before)
    assert parts["escape"]==parts["death"]==parts["unlock"]==parts["team"]==0


def test_curriculum_stratified():
    assert {job_at(591,i,"a")[1:] for i in range(4)}=={
        (17,"navigation"),(17,"farming"),(25,"navigation"),(25,"farming")}
