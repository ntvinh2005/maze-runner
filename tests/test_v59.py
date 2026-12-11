import pytest
import torch

from maze.v4_layout import flood
from maze.world import MOVES
from maze.v5_world import Action
from maze.v52_match import verify52
from maze.v56_navigation import Schedule
from maze.v59 import Session59, match
from maze.v59_actor import Actor59, FEATURES, PEER_WIDTH
from maze.v59_train import duration_advantage, returns, seed_job
from maze.v59_world import CALENDAR, loyal_reward, make_world, reward_snapshot, setup59


def actions(world,i=0,action=Action()):
    batch=[Action() for _ in world.positions]
    batch[i]=action
    return batch


@pytest.mark.parametrize("size",[17,25,31,41,51])
def test_large_expedition(size):
    world=make_world(setup59(size=size),3059+size)
    assert world.board.shape==(size,size)
    assert world.rules.horizon==sum(CALENDAR[size][:2])*CALENDAR[size][2]
    assert len(world.layout.gates)==4
    assert len(flood(world.board,(size//2,)*2))==world.board.sum()
    assert len(set(world.layout.zones[world.board>0]) & set(range(3,11)))==8


def test_energy_idle_walk_sprint_and_rest():
    world=make_world(setup59(size=17),612)
    i=world.capabilities.index("sprinter")
    world.positions[i]=(8,8)
    world.step5(actions(world))
    assert world.energy[i]==pytest.approx(99.94)
    world.step5(actions(world))
    world.step5(actions(world,i,Action(move=1,boost=3)))
    assert [x[0] for x in world.energy_ledger[i]]==["walking","sprinting","passive"]
    assert len(world.walks[i])==2
    assert world.energy[i]==pytest.approx(99.02)
    tool=world.tools(i).index(("rest",None))
    before=world.energy[i]
    world.step5(actions(world,i,Action(tool=tool)))
    assert world.energy_ledger[i]==[["rest",2.1,pytest.approx(100-before)]]
    assert world.energy[i]==100
    assert Schedule.from_rules(world.rules).energy_step==.4


def test_blocked_motion_costs_no_physical_energy():
    world=make_world(setup59(size=17),610)
    p,move=next((p,move) for p in world.known[0] for move in range(1,len(MOVES))
                if not world.edge(p,tuple(a+b for a,b in zip(p,MOVES[move]))))
    i=0
    world.positions[i]=p
    world.step5(actions(world,i,Action(move=move)))
    assert world.energy_ledger[i]==[["passive",-.06,-.06]]


def test_reward_is_one_time_loyal_only():
    world=make_world(setup59(size=51,mode="hidden"),558)
    before=reward_snapshot(world)
    world.health[world.saboteur]=0
    world.energy[world.loyal[0]]=1
    world.satiety[world.loyal[0]]=1
    world.opened=True
    world.escaped[world.loyal[0]]=True
    total,parts=loyal_reward(world,before)
    assert parts=={"escape":2.,"death":0.,"unlock":.5,"team":0.,"time":-.4/world.rules.horizon}
    assert total==pytest.approx(2.5-.4/world.rules.horizon)
    before=reward_snapshot(world)
    for j in world.loyal:world.escaped[j]=True
    assert loyal_reward(world,before)[1]["team"]==10.
    assert loyal_reward(world,reward_snapshot(world))[0]==parts["time"]


def test_private_social_belief_and_late_observation():
    world=make_world(setup59(size=41,mode="hidden",discovery_log=True),395)
    hidden=world.saboteur
    spy=next(i for i in world.loyal if hidden in world.social[i].contacts)
    contact=world.social[spy].contacts[hidden].copy()
    assert "role" not in contact and "satiety" not in contact and "energy" not in contact
    world.positions[hidden]=world.layout.exit
    world.health[hidden]=1
    world.step5(actions(world))
    assert world.social[spy].contacts[hidden]==contact
    assert all("role" not in c for c in world.evidence[spy]["contacts"])
    assert len(dict(world.social[spy].rows(world.tick,world.positions[spy],5))[hidden])==PEER_WIDTH


def test_physical_board_requires_a_read_and_preserves_provenance():
    w=make_world(setup59(size=31,shared_board=True,discovery_log=True),267)
    a,b=0,1
    w.positions[a]=w.board_cell
    w.positions[b]=w.layout.starts[0]
    target=w.layout.exit
    w.dialogue.notice(a,"EXIT_FOUND",target,w.tick)
    publish=w.tools(a).index(("board_write","EXIT_FOUND"))
    w.step5(actions(w,a,Action(tool=publish)))
    assert not w.board_reads[b]
    assert all(report.cell!=target for report in w.local[b]["reports"])
    assert ("board_read",None) not in w.tools(b)
    w.positions[b]=w.board_cell
    read=w.tools(b).index(("board_read",None))
    w.step5(actions(w,b,Action(tool=read)))
    record=next(e for e in w.events if e["kind"]=="board_read")
    assert record["records"][0]["source"]==a and record["records"][0]["observed"]==0
    assert target not in w.known[b]
    offset=tuple(a-b for a,b in zip(target,w.positions[b]))
    assert any(report.cell==offset for report in w.local[b]["reports"])


def test_evidence_replay_and_clamping():
    rules=setup59(size=17,days=1,ticks=12,daylight=8,discovery_log=True)
    _,data=match(622,rules,record=True)
    assert verify52(data)
    start=data["initial"]["energy"]
    for frame,record in zip(data["frames"],data["expedition"]["records"]):
        for i,listing in enumerate(record["energy"]):
            state=frame["state"]["energy"][i]
            assert state-start[i]==pytest.approx(sum(row[2] for row in listing),abs=.011)
        start=frame["state"]["energy"]
    data["expedition"]["records"][0]["reward"]["escape"]=50
    with pytest.raises(ValueError,match="evidence mismatch"):
        verify52(data)


def test_actor_local_rows_and_valid_probability():
    rules=setup59(size=17)
    policy=Actor59()
    session=Session59(rules,61059,"expedition-learned",model=policy,training=True)
    from maze.v55 import actor_for
    batch,_=session.actions(actor_for(),None,"learned","scripted",None,"none")
    for i,m in enumerate(session.minds):
        features,peer,team,index,logp=m.trace59
        assert features.shape[1]==FEATURES and team.shape==(4,PEER_WIDTH)
        p=policy(torch.from_numpy(features),torch.from_numpy(peer),torch.from_numpy(team)).log_softmax(-1)
        assert float(p[index].detach())==pytest.approx(logp)
        assert batch[i].tool<len(session.world.tools(i))
    session.world.step5(batch)


def test_truncation_bootstrap_and_variable_duration():
    rewards=[0.,0.,2.]
    values=[.1,.2,.3,.4]
    val,terminal=returns(rewards,values,True,.999,1)
    _,truncated=returns(rewards,values,False,.999,1)
    assert terminal[-1]==0
    assert truncated[-1]==.4
    assert duration_advantage(rewards,val,terminal,0,3,.999)==pytest.approx(.999**2*2-.1)
    train={seed_job(59,i,"train")[0] for i in range(10)}
    assert train.isdisjoint(seed_job(59,i,"test")[0] for i in range(10))
