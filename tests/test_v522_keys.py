import json

from maze.v5_world import Action
from maze.v52_match import Session52, play, setup as rules_for, verify52
from maze.v522_keys import KEY_REPORTS


def world():
    return Session52(rules_for(17,"farming","hidden",access_keys=2,days=1),5760207).world


def step(w, i, kind, target=None, speak=0):
    batch=[Action() for _ in w.positions]
    batch[i]=Action(tool=w.tools(i).index((kind,target)),speak=speak)
    w.step5(batch)


def gather(w, carrier):
    key=w.keys[0]
    w.positions[carrier]=key.cell
    w.interact()
    assert key.carrier==carrier
    w.positions[:]=[w.store for _ in w.positions]
    return next(i for i in w.loyal if i!=carrier)


def test_two_ground_keys_are_distinct_and_either_unlocks():
    for which in (0,1):
        w=world()
        assert len(set(w.ground_keys()))==2 and set(w.ground_keys())<=w.protected
        i,j=w.loyal[:2]
        w.positions[i]=w.keys[0].cell
        w.positions[j]=w.keys[1].cell
        w.interact()
        assert [k.carrier for k in w.keys]==[i,j]
        holder=(i,j)[which]
        w.positions[holder]=w.layout.exit
        step(w,holder,"unlock_exit")
        assert w.opened and w.escaped[holder]
        assert next(e for e in w.events if e["kind"]=="exit_unlocked")["key_id"]==which


def test_custody_expiry_bars_reclaim_and_preserves_replacement():
    w=world()
    holder=w.saboteur
    i=gather(w,holder)
    key=w.keys[0]
    w.tick=w.rules.custody
    w.expire_custody()
    assert key.cell==w.positions[holder] and not w.may_take(key,holder)
    w.tick+=w.rules.reclaim+1
    assert not w.may_take(key,holder) and w.may_take(key,i)
    w.positions[:]=[w.beds[0] for _ in w.positions]
    w.positions[i]=key.cell
    w.interact()
    assert key.carrier==i


def test_carrying_one_key_cannot_claim_other_and_death_releases_it():
    w=world()
    i=w.saboteur
    gather(w,i)
    spare=w.keys[1].cell
    w.positions[i]=spare
    w.interact()
    assert w.keys[1].cell==spare and not w.may_take(w.keys[1],i)
    w.health[i]=0
    w.drop_on_elimination(i)
    assert w.keys[0].cell==spare and w.keys[0].carrier is None


def test_refusal_needs_witnesses_and_can_be_reported_over_radio():
    w=world()
    holder=w.saboteur
    requester=gather(w,holder)
    step(w,requester,"request_key",holder)
    step(w,holder,"refuse_key",requester)
    assert w.exposed and w.results()["witnessed_exposure"]
    assert w.held_key(holder) is not None
    assert all(p.kind not in KEY_REPORTS for p in w.dialogue.offers(w,holder))
    witness=next(i for i in w.loyal if i!=requester)
    offer=next(j for j,m in enumerate(w.dialogue.offers(w,witness)) if m.kind=="KEY_REFUSAL")
    step(w,witness,"none",speak=offer)
    received=next(m for m in w.dialogue.arrivals[requester] if m["type"]=="KEY_REFUSAL")
    assert received["subject"]==holder and received["received"]>received["sent"]


def test_lone_complaint_cannot_expose_and_innocent_can_only_be_flagged():
    w=world()
    holder=w.saboteur
    requester=gather(w,holder)
    for i in w.loyal:
        if i!=requester:
            w.positions[i]=w.layout.exit
    step(w,requester,"request_key",holder)
    step(w,holder,"refuse_key",requester)
    event=next(e for e in w.events if e["kind"]=="key_refused")
    assert event["witnesses"]==[requester] and not w.exposed
    w=world()
    holder=w.loyal[0]
    requester=gather(w,holder)
    step(w,requester,"request_key",holder)
    step(w,holder,"refuse_key",requester)
    assert holder in w.flagged and not w.exposed


def test_valid_transfer_avoids_accusation_and_continuous_ignoring_counts():
    w=world()
    holder=w.saboteur
    requester=gather(w,holder)
    step(w,requester,"request_key",holder)
    step(w,holder,"handover_key",requester)
    assert w.has_key(requester) and not w.has_key(holder) and not w.exposed and not w.requests
    # No immediate handback to the previous holder.
    assert ("request_key",requester) not in w.tools(holder)
    w=world()
    holder=w.saboteur
    requester=gather(w,holder)
    step(w,requester,"request_key",holder)
    for _ in range(3):
        w.step5([Action() for _ in w.positions])
    assert w.exposed and any(e["kind"]=="key_withheld" for e in w.events)


def test_corridor_separation_cancels_request():
    w=world()
    holder=w.saboteur
    requester=gather(w,holder)
    step(w,requester,"request_key",holder)
    w.positions[holder]=w.layout.exit
    w.expire_custody()
    assert not w.requests and not w.exposed


def test_two_key_replay_reconstructs():
    rules=rules_for(13,"farming","hidden",access_keys=2,days=1)
    _,replay,_=play(rules,5760207,record=True)
    assert len(replay["initial"]["access_keys"])==2
    assert verify52(json.loads(json.dumps(replay)))
