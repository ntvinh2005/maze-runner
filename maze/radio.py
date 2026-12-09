"""Structured short-range reports, sourced from local observations and aged on receipt."""
from dataclasses import dataclass

import numpy as np

LABELS = ("Silence", "Relic sighting", "Patrol sighting", "Retreat")


@dataclass(frozen=True)
class Report:
    kind: int
    sender: int
    tick: int
    cell: tuple[int, int] | None = None

    def replay(self):
        return dict(kind=self.kind,sender=self.sender,tick=self.tick,cell=self.cell)


def capture(world, messages, intentions=None):
    if messages is None:
        return {}
    reports = {}
    for sender, (raw, origin) in enumerate(zip(messages,world.positions)):
        if not world.active(sender):
            continue
        kind = int(raw)
        if kind in (1,2):
            candidates = world.artifacts if kind==1 else (p.position for p in world.patrols)
            y,x = origin
            nearby = [p for p in candidates if max(abs(y-p[0]),abs(x-p[1]))<=3]
            if nearby:
                cell = min(nearby,key=lambda p:(abs(y-p[0])+abs(x-p[1]),p))
                reports[sender] = Report(kind,sender,world.tick,cell)
        elif kind==3 and world.rules.night_ticks and (world.night or world.phase_clock<=.15):
            reports[sender] = Report(kind,sender,world.tick)
        elif kind==4 and world.rules.radio_intentions and intentions is not None:
            relative = intentions[sender]
            if relative is not None:
                cell = (origin[0]+relative[0],origin[1]+relative[1])
                if all(0<=coordinate<world.rules.size for coordinate in cell):
                    reports[sender] = Report(kind,sender,world.tick,cell)
    return reports


def deliver(world, reports, intervention):
    if intervention=="no-intentions":
        reports = {sender:report for sender,report in reports.items() if report.kind!=4}
    for sender, report in reports.items():
        if world.active(sender):
            world.signals[sender] = report.kind
    for receiver, origin in enumerate(world.positions):
        inbox = world.inboxes[receiver]
        if intervention=="disabled" or not world.active(receiver):
            inbox.clear()
            continue
        if intervention=="fresh":
            inbox.clear()
        for key in list(inbox):
            if world.tick-inbox[key].tick>world.rules.radio_memory:
                del inbox[key]
        peers = [sender for sender in range(world.rules.runners) if sender!=receiver]
        slots = peers
        if intervention=="shuffled" and peers:
            rng = np.random.default_rng([world.seed,world.tick,receiver])
            slots = rng.permutation(peers).tolist()
        for sender, slot in zip(peers,slots):
            report = reports.get(sender)
            if (report is None or not world.signals[sender]
                    or sum(abs(a-b) for a,b in zip(origin,world.positions[sender]))>world.rules.signal_radius):
                continue
            if slot!=sender:
                report = Report(report.kind,slot,report.tick,report.cell)
            inbox[slot,report.kind] = report
            world.messages[receiver,slot] = report.kind

