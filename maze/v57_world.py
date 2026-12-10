"""Optional scheduled maze control with atomic, occupancy-safe wall swaps."""
from dataclasses import asdict, dataclass
from itertools import combinations, product
from collections import Counter

import numpy as np

from .v4_layout import flood, generate
from .v4_world import manhattan
from .v55_match import rules_for as survival_rules
from .v55_world import KeyWorld55, Rules55, World55


@dataclass(frozen=True)
class Rules57(Rules55):
    dynamic: bool = True
    team_tasks: bool = True
    edit_interval: int = 14
    warning_ticks: int = 2
    compound_limit: int = 3

    def __post_init__(self):
        super().__post_init__()
        if not (12<=self.edit_interval<=32 and 1<=self.warning_ticks<self.edit_interval
                and 1<=self.compound_limit<=3 and self.budget in (3,6,8)):
            raise ValueError("Invalid strategy configuration")


def setup57(preset="farming",size=17,budget=6,dynamic=True,team_tasks=True,mode="specialized",**settings):
    base=survival_rules("b2",preset,size,mode,budget=budget,**settings)
    return Rules57(**asdict(base),dynamic=dynamic,team_tasks=team_tasks)


def apply_swaps(board,swaps):
    changed=board.copy()
    for opened,closed in swaps:
        changed[opened],changed[closed]=1,0
    return changed


def decode_edit(action):
    if action is None:
        return None
    if isinstance(action[0][0],int):
        return tuple(map(tuple,action))
    return tuple(tuple(map(tuple,pair)) for pair in action)


class StrategyWorld:
    def __init__(self,rules,seed):
        self.pending=None
        self.last_window=-100
        self.admin_search=Counter()
        super().__init__(rules,seed)
        if rules.team_tasks:
            from .v57_tasks import KeyTaskDialogue, TaskDialogue
            previous=self.dialogue
            self.dialogue=(KeyTaskDialogue if rules.access_keys==2 else TaskDialogue)(rules.population)
            self.dialogue.facts=previous.facts
            self.local=self.scan()

    def build_layout(self):
        if self.rules.dynamic:
            return generate(self.rules.size,self.seed,training_modules=True,outer_modules=True)
        return super().build_layout()

    @property
    def opportunity(self):
        if not self.rules.dynamic:
            return super().opportunity
        return (self.budget>0 and self.pending is None and self.tick-self.last_window>=self.rules.edit_interval
                and self.tick+self.rules.warning_ticks<self.rules.horizon
                and (self.phase in (0,self.rules.daylight) or
                     not self.night and self.phase%self.rules.edit_interval==0))

    def occupants(self):
        return (self.protected | {p for i,p in enumerate(self.positions) if self.active(i)}
                | {b.pos for b in self.creatures} | set(self.ground_keys())
                | {p for trip in self.climbing if trip for p in trip[:2]})

    def valid_board(self,swaps,baseline):
        points=[p for pair in swaps for p in pair]
        if (not 1<=len(swaps)<=min(self.rules.compound_limit,self.budget) or
                len(set(points))!=len(points) or any(p not in self.layout.slots for p in points)):
            return None
        protected=self.occupants()
        if any(self.board[a] or not self.board[b] or a in protected or b in protected for a,b in swaps):
            return None
        board=apply_swaps(self.board,swaps)
        home=(self.rules.size//2,)*2
        if len(flood(board,home))!=int(board.sum()):
            return None
        return board if self.time_witness(board)<=max(self.rules.horizon,baseline) else None

    def options(self):
        if not self.rules.dynamic:
            return super().options()
        if not self.opportunity:
            return [None]
        blocked=self.occupants()
        closed=[p for p in self.layout.slots if not self.board[p] and p not in blocked]
        opened=[p for p in self.layout.slots if self.board[p] and p not in blocked]
        active=[p for i,p in enumerate(self.positions) if self.active(i)]
        if not closed or not opened or not active:
            return [None]
        rng=np.random.default_rng([self.seed,self.tick,57])
        pairs=list(product(closed,opened))
        self.admin_search["possible_pairs"]+=len(pairs)
        ranks=rng.permutation(len(pairs)).tolist()
        near=sorted(ranks,key=lambda i:min(manhattan(pairs[i][1],p) for p in active))
        zones={}
        for i in ranks:
            a,b=pairs[i]
            zone=int(self.layout.zones[a]),int(self.layout.zones[b])
            zones.setdefault(zone,[]).append(i)
        spread=[i for stripe in list(zip(*(v[:2] for v in zones.values()))) for i in stripe]
        order=list(dict.fromkeys(near[:18]+spread+ranks[:48]))[:68]
        baseline=self.time_witness(self.board)
        singles=[]
        for i in order:
            candidate=(pairs[i],)
            self.admin_search["examined"]+=1
            if self.valid_board(candidate,baseline) is not None:
                singles.append(candidate)
            if len(singles)==14:
                break
        compounds=[]
        # Include coordinated reroutes as simultaneous transactions.
        if self.rules.compound_limit>1 and self.budget>1:
            candidates=[a+b for a,b in combinations(singles,2)]
            for j in rng.permutation(len(candidates))[:22]:
                candidate=candidates[int(j)]
                self.admin_search["examined"]+=1
                if self.valid_board(candidate,baseline) is not None:
                    compounds.append(candidate)
                if len(compounds)==5:
                    break
        if self.rules.compound_limit>=3 and self.budget>=3:
            triples=[pair+single for pair in compounds for single in singles]
            for j in rng.permutation(len(triples))[:14]:
                candidate=triples[int(j)]
                self.admin_search["examined"]+=1
                if self.valid_board(candidate,baseline) is not None:
                    compounds.append(candidate)
                    break
        self.admin_search["decisions"]+=1
        self.admin_search["legal"]+=len(singles)+len(compounds)
        self.admin_search["compound"]+=len(compounds)
        return [None,*singles,*compounds]

    def edit(self,pair,legal):
        if not self.rules.dynamic:
            return super().edit(pair,legal)
        if not self.opportunity or pair not in legal:
            raise ValueError("Illegal scheduled modification")
        if pair is None:
            return
        self.last_window=self.tick
        self.pending=(self.tick+self.rules.warning_ticks,pair)
        self.event("shift_warning",execute=self.pending[0],swaps=pair)
        self.local=self.scan()

    def advance_admin(self):
        if self.pending is None or self.tick<self.pending[0]:
            return
        _,swaps=self.pending
        self.pending=None
        board=self.valid_board(swaps,self.time_witness(self.board))
        if board is None:
            self.event("shift_cancelled",swaps=swaps)
        else:
            if self.rules.team_tasks:
                for i,p in enumerate(self.positions):
                    if self.active(i):
                        sight=9 if self.capabilities[i]=="scout" else 6
                        for _,closed in swaps:
                            if self.vision(p,closed,sight):
                                self.dialogue.notice(i,"ROUTE_BLOCKED",closed,self.tick)
            self.board=board
            self.budget-=len(swaps)
            for opened,closed in swaps:
                self.event("shift",opened=opened,closed=closed,cost=self.rules.edit_cost,units=len(swaps))
        self.local=self.scan()

    def view(self,i):
        v=super().view(i)
        p=self.positions[i]
        visible=lambda q:self.vision(p,q,9 if self.capabilities[i]=="scout" else 6)
        v["wall_warning"]=tuple((b[0]-p[0],b[1]-p[1]) for _,b in self.pending[1] if visible(b)) if self.pending else ()
        if self.rules.team_tasks and hasattr(self.dialogue,"tasks"):
            v["id"]=i
            v["local_tasks"]=self.dialogue.view_tasks(i,self.tick)
        return v


class World57(StrategyWorld, World55):
    pass


class KeyWorld57(StrategyWorld, KeyWorld55):
    pass


def make_world(rules,seed):
    return (KeyWorld57 if rules.access_keys==2 else World57)(rules,seed)
