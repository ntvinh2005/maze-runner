"""Explicit checkpoint registry and qualification gate for browser matchups and league runs."""
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Generation:
    name: str
    faction: str
    checkpoint: Path
    label: str


GENERATIONS=(
    Generation("evolution-imitation","loyal",Path("artifacts/v53-training/loyal-imitation/best.pt"),
               "V5.3 imitation · learned, unqualified"),
    Generation("evolution-ppo","loyal",Path("artifacts/v53-training/loyal-ppo/best.pt"),
               "V5.3 PPO · learned, unqualified"),
    Generation("evolution-warden","warden",Path("artifacts/v53-training/warden/best.pt"),
               "V5.3 Warden pilot · learned, unqualified"),
    Generation("evolution-admin","administrator",Path("artifacts/v53-training/administrator/best.pt"),
               "V5.3 Administrator pilot · learned, unqualified"),
)


def available(root,faction):
    return {g.name:g for g in GENERATIONS if g.faction==faction and (root/g.checkpoint).is_file()}


def historical_opponents(generations,qualification,faction,rng):
    """Use a recent and historical mixture only when both frozen sides qualify."""
    factions={"loyal","warden","administrator"}
    if faction not in factions or any(not qualification.get(side,False) for side in factions):
        raise ValueError("All three factions must qualify before running the league")
    frozen=factions-{faction}
    selection={}
    for side in sorted(frozen):
        pool=list(generations.get(side,()))
        if not pool:
            raise ValueError(f"No historical checkpoints for {side}")
        selection[side]=pool[-1] if rng.random()<.5 else pool[int(rng.integers(len(pool)))]
    return selection
