# THE MAZE — A World That Learns

A local cooperative–adversarial reinforcement-learning experiment for **vibers**. Four interchangeable Runners explore a partially observed maze. The Administrator can alter a limited number of corridors. A neutral World Engine checks every edit.

## V5.3 · Evolution

Run `python -m maze workbench --port 8768`. New match lists the learned candidates, the historical policies and the optional Predator-night behaviors. [Watch a recorded Predator-night pursuit](http://127.0.0.1:8768/workbench/arena3d.html?replay=night-pursuit.json&at=67&camera=director) · [Training, held-out results and resume commands](docs/v53.md)

## V5.2.1 · Survival Economy

Run `python -m maze workbench --port 8768` and select **Balanced** or **Legacy** in the Arena's New match form. [Watch the first dusk and the next morning](http://127.0.0.1:8768/workbench/arena3d.html?replay=dusk-to-dawn.json&at=61&camera=follow&runner=1) · [Economy calibration, recovery results and commands](docs/v521.md)

## V5.2 · Survive or Escape

```powershell
python -m pip install -r requirements.txt
npm ci
python -m maze workbench --port 8768
```

[Open the 3D Arena](http://127.0.0.1:8768/workbench/arena3d.html?replay=farming-teacher.json&at=15&camera=farm) · [Watch a 31 × 31 night lockout](http://127.0.0.1:8768/workbench/arena3d.html?replay=large-night-teacher.json&at=97&camera=aerial) · [V5.2 rules, results and commands](docs/v52.md)

## V5 · Trust No One

```powershell
python -m pip install -r requirements.txt
npm ci
python -m maze workbench --port 8767
```

[Open the 3D Arena](http://127.0.0.1:8767/workbench/arena3d.html) or [watch a recorded conversation](http://127.0.0.1:8767/workbench/arena3d.html?replay=conversation.json&at=15). **New match** offers V5 Classic, specialized teams, a five-inhabitant Hidden Role game, and V4 Legacy. [V5 replay index, evidence, rules and commands](docs/v5.md)

## V4 · Beyond the Walls

Run the simulator-backed **3D Arena** from this branch:

```powershell
python -m pip install -r requirements.txt
npm ci
python -m maze workbench --port 8766
```

[Open the 3D Arena](http://127.0.0.1:8766/workbench/arena3d.html), or jump into the [learned survival escape](http://127.0.0.1:8766/workbench/arena3d.html?replay=survival.json&camera=follow&at=40&runner=2). Use **New match** to generate a recording on your own seed. The circular world has eight sectors, timed Glade gates, searching creatures, and a physical key and exit. [V4 replay index, rules, measured results, and commands](docs/v4.md)

## Watch

```powershell
python -m maze workbench
```

Open **http://127.0.0.1:8765/#arena**. Play the opening recording, or click **T+019 puzzle** to see Fen and Nettle stand on their plates. The opening team uses a privileged scripted planner. The **learned puzzle** recording shows a recurrent PPO team activating the plates and eventually timing out. One episode cannot establish intent or an emergent strategy. Every recording identifies the policies that produced it.

On the V3 branch, [watch the learned 17 × 17 escape](http://127.0.0.1:8765/workbench/index.html?replay=v3-cinema-17/success.json&at=34&shot=director#arena). **Event focus** zooms on recorded encounters, **Event pacing** slows them during playback, and **Cinema** opens the 16:9 view. [V3 results, replay index and reproduction commands](docs/v3_report.md)

On the V3.1 branch, compare a [static run](http://127.0.0.1:8765/workbench/index.html?replay=v31-oracle-intercept/static.json&at=66#arena) with the [same seed after a privileged diagnostic edit](http://127.0.0.1:8765/workbench/index.html?replay=v31-oracle-intercept/counterfactual.json&at=34&shot=director#arena). [Administrator audit, paired evaluation, and reproduction commands](docs/v31_report.md)

- [Arena screenshot](artifacts/screenshots/arena-desktop.png)
- [Experiment report](docs/experiment_report.md) · [Rules and architecture](docs/architecture.md) · [Research protocol](docs/research_protocol.md)
- [V2 report and commands](docs/v2_report.md) · [Cognition View screenshot](artifacts/v2/cognition.png)

Use Space to play or pause, arrow keys to step, and **F** for cinema mode when focus is outside a control. Select a Runner for a 7 × 7 crop, signals, and recorded action probabilities when available. Click the Administrator to see its legal action slots. **PNG** exports the current arena frame. The Training Lab polls the selected run every 3.5 seconds. This workbench uses plain JavaScript and Canvas and can run without a frontend dependency install.

Select **Follow** for a ground-level camera on the selected Runner. **Overhead** restores the map. Both views work in Cinema mode. For recordings spanning three night transitions, choose the **Local vs delay** baseline or the separate **patrol demo**. The latter adds corridor creatures without changing the default training task. [Patrol rules](docs/architecture.md#optional-corridor-patrols)

The 9 × 9 survival curriculum gives the learned Runner a signed dusk/dawn countdown. The existing 17 × 17 eight-day survival replay remains the harder scenario. Use the **survival-trained** recording to inspect the policy trained on the smaller curriculum.

## Install and verify

Run these commands from the project directory. Python 3.11 and Node 20 were used on Windows. PyTorch's CPU build is sufficient.

```powershell
python -m pip install -r requirements.txt
npm ci
python -m pytest -q --basetemp .pytest-local
python -m maze verify-replay artifacts/replays/showcase/000-escape.json
python scripts/build_workbench.py --out dist
python -m http.server 8766 --bind 127.0.0.1 --directory dist
```

The static build includes the indexed experiment JSON and the replay assets. Run the same build command to refresh an existing workbench build. The development server discovers new recordings when the page is reloaded.

The Git repository includes replay recordings and evaluation JSON. Checkpoint-dependent examples below require the corresponding locally generated weights. You can open the bundled recordings as soon as the Workbench starts.

## Experiment commands

The CLI accepts CPU, CUDA, or automatic device selection. Run outputs contain the exact world and optimization configuration. Use unique output directories for new training runs.

```powershell
python -m maze benchmark --config configs/full.json --device cpu --steps 2048 --out artifacts/hardware/my-cpu.json
python -m maze train --config configs/smoke.json --device cpu --seed 42 --out artifacts/runs/my-smoke
python -m maze train --config configs/navigation.json --device auto --seed 42 --steps 80000 --seconds 125 --out artifacts/runs/my-navigation
python -m maze train --config configs/survival_training.json --device cpu --seed 51 --runner-checkpoint artifacts/runs/navigation-pilot-42/update-000155.pt --out artifacts/runs/my-survival
python -m maze evaluate --config configs/navigation.json --runner random --admin static --split test --episodes 32 --out artifacts/evaluations/my-navigation-random.json
python -m maze evaluate --config configs/showcase.json --runner reference --admin delay --episodes 1 --offset 27 --out artifacts/evaluations/my-showcase.json --replays artifacts/replays/my-showcase
python -m maze tournament --config configs/full.json --device cpu --episodes 12 --out artifacts/tournaments/my-baselines.json
```

A fresh training run writes `update-000001.pt` after its first full batch. Use the latest available file to extend the cumulative step budget. For example, this command resumes the supplied smoke checkpoint into a new directory.

```powershell
python -m maze train --resume artifacts/runs/navigation-smoke/update-000009.pt --out artifacts/runs/my-resume --device cpu --steps 3500 --seconds 30
```

The navigation and cooperative presets emit a held-out validation gate. Progression is manual so the operator can inspect the gate and keep tasks separate. The recorded navigation pilots did not qualify under the fixed greedy gate. The supplied Administrator and self-play runs are bounded pipeline diagnostics.

```powershell
python -m maze train --config configs/administrator.json --device cpu --out artifacts/runs/my-admin-diagnostic --steps 2300
python -m maze train --config configs/selfplay_diagnostic.json --device cpu --out artifacts/runs/my-selfplay-diagnostic --runner-checkpoint artifacts/runs/navigation-pilot-42/update-000155.pt --admin-checkpoint artifacts/runs/administrator-smoke/update-000015.pt
```

The CLI supports repeated `--runner-checkpoint` and `--admin-checkpoint` in tournaments. Use `--stochastic` for sampled evaluation, `--no-memory` for state resets, and `--communication disabled` or `shuffled` for message interventions.

The optional demonstration warm-start fits the Runner to actions from a scripted shelter planner. The network still receives only local observations and its clock. Fine-tune the resulting weights with PPO to reproduce that separate experiment.

```powershell
python scripts/warmstart_survival.py --out artifacts/runs/my-imitation/weights.pt
python -m maze train --config configs/survival_training.json --device cpu --seed 53 --runner-checkpoint artifacts/runs/my-imitation/weights.pt --steps 12000 --out artifacts/runs/my-survival-warmstart
```

## Browser checks and video export

Playwright and FFmpeg are optional. Start the workbench server first. These examples use the locally installed Microsoft Edge.

```powershell
python -m pip install playwright imageio-ffmpeg
python scripts/check_workbench.py
python scripts/export_video.py artifacts/replays/showcase/000-escape.json --out artifacts/video/my-showcase.mp4
```

Training works headlessly. On a different machine, copy the project, install requirements, and run the same CPU or CUDA CLI. A dedicated Colab notebook and human-play mode are future extensions.

