"""Planning in imagination (model-predictive control).

Candidate plans are short sequences of steering commands. Each is rolled out in the
world model; its score is the predicted probability of surviving the whole plan.
The first action of the best plan is executed, then we re-plan next step."""
import itertools

import torch

from .models import LatentWorldModel

LEVELS = torch.tensor([-1.0, 0.0, 1.0])


def candidate_plans(horizon=6):
    """'Steer s1 for n steps, then s2 for the rest' for every s1, s2, n: covers lane
    changes, double lane changes and holding a lane, in 3*3*horizon plans."""
    plans = []
    for s1, s2, n in itertools.product(LEVELS, LEVELS, range(1, horizon + 1)):
        plans.append([float(s1)] * n + [float(s2)] * (horizon - n))
    return torch.tensor(plans)


def binarise(probs):
    """Obstacles: threshold. Car: exactly one pixel, at the most likely column of row 0.
    (A plain threshold can make the car vanish when its position is uncertain.)"""
    f = (probs > 0.5).float()
    f[:, 1] = 0
    f[torch.arange(len(f)), 1, 0, probs[:, 1, 0].argmax(-1)] = 1
    return f


@torch.no_grad()
def rollout_survival(wm, obs, plans):
    n, horizon = plans.shape
    if isinstance(wm, LatentWorldModel):
        z = wm.enc(torch.tensor(obs)[None]).repeat(n, 1)
        alive = torch.ones(n)
        for t in range(horizon):
            z = wm.step(z, plans[:, t])
            alive = alive * (1 - torch.sigmoid(wm.crash(z).squeeze(-1)))
        return alive
    f = torch.tensor(obs)[None].repeat(n, 1, 1, 1)
    alive = torch.ones(n)
    for t in range(horizon):
        nxt, _ = wm(f, plans[:, t])
        f = binarise(wm.probs(nxt))
        alive = alive * (1 - torch.sigmoid(wm.crash_from(f)))
    return alive


@torch.no_grad()
def plan_action(models, obs, horizon=6, disagreement_weight=0.0):
    models = models if isinstance(models, list) else [models]
    plans = candidate_plans(horizon)
    surv = torch.stack([rollout_survival(m, obs, plans) for m in models])
    score = surv.mean(0)
    if len(models) > 1 and disagreement_weight:
        score = score - disagreement_weight * surv.std(0)   # avoid futures the models disagree on
    score = score - 0.01 * plans.abs().mean(1)              # prefer calm driving on ties
    return float(plans[score.argmax(), 0])
