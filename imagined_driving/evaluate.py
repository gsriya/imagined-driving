"""Experiment: does planning in a learned world model generalise to rare scenarios better
than behaviour cloning, when both only ever see common scenarios in training?

Runs over 3 seeds and writes docs/results.json.
"""
import json
import time
from pathlib import Path

import numpy as np
import torch

from .plan import plan_action
from .sim import DrivingEnv, expert_action, make_scenario
from .train import collect, train_bc, train_latent_wm, train_pixel_wm


def run_policy(act, kind, n, seed):
    rng = np.random.default_rng(1000 + seed)
    ok = 0
    for _ in range(n):
        env = DrivingEnv(make_scenario(kind, rng))
        o = env.reset()
        while not env.done:
            o, *_ = env.step(act(env, o))
        ok += env.outcome == "success"
    return ok / n


@torch.no_grad()
def plan_ranking_auc(wm, n_episodes=10, seed=5):
    """How well imagined 6-step rollouts rank plans: real-safe plans should get higher
    predicted survival than plans that really crash (checked against the simulator)."""
    import copy
    from .plan import candidate_plans, rollout_survival
    plans = candidate_plans(6)
    rng = np.random.default_rng(seed)
    pred, true = [], []
    for _ in range(n_episodes):
        env = DrivingEnv(make_scenario("rare", rng))
        o = env.reset()
        for t in range(15):
            pred += rollout_survival(wm, o, plans).tolist()
            for p in plans.tolist():
                sim, alive = copy.deepcopy(env), 1
                for a in p:
                    _, _, c, d = sim.step(a)
                    if c or d:
                        alive = 0 if c else 1
                        break
                true.append(alive)
            o, _, _, d = env.step(expert_action(env))
            if d:
                break
    pred, true = np.array(pred), np.array(true)
    pos, neg = pred[true == 1], pred[true == 0]
    gt = (pos[:, None] > neg[None, :]).mean()
    eq = (pos[:, None] == neg[None, :]).mean()
    return round(float(gt + 0.5 * eq), 3)


def main(seeds=(0, 1, 2), n_train=150, n_eval=50, out="docs/results.json"):
    torch.set_num_threads(2)
    rows, diags = [], []
    for s in seeds:
        t0 = time.time()
        explore = collect(n_train, seed=s)
        expert = collect(n_train, seed=s + 50, policy="expert")
        bc = train_bc(expert, seed=s)
        latent = train_latent_wm(explore, seed=s)
        pix = [train_pixel_wm(explore, seed=s * 10 + j) for j in range(3)]
        policies = {
            "scripted expert (rules)": lambda e, o: expert_action(e),
            "behaviour cloning": lambda e, o: float(bc(torch.tensor(o)[None])[0, 0]),
            "latent world model + planning": lambda e, o: plan_action(latent, o),
            "pixel world model + planning": lambda e, o: plan_action(pix[0], o),
            "ensemble of 3 + disagreement": lambda e, o: plan_action(pix, o, disagreement_weight=0.5),
        }
        with torch.no_grad():
            for name, act in policies.items():
                rows.append({"seed": s, "policy": name,
                             "common": run_policy(act, "common", n_eval, s),
                             "rare": run_policy(act, "rare", n_eval, s)})
                print(rows[-1], flush=True)
            diags.append({"seed": s, "plan_auc_latent": plan_ranking_auc(latent),
                          "plan_auc_pixel": plan_ranking_auc(pix[0]), "seconds": round(time.time() - t0)})
        print(diags[-1], flush=True)

    summary = {}
    for name in policies:
        rs = [r for r in rows if r["policy"] == name]
        summary[name] = {k: {"mean": round(float(np.mean([r[k] for r in rs])), 3),
                             "std": round(float(np.std([r[k] for r in rs])), 3)} for k in ("common", "rare")}
    summary["_plan_ranking_auc_on_rare"] = {k: round(float(np.mean([d[k] for d in diags])), 3)
                                            for k in ("plan_auc_latent", "plan_auc_pixel")}
    Path(out).parent.mkdir(exist_ok=True)
    Path(out).write_text(json.dumps({"config": {"seeds": list(seeds), "train_episodes": n_train,
                                                "eval_episodes_per_family": n_eval},
                                     "summary": summary, "runs": rows, "diagnostics": diags}, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
