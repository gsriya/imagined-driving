import copy

import numpy as np
import torch

from imagined_driving.models import PixelWorldModel
from imagined_driving.plan import binarise, candidate_plans, plan_action
from imagined_driving.sim import COLS, VIEW, DrivingEnv, expert_action, make_scenario
from imagined_driving.train import collect, frame_loss, windows


def test_observation_shape_and_one_car_pixel():
    env = DrivingEnv(make_scenario("common", np.random.default_rng(0)))
    o = env.reset()
    assert o.shape == (2, VIEW, COLS)
    assert o[1].sum() == 1 and o[1, 0].sum() == 1


def test_driving_off_road_crashes():
    env = DrivingEnv([], horizon=60)
    env.reset()
    for _ in range(10):
        _, _, crash, done = env.step(1.0)
        if done:
            break
    assert crash and env.outcome == "crash"


def test_scripted_expert_solves_common():
    rng = np.random.default_rng(1)
    for _ in range(20):
        env = DrivingEnv(make_scenario("common", rng))
        env.reset()
        while not env.done:
            env.step(expert_action(env))
        assert env.outcome == "success"


def test_rare_scenarios_block_two_lanes():
    obs = make_scenario("rare", np.random.default_rng(2))
    ys = [y for _, y in obs]
    assert any(ys.count(y) == 2 for y in set(ys))


def test_candidate_plans_cover_holding_and_switching():
    plans = candidate_plans(6)
    assert plans.shape == (54, 6)
    assert any((p == 0).all() for p in plans)
    assert any(p[0] == 1 and p[-1] == -1 for p in plans)


def test_binarise_keeps_exactly_one_car():
    probs = torch.rand(4, 2, VIEW, COLS) * 0.4   # car uncertain everywhere: plain threshold loses it
    f = binarise(probs)
    assert (f[:, 1].sum((1, 2)) == 1).all()


def test_windows_and_crash_labels():
    seqs = collect(5, seed=3)
    O, A, C = windows(seqs, 1)
    assert O.shape[1:] == (2, 2, VIEW, COLS) and len(A) == len(C) == len(O)
    assert set(C.unique().tolist()) <= {0.0, 1.0}


def test_frame_loss_lower_for_correct_prediction():
    o = torch.tensor(collect(1, seed=4)[0][0][:2])
    good = (o * 2 - 1) * 8
    assert frame_loss(good, o) < frame_loss(torch.zeros_like(o), o)


def test_planner_returns_valid_action():
    wm = PixelWorldModel().eval()
    env = DrivingEnv(make_scenario("rare", np.random.default_rng(5)))
    a = plan_action(wm, env.reset())
    assert -1.0 <= a <= 1.0
