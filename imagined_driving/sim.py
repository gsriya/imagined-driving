"""A tiny top-down driving world: three lanes, forward motion, static obstacles.

The car moves one row forward per step and steers left/right. An episode succeeds
if the car survives `horizon` steps without hitting an obstacle or leaving the road.

Two scenario families:
  common - single obstacles, spaced well apart (what training data looks like)
  rare   - obstacles closer together, often two lanes blocked at once, so the
           car must find the one gap (held out: never seen in training)
"""
import numpy as np

ROAD = 1.5          # road spans x in [-1.5, 1.5], three lanes centred at -1, 0, 1
LANES = (-1.0, 0.0, 1.0)
STEER = 0.25        # lateral move per step at full steer
VIEW = 16           # rows visible ahead
COLS = 24           # image width over x in [-1.8, 1.8]
X_EDGES = np.linspace(-1.8, 1.8, COLS + 1)


def make_scenario(kind: str, rng: np.random.Generator, length: int = 80):
    obstacles = []
    y = 8
    while y < length:
        if kind == "common":
            obstacles.append((rng.choice(LANES), y))
            y += rng.integers(8, 12)
        elif kind == "rare":
            lanes = list(rng.choice(LANES, size=2, replace=False)) if rng.random() < 0.7 else [rng.choice(LANES)]
            obstacles += [(lx, y) for lx in lanes]
            y += rng.integers(4, 7)
        else:
            raise ValueError(kind)
    return obstacles


class DrivingEnv:
    def __init__(self, obstacles, horizon: int = 60):
        self.obstacles = obstacles
        self.horizon = horizon
        self.reset()

    def reset(self):
        self.x, self.y, self.t, self.done = 0.0, 0, 0, False
        self.outcome = None
        return self.observe()

    def observe(self) -> np.ndarray:
        """2 x VIEW x COLS image: channel 0 obstacles ahead, channel 1 car position (row 0)."""
        img = np.zeros((2, VIEW, COLS), dtype=np.float32)
        for ox, oy in self.obstacles:
            r = oy - self.y
            if 0 <= r < VIEW:
                lo, hi = np.searchsorted(X_EDGES, [ox - 0.5, ox + 0.5])
                img[0, r, max(0, lo - 1):min(COLS, hi)] = 1.0
        img[0, :, X_EDGES[1:] <= -ROAD] = 1.0      # road edges look like walls
        img[0, :, X_EDGES[:-1] >= ROAD] = 1.0
        c = int(np.clip(np.searchsorted(X_EDGES, self.x) - 1, 0, COLS - 1))
        img[1, 0, c] = 1.0
        return img

    def step(self, action: float):
        assert not self.done
        self.x += STEER * float(np.clip(action, -1, 1))
        self.y += 1
        self.t += 1
        crash = abs(self.x) > ROAD or any(oy == self.y and abs(self.x - ox) < 0.5 for ox, oy in self.obstacles)
        if crash:
            self.done, self.outcome = True, "crash"
        elif self.t >= self.horizon:
            self.done, self.outcome = True, "success"
        return self.observe(), (0.0 if crash else 1.0), crash, self.done


def expert_action(env: DrivingEnv) -> float:
    """Scripted driver for common scenarios: steer towards the free lane nearest the next obstacle."""
    ahead = [(oy, ox) for ox, oy in env.obstacles if 0 < oy - env.y <= 6]
    target = 0.0 if not ahead else min((l for l in LANES if all(abs(l - ox) > 0.5 for oy, ox in ahead if oy == min(ahead)[0])),
                                       key=lambda l: abs(l - env.x), default=env.x)
    return float(np.clip((target - env.x) / STEER, -1, 1))
