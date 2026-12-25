"""Data collection, world-model training and behaviour cloning."""
import numpy as np
import torch
import torch.nn.functional as F

from .models import BCPolicy, LatentWorldModel, PixelWorldModel
from .sim import DrivingEnv, expert_action, make_scenario


def collect(n_episodes: int, seed: int, policy: str = "explore"):
    """Sequences of (obs, action, crash) on COMMON scenarios only."""
    rng = np.random.default_rng(seed)
    seqs = []
    for _ in range(n_episodes):
        env = DrivingEnv(make_scenario("common", rng))
        o = env.reset()
        obs, acts, crashes = [o], [], []
        a, hold = 0.0, 0
        while not env.done:
            if policy == "expert":
                a = expert_action(env)
            elif hold > 0:  # keep a random steer for a few steps -> real crashes in the data
                hold -= 1
            elif rng.random() < 0.6:
                a = expert_action(env)
            else:
                a, hold = float(rng.choice([-1, -0.5, 0, 0.5, 1])), int(rng.integers(2, 6))
            o, _, c, _ = env.step(a)
            obs.append(o); acts.append(a); crashes.append(float(c))
        seqs.append((np.stack(obs), np.array(acts, np.float32), np.array(crashes, np.float32)))
    return seqs


def windows(seqs, k):
    O, A, C = [], [], []
    for obs, acts, cr in seqs:
        for t in range(len(acts) - k + 1):
            O.append(obs[t:t + k + 1]); A.append(acts[t:t + k]); C.append(cr[t:t + k])
    return torch.tensor(np.stack(O)), torch.tensor(np.stack(A)), torch.tensor(np.stack(C))


def _pos_weight(C, cap=20):
    pos = C.sum().clamp(min=1)
    return ((C.numel() - pos) / pos).clamp(max=cap)


def frame_loss(logits, target):
    """Obstacles: per-pixel BCE. Car: one pixel in row 0, so treat its column as a
    24-way classification (cross-entropy) instead of 384 independent pixels."""
    obst = F.binary_cross_entropy_with_logits(logits[:, 0], target[:, 0])
    car = F.cross_entropy(logits[:, 1, 0, :], target[:, 1, 0, :].argmax(-1))
    return obst + car


def train_pixel_wm(seqs, epochs=8, seed=0, k=1):
    """One-step training (teacher forcing). The crash head is trained on both the
    real next frame and the predicted one. Training k>1 steps on the model's own soft
    predictions smeared the car across its row, so k=1 is the default."""
    torch.manual_seed(seed)
    O, A, C = windows(seqs, k)
    wm = PixelWorldModel()
    opt = torch.optim.Adam(wm.parameters(), lr=2e-3)
    pw = _pos_weight(C, cap=4)
    for _ in range(epochs):
        perm = torch.randperm(len(A))
        for i in range(0, len(A), 128):
            idx = perm[i:i + 128]
            o, a, c = O[idx], A[idx], C[idx]
            f, loss = o[:, 0], 0.0
            for t in range(k):
                nxt, cl = wm(f, a[:, t])
                loss = loss + frame_loss(nxt, o[:, t + 1]) \
                    + F.binary_cross_entropy_with_logits(cl, c[:, t], pos_weight=pw) \
                    + F.binary_cross_entropy_with_logits(wm.crash_from(o[:, t + 1]), c[:, t], pos_weight=pw)
                f = torch.sigmoid(nxt)
            opt.zero_grad(); loss.backward(); opt.step()
    return wm.eval()


def train_latent_wm(seqs, epochs=10, seed=0, k=3):
    torch.manual_seed(seed)
    O, A, C = windows(seqs, k)
    wm = LatentWorldModel()
    opt = torch.optim.Adam(wm.parameters(), lr=2e-3)
    pw = _pos_weight(C)
    for _ in range(epochs):
        perm = torch.randperm(len(A))
        for i in range(0, len(A), 128):
            idx = perm[i:i + 128]
            o, a, c = O[idx], A[idx], C[idx]
            z = wm.enc(o[:, 0])
            loss = F.binary_cross_entropy_with_logits(wm.decode(z), o[:, 0])
            for t in range(k):
                z = wm.step(z, a[:, t])
                loss = loss + F.mse_loss(z, wm.enc(o[:, t + 1]).detach()) \
                    + F.binary_cross_entropy_with_logits(wm.decode(z), o[:, t + 1]) \
                    + F.binary_cross_entropy_with_logits(wm.crash(z).squeeze(-1), c[:, t], pos_weight=pw)
            opt.zero_grad(); loss.backward(); opt.step()
    return wm.eval()


def train_bc(seqs, epochs=10, seed=0):
    torch.manual_seed(seed)
    O = torch.tensor(np.concatenate([s[0][:-1] for s in seqs]))
    A = torch.tensor(np.concatenate([s[1] for s in seqs])).unsqueeze(-1)
    bc = BCPolicy()
    opt = torch.optim.Adam(bc.parameters(), lr=2e-3)
    for _ in range(epochs):
        perm = torch.randperm(len(A))
        for i in range(0, len(A), 256):
            idx = perm[i:i + 256]
            loss = F.mse_loss(bc(O[idx]), A[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    return bc.eval()
