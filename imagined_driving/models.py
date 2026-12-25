"""World models and a behaviour-cloning baseline.

PixelWorldModel: (frame_t, action) -> logits of frame_{t+1}, plus a crash logit read off
the predicted frame. Rollouts stay in image space and are re-binarised each step,
which keeps long imagined rollouts from drifting.

LatentWorldModel: the first version (encoder + latent dynamics). Kept as an ablation.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

H, W = 16, 24
LATENT = 32


class PixelWorldModel(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(3, width, 3, padding=1), nn.ReLU(),
            nn.Conv2d(width, width, 3, padding=1), nn.ReLU(),
            nn.Conv2d(width, width, 3, padding=1), nn.ReLU(),
            nn.Conv2d(width, 2, 3, padding=1))
        # crash is decided on the car's row: look at row 0 of the predicted frame
        self.crash_head = nn.Sequential(nn.Conv1d(3, 16, 3, padding=1), nn.ReLU(), nn.Conv1d(16, 1, 1))

    def forward(self, frame, action):
        a = action.view(-1, 1, 1, 1).expand(-1, 1, H, W)
        nxt = self.body(torch.cat([frame, a], 1))
        return nxt, self.crash_from(self.probs(nxt))

    @staticmethod
    def probs(logits):
        """Obstacle channel: sigmoid. Car channel: softmax over row 0 (one car)."""
        p = torch.sigmoid(logits)
        car = torch.zeros_like(p[:, 1])
        car[:, 0] = torch.softmax(logits[:, 1, 0], -1)
        return torch.stack([p[:, 0], car], 1)

    def crash_from(self, frame_probs):
        """Reads the car's row. Inputs: obstacles, car, and their product (overlap)."""
        row = frame_probs[:, :, 0, :]
        x = torch.cat([row, row[:, :1] * row[:, 1:2]], 1)
        return self.crash_head(x).amax(-1).squeeze(-1)


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(2, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(32 * 4 * 6, LATENT))

    def forward(self, x):
        return self.net(x)


class LatentWorldModel(nn.Module):
    """z_t = enc(o_t);  z_{t+1} = z_t + f(z_t, a_t); crash head on z."""

    def __init__(self):
        super().__init__()
        self.enc = Encoder()
        self.dyn = nn.Sequential(nn.Linear(LATENT + 1, 128), nn.ReLU(), nn.Linear(128, LATENT))
        self.crash = nn.Sequential(nn.Linear(LATENT, 64), nn.ReLU(), nn.Linear(64, 1))
        self.dec = nn.Sequential(nn.Linear(LATENT, 256), nn.ReLU(), nn.Linear(256, 2 * H * W))

    def step(self, z, a):
        return z + self.dyn(torch.cat([z, a.view(-1, 1)], -1))

    def decode(self, z):
        return self.dec(z).view(-1, 2, H, W)


class BCPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = Encoder()
        self.head = nn.Sequential(nn.ReLU(), nn.Linear(LATENT, 64), nn.ReLU(), nn.Linear(64, 1), nn.Tanh())

    def forward(self, o):
        return self.head(self.enc(o))
