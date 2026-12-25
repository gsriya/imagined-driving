# imagined-driving

**Does planning inside a learned world model generalise to rare driving situations better than copying an expert?**

A small, fully reproducible PyTorch study, built for my Wayve FORGE internship application. Everything runs on a laptop CPU.

## Setup

- **World:** a top-down three-lane road. The car sees a 2 × 16 × 24 image (obstacles ahead, its own position) and steers.
- **Training data:** only *common* scenarios, with single obstacles spaced well apart.
- **Held-out test:** *rare* scenarios, never seen in training. Obstacles are closer together, and 70% of the time two lanes are blocked at once, so the car has to find the single gap.
- **Policies compared:**
  - Hand-written rules (scripted expert).
  - Behaviour cloning (BC) from that expert.
  - Two world models used for model-predictive planning: score 54 candidate steering plans by imagined 6-step rollouts, execute the first action, re-plan.

## World models

| Model | What it learns | Result |
|---|---|---|
| Latent | encoder → latent dynamics → crash head (first attempt) | rollouts drift; planning fails |
| Pixel | (frame, action) → next frame + crash, rolled out in image space | works |

Three design choices made the pixel model work. Each was found by measuring, not guessing (see the diagnostics below):

1. **Car position as a 24-way classification.** With per-pixel loss, the single car pixel was predicted in the exact column only 7% of the time. As a classification it is 88% exact and 100% within one column.
2. **Structured re-binarisation during rollouts.** Obstacles are thresholded, and exactly one car pixel is kept. A plain threshold let the car vanish whenever its position was uncertain.
3. **A crash head that sees the car × obstacle overlap,** trained on both real and predicted frames. Without the overlap input, the head collapsed to a constant.

Training on multi-step rollouts of the model's own soft predictions smeared the car across its whole row, so the final model uses one-step training.

## Results (seed 0, 50 episodes per family; 3-seed run in `docs/results.json`)

| Policy | Common (seen) | Rare (held out) |
|---|---|---|
| Scripted expert (rules) | 100% | 42% |
| Behaviour cloning | 66% | 0% |
| Latent world model + planning | 14% | 0% |
| **Pixel world model + planning** | **100%** | **68%** |
| Ensemble of 3 pixel models + disagreement penalty | 100% | 50% |
| Planner with the *true* simulator (upper bound) | 100% | 100% |

**Diagnostic (plan ranking):** imagined 6-step rollouts rank real-safe plans above real-crash plans with **AUC 0.977 on common scenarios and 0.944 on held-out rare ones**, against 0.67 for the latent model.

**Negative result:** the ensemble with a disagreement penalty did *worse* on rare scenarios (50% vs 68%). A likely cause is that the penalty also punishes plans the models agree are risky in different ways, which makes the planner too cautious in tight gaps. Testing that needs the penalty weight swept and more seeds.

## What this does and doesn't show

- **Shows:** a policy that imitates an expert inherits the expert's blind spots, and gets worse. Searching over futures imagined by a model trained on the *same* common data recovers much of the gap on rare cases.
- **Gap to the oracle (68% vs 100%):** the remaining failures come from the world model, not the planner, because the same planner with the true simulator solves every case.
- **Doesn't show:** anything about real images, partial observability or learned perception at scale. The world is deliberately tiny so each failure can be traced to a cause.
- **Next experiments:**
  - Sweep the disagreement weight and run more seeds.
  - Uncertainty-aware car-position sampling instead of argmax.
  - Fine-tuning the world model on its own imagined failures.

## Run

```bash
pip install -r requirements.txt
pytest -q                             # 9 tests
python -m imagined_driving.evaluate   # full 3-seed experiment -> docs/results.json
```

Code: `sim.py` (world), `models.py` (world models, BC), `train.py`, `plan.py` (MPC in imagination), `evaluate.py`.
