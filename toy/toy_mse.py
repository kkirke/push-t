"""Baseline for comparison: map random noise straight to a data point with MSE.

    uv run python toy/toy_mse.py

Same data and a similar MLP as toy_diffusion.py, but in one jump with a plain
regression loss instead of 100 small denoising steps. Because the input noise
z carries no information about which cluster the target came from, the
MSE-optimal output is the average of the targets.
"""

import matplotlib.pyplot as plt
import torch

from toy_diffusion import OUT, sample_data

if __name__ == "__main__":
    torch.manual_seed(0)
    hidden = 128
    model = torch.nn.Sequential(
        torch.nn.Linear(2, hidden), torch.nn.ReLU(),
        torch.nn.Linear(hidden, hidden), torch.nn.ReLU(),
        torch.nn.Linear(hidden, hidden), torch.nn.ReLU(),
        torch.nn.Linear(hidden, 2),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    for step in range(5000):
        z = torch.randn(256, 2)        # random input, like diffusion's starting noise
        target = sample_data(256)      # random real points
        loss = torch.nn.functional.mse_loss(model(z), target)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 1000 == 0:
            print(step, loss.item())

    with torch.no_grad():
        points = model(torch.randn(2000, 2))
    print("mean of generated points:", points.mean(0).tolist())
    print("spread (std) of generated points:", points.std(0).tolist())

    data = sample_data(2000, seed=0)
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.3))
    for ax, x, title in [(axes[0], data, "training data"), (axes[1], points, "MSE model samples")]:
        ax.scatter(x[:, 0], x[:, 1], s=2, alpha=0.5)
        ax.set(xlim=(-3, 3), ylim=(-3, 3), aspect="equal", title=title)
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "mse.png", dpi=120)
    print(f"saved {OUT / 'mse.png'}")
