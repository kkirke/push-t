"""Compare MLPs with 1, 2, or 4 past/current observations (no future frames).

python -m pusht.history_mlp
Outputs are local under outputs/history_mlp. No training occurs on import.
"""
import argparse
from collections import deque
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler

from pusht.common import OUTPUTS, evaluate, load_data, train_val_split


def history_windows(X, episodes, horizon):
    """Oldest -> newest; repeat the first frame at each episode's start."""
    if horizon < 1 or len(X) != len(episodes) or len(X) == 0:
        raise ValueError('Need nonempty aligned data and a positive horizon.')
    starts = np.r_[0, np.flatnonzero(episodes[1:] != episodes[:-1]) + 1]
    if len(np.unique(episodes)) != len(starts):
        raise ValueError('Each episode must occupy one contiguous block.')
    start_for_row = np.repeat(starts, np.diff(np.r_[starts, len(X)]))
    indices = np.maximum(np.arange(len(X))[:, None] - np.arange(horizon - 1, -1, -1),
                         start_for_row[:, None])
    return X[indices].reshape(len(X), -1)


def make_model(input_size, hidden=256):
    return nn.Sequential(nn.Linear(input_size, hidden), nn.ReLU(),
                         nn.Linear(hidden, hidden), nn.ReLU(),
                         nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 2))


class HistoryPolicy:
    def __init__(self, model, x_scaler, y_scaler, horizon, repeat_current=False):
        self.model = model.eval()
        self.x_scaler, self.y_scaler = x_scaler, y_scaler
        self.horizon, self.repeat_current = horizon, repeat_current
        self.history = deque(maxlen=horizon)

    def reset(self):
        self.history.clear()

    def features(self, x):
        z = self.x_scaler.transform(np.asarray(x)[None])[0]
        if not self.history:
            self.history.extend([z.copy() for _ in range(self.horizon)])
        else:
            self.history.append(z.copy())
        if self.repeat_current:
            return np.tile(z, self.horizon)
        return np.concatenate(self.history)

    @torch.no_grad()
    def __call__(self, x):
        a = self.model(torch.tensor(self.features(x)[None], dtype=torch.float32)).numpy()
        return self.y_scaler.inverse_transform(a)[0]


def run(X, y, episodes, horizon, seed, args, repeat_current=False):
    # Fixed episode split across all horizons and training seeds.
    train, val = train_val_split(episodes, seed=0)
    xs, ys = StandardScaler().fit(X[train]), StandardScaler().fit(y[train])
    z = xs.transform(X).astype(np.float32)
    windows = np.tile(z, (1, horizon)) if repeat_current else history_windows(z, episodes, horizon)
    targets = ys.transform(y).astype(np.float32)
    xt, yt = torch.from_numpy(windows[train]), torch.from_numpy(targets[train])
    xv, yv = torch.from_numpy(windows[val]), torch.from_numpy(targets[val])
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = make_model(18 * horizon)
    # Separate generator ensures identical batch ordering for all input sizes.
    loader = DataLoader(TensorDataset(xt, yt), batch_size=256, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    losses = []
    start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.
        for a, b in loader:
            optimizer.zero_grad()
            loss = nn.functional.mse_loss(model(a), b)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(a)
        model.eval()
        with torch.no_grad():
            vl = nn.functional.mse_loss(model(xv), yv).item()
        losses.append({'epoch': epoch, 'train_mse': total / len(xt), 'val_mse': vl})
    training_seconds = time.perf_counter() - start
    policy = HistoryPolicy(model, xs, ys, horizon, repeat_current)
    eval_seeds = list(range(args.eval_start, args.eval_start + args.eval_episodes))
    result = evaluate(policy, seeds=eval_seeds)
    distances = np.concatenate([np.linalg.norm(np.diff(p, axis=0), axis=1) for p in result['paths']])
    label = f'repeat{horizon}' if repeat_current else f'history{horizon}'
    summary = {'variant': label, 'horizon': horizon, 'training_seed': seed,
               'parameters': sum(p.numel() for p in model.parameters()),
               'val_mse': losses[-1]['val_mse'], 'mean_reward': float(result['mean_reward']),
               'success_rate': float(result['success_rate']), 'std_reward': float(result['std_reward']),
               'stall_fraction': float(np.mean(distances < 1)), 'training_seconds': training_seconds}
    folder = args.output / f'{label}_seed{seed}'
    folder.mkdir(parents=True, exist_ok=True)
    torch.save({'model': model.state_dict(), 'horizon': horizon, 'repeat_current': repeat_current,
                'x_mean': xs.mean_.tolist(), 'x_scale': xs.scale_.tolist(),
                'y_mean': ys.mean_.tolist(), 'y_scale': ys.scale_.tolist()}, folder / 'model.pt')
    (folder / 'results.json').write_text(json.dumps({**summary, 'losses': losses,
        'eval_seeds': eval_seeds, 'rewards': result['rewards'].tolist(),
        'train_episodes': np.unique(episodes[train]).tolist(),
        'validation_episodes': np.unique(episodes[val]).tolist()}, indent=2))
    print(json.dumps(summary), flush=True)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    p.add_argument('--horizons', type=int, nargs='+', default=[1, 2, 4])
    p.add_argument('--eval-start', type=int, default=200000)
    p.add_argument('--eval-episodes', type=int, default=50)
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--repeat-control', action='store_true', help='Repeat the current frame four times: capacity control.')
    p.add_argument('--output', type=Path, default=OUTPUTS / 'history_mlp')
    args = p.parse_args()
    if min(args.epochs, args.eval_episodes, args.threads, *args.horizons) < 1:
        p.error('Epochs, episode count, threads, and horizons must be positive.')
    torch.set_num_threads(args.threads)
    X, y, episodes = load_data()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in args.seeds:
        for h in args.horizons:
            rows.append(run(X, y, episodes, h, seed, args))
        if args.repeat_control:
            rows.append(run(X, y, episodes, 4, seed, args, repeat_current=True))
        (args.output / 'summary.json').write_text(json.dumps(rows, indent=2))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    variants = list(dict.fromkeys(r['variant'] for r in rows))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, metric, title in zip(axes, ['mean_reward', 'success_rate'], ['Mean max reward', 'Success rate']):
        values = [[r[metric] for r in rows if r['variant'] == v] for v in variants]
        ax.bar(variants, [np.mean(v) for v in values], alpha=.5)
        for i, v in enumerate(values):
            ax.scatter(np.full(len(v), i), v, color='black', zorder=3)
        ax.set(title=title, ylim=(0, 1), ylabel='Score')
    fig.suptitle('Same 50 environment seeds; dots are separate training seeds')
    fig.tight_layout()
    fig.savefig(args.output / 'comparison.png', dpi=160)


if __name__ == '__main__':
    main()
