"""Diffusion policy: a 1D temporal U-Net that denoises a chunk of future actions.

Ported from Dash's `PushT_Compact_Group.ipynb` (U-Net + EMA, with optional
late-episode oversampling). Same architecture and hyperparameters:
3-step observation history, 16-step relative action chunk, cosine schedule with
T=100, DDIM sampling, EMA decay 0.995, Adam lr 1e-3, batch 256.

    python -m pusht.diffusion_policy train --weighting late3x --epochs 80
    python -m pusht.diffusion_policy eval --ckpt outputs/diffusion/late3x_e80.pt --which final

Differences from the notebook:
- Training saves BOTH the final EMA weights and the lowest-validation-loss EMA
  weights. The notebook only kept the lowest-val-loss one, which was epoch 42
  in both the 80- and 200-epoch runs, so the extra epochs were never used.
- Evaluation runs all seeds in lockstep and samples one batch per replanning
  step, so a 50-seed run with execution horizon 1 is practical on a laptop.
  Each seed keeps its own noise generator, so results do not depend on batching.
- Evaluation saves every episode's per-step reward and coverage, so near-miss
  failures can be analysed afterwards (see pusht/near_miss.py).
"""
import argparse
import copy
import json
import math
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from pusht.common import ACTION_HIGH, ACTION_LOW, OUTPUTS, load_data, make_env, train_val_split

OUT = OUTPUTS / "diffusion"
OBS_DIM, ACT_DIM = 18, 2
T = 100


def pick_device(name="auto"):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ------------------------------------------------------------------ data
def episode_starts(episode):
    starts = np.r_[0, np.flatnonzero(episode[1:] != episode[:-1]) + 1]
    if len(np.unique(episode)) != len(starts):
        raise ValueError("Each episode must occupy one contiguous block of frames.")
    return starts, np.r_[starts[1:], len(episode)]


def make_windows(X, A, episode, mask, history, horizon):
    """Observation history (oldest -> newest, first frame repeated) and the next
    `horizon` actions relative to the current agent position (last action repeated)."""
    obs, act, frac = [], [], []
    for s, e in zip(*episode_starts(episode)):
        if not mask[s]:
            continue
        n = e - s
        cur = np.arange(n)[:, None]
        past = np.maximum(cur - np.arange(history - 1, -1, -1), 0)
        future = np.minimum(cur + np.arange(horizon), n - 1)
        x, a = X[s:e], A[s:e]
        obs.append(x[past].reshape(n, history * OBS_DIM))
        act.append(a[future] - x[:, None, :2])
        frac.append(np.arange(n) / n)  # position in the episode, for oversampling
    return (np.concatenate(obs).astype(np.float32), np.concatenate(act).astype(np.float32),
            np.concatenate(frac))


def sample_weights(frac, weighting):
    if weighting == "uniform":
        return np.ones_like(frac)
    if weighting == "late3x":  # the notebook's best: last 25% of each demo sampled 3x
        return np.where(frac >= 0.75, 3.0, 1.0)
    raise ValueError(weighting)


# ------------------------------------------------------------------ model
class Schedule(nn.Module):
    """Cosine noise schedule (Nichol & Dhariwal)."""

    def __init__(self, steps=T):
        super().__init__()
        grid = torch.linspace(0, 1, steps + 1, dtype=torch.float64)
        cum = torch.cos((grid + 0.008) / 1.008 * math.pi / 2).square()
        cum = cum / cum[0]
        beta = (1 - cum[1:] / cum[:-1]).clamp(1e-5, 0.999).float()
        self.register_buffer("abar", (1 - beta).cumprod(0))

    def add_noise(self, a, t, noise):
        ab = self.abar[t].view(-1, 1, 1)
        return ab.sqrt() * a + (1 - ab).sqrt() * noise


def timestep_embedding(t, dim=32):
    freq = torch.exp(-math.log(10000) * torch.arange(dim // 2, device=t.device) / (dim // 2))
    angle = t.float()[:, None] * freq[None, :]
    return torch.cat([angle.sin(), angle.cos()], dim=1)


class ConditionalBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv1 = nn.Conv1d(cin, cout, 3, padding=1)
        self.conv2 = nn.Conv1d(cout, cout, 3, padding=1)
        self.condition = nn.Linear(128, cout)
        self.norm1, self.norm2 = nn.GroupNorm(8, cout), nn.GroupNorm(8, cout)
        self.skip = nn.Identity() if cin == cout else nn.Conv1d(cin, cout, 1)

    def forward(self, x, cond):
        h = self.norm1(self.conv1(x)) + self.condition(cond)[:, :, None]
        h = self.norm2(self.conv2(nn.functional.silu(h)))
        return nn.functional.silu(h + self.skip(x))


class TemporalUNet(nn.Module):
    def __init__(self, horizon, obs_dim):
        super().__init__()
        self.horizon = horizon
        self.condition = nn.Sequential(nn.Linear(obs_dim + 32, 128), nn.SiLU(), nn.Linear(128, 128))
        self.encoder = ConditionalBlock(2, 64)
        self.down = nn.Conv1d(64, 128, 4, stride=2, padding=1)
        self.middle = ConditionalBlock(128, 128)
        self.up = nn.ConvTranspose1d(128, 64, 4, stride=2, padding=1)
        self.decoder = ConditionalBlock(128, 64)
        self.output = nn.Conv1d(64, 2, 1)

    def forward(self, actions, obs, t):
        cond = self.condition(torch.cat([obs, timestep_embedding(t, 32)], dim=1))
        skip = self.encoder(actions.transpose(1, 2), cond)
        h = self.up(self.middle(self.down(skip), cond))
        h = self.decoder(torch.cat([h, skip], dim=1), cond)
        return self.output(h).transpose(1, 2)


# ------------------------------------------------------------------ training
def train(args):
    device = pick_device(args.device)
    torch.manual_seed(args.seed)
    X, A, episode = load_data()
    is_train, is_val = train_val_split(episode)
    tx, ta, tfrac = make_windows(X, A, episode, is_train, args.history, args.horizon)
    vx, va, _ = make_windows(X, A, episode, is_val, args.history, args.horizon)
    stats = dict(xm=tx.mean(0), xs=tx.std(0).clip(min=1e-6),
                 am=ta.mean((0, 1)), ast=ta.std((0, 1)).clip(min=1e-6))
    norm = lambda x, a: (torch.from_numpy((x - stats["xm"]) / stats["xs"]),
                         torch.from_numpy((a - stats["am"]) / stats["ast"]))
    tx, ta = norm(tx, ta)
    vx, va = norm(vx, va)

    sampler = WeightedRandomSampler(torch.tensor(sample_weights(tfrac, args.weighting)), len(tx),
                                    replacement=True, generator=torch.Generator().manual_seed(args.seed))
    train_dl = DataLoader(TensorDataset(tx, ta), batch_size=args.batch_size, sampler=sampler)
    gen = torch.Generator().manual_seed(123)  # fixed validation noise bank
    val_dl = DataLoader(TensorDataset(vx, va, torch.randint(T, (len(vx),), generator=gen),
                                      torch.randn(va.shape, generator=gen)), batch_size=1024)

    schedule = Schedule().to(device)
    model = TemporalUNet(args.horizon, args.history * OBS_DIM).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    @torch.no_grad()
    def validate(net):
        total = 0.0
        for x, a, t, noise in val_dl:
            x, a, t, noise = (z.to(device) for z in (x, a, t, noise))
            total += nn.functional.mse_loss(net(schedule.add_noise(a, t, noise), x, t), noise).item() * len(x)
        return total / len(vx)

    log, best, best_state = [], float("inf"), None
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for x, a in train_dl:
            x, a = x.to(device), a.to(device)
            t = torch.randint(T, (len(x),), device=device)
            noise = torch.randn_like(a)
            loss = nn.functional.mse_loss(model(schedule.add_noise(a, t, noise), x, t), noise)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                for pe, p in zip(ema.parameters(), model.parameters()):
                    pe.lerp_(p, 1 - args.ema_decay)
            total += loss.item() * len(x)
        v = validate(ema)
        log.append({"epoch": epoch, "train": total / len(tx), "ema_val": v})
        if v < best:
            best, best_epoch, best_state = v, epoch, copy.deepcopy(ema.state_dict())
        if epoch % 10 == 0 or epoch == args.epochs:
            print(f"epoch {epoch:4d}  train {total / len(tx):.4f}  ema val {v:.4f}  "
                  f"({time.time() - start:.0f}s)", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    path = Path(args.out) if args.out else OUT / f"{args.weighting}_e{args.epochs}_s{args.seed}.pt"
    cpu = lambda sd: {k: v.cpu() for k, v in sd.items()}
    torch.save({"final": cpu(ema.state_dict()), "best_val": cpu(best_state), "best_epoch": best_epoch,
                "config": vars(args), "log": log,
                **{k: torch.as_tensor(v) for k, v in stats.items()}}, path)
    print(f"saved {path} (best EMA val epoch {best_epoch}, loss {best:.4f})")


# ------------------------------------------------------------------ inference
def load_policy(path, which, device):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    net = TemporalUNet(cfg["horizon"], cfg["history"] * OBS_DIM)
    net.load_state_dict(ckpt[which])
    stats = {k: ckpt[k].numpy() for k in ("xm", "xs", "am", "ast")}
    return net.to(device).eval(), stats, cfg


@torch.no_grad()
def ddim_sample(net, schedule, cond, anchor, stats, noise, steps):
    """Batched DDIM. cond (B, history*18) normalized, anchor (B, 2) current agent
    position, noise (B, horizon, 2). Returns absolute pixel targets (B, horizon, 2)."""
    device = cond.device
    mean = torch.as_tensor(stats["am"], device=device)
    std = torch.as_tensor(stats["ast"], device=device)
    # Keep every predicted clean action inside the workspace.
    low = ((ACTION_LOW - anchor - mean) / std)[:, None, :]
    high = ((ACTION_HIGH - anchor - mean) / std)[:, None, :]
    times = np.linspace(T - 1, 0, steps).round().astype(int).tolist()
    a = noise
    for j, i in enumerate(times):
        t = torch.full((len(a),), i, device=device)
        eps = net(a, cond, t)
        ab = schedule.abar[i]
        clean = torch.maximum(torch.minimum((a - (1 - ab).sqrt() * eps) / ab.sqrt(), high), low)
        prev = schedule.abar[times[j + 1]] if j + 1 < len(times) else ab.new_tensor(1.0)
        eps = (a - ab.sqrt() * clean) / (1 - ab).sqrt()
        a = prev.sqrt() * clean + (1 - prev).sqrt() * eps
    return (a * std + mean + anchor[:, None, :]).clamp(ACTION_LOW, ACTION_HIGH)


def flatten_obs(obs):
    return np.concatenate([obs["agent_pos"], obs["environment_state"]]).astype(np.float32)


def evaluate_batched(net, stats, cfg, seeds, exec_steps=1, ddim_steps=100, device="cpu",
                     max_steps=300):
    """Run all seeds in lockstep. Returns one record per seed with per-step traces."""
    device = torch.device(device)
    schedule = Schedule().to(device)
    history, horizon = cfg["history"], cfg["horizon"]
    envs = [make_env() for _ in seeds]
    gens = [torch.Generator().manual_seed(int(s)) for s in seeds]
    obs = [flatten_obs(env.reset(seed=int(s))[0]) for env, s in zip(envs, seeds)]
    hist = [deque([o] * history, maxlen=history) for o in obs]
    queue = [deque() for _ in seeds]
    recs = [{"seed": int(s), "reward": [], "coverage": [], "action": [], "success": False}
            for s in seeds]
    active = list(range(len(seeds)))
    for step in range(max_steps):
        need = [i for i in active if not queue[i]]
        if need:
            cond = np.stack([np.concatenate(hist[i]) for i in need])
            cond = torch.as_tensor((cond - stats["xm"]) / stats["xs"], dtype=torch.float32, device=device)
            anchor = torch.as_tensor(np.stack([obs[i][:2] for i in need]), dtype=torch.float32,
                                     device=device)
            noise = torch.stack([torch.randn((horizon, ACT_DIM), generator=gens[i]) for i in need])
            plans = ddim_sample(net, schedule, cond, anchor, stats, noise.to(device), ddim_steps).cpu().numpy()
            for i, plan in zip(need, plans):
                queue[i].extend(plan[:exec_steps])
        still = []
        for i in active:
            action = queue[i].popleft()
            o, r, term, trunc, info = envs[i].step(action)
            recs[i]["action"].append([round(float(v), 3) for v in action])
            obs[i] = flatten_obs(o)
            hist[i].append(obs[i])
            recs[i]["reward"].append(float(r))
            recs[i]["coverage"].append(float(info["coverage"]))
            recs[i]["success"] |= bool(info["is_success"])
            if not (term or trunc):
                still.append(i)
        active = still
        if not active:
            break
    for env in envs:
        env.close()
    for r in recs:
        r["max_reward"] = max(r["reward"])
        r["final_reward"] = r["reward"][-1]
        r["steps"] = len(r["reward"])
    return recs


def summarize(recs):
    m = np.array([r["max_reward"] for r in recs])
    s = np.array([r["success"] for r in recs], dtype=float)
    n = len(s)
    # Wilson 95% interval for the success rate
    p, z = s.mean(), 1.96
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return {"episodes": n, "mean_max_reward": float(m.mean()), "std_max_reward": float(m.std()),
            "mean_final_reward": float(np.mean([r["final_reward"] for r in recs])),
            "success_rate": float(p), "success_ci95": [float(centre - half), float(centre + half)]}


def parse_seeds(text):
    lo, hi = (int(v) for v in text.split(":"))
    return list(range(lo, hi))


def eval_cli(args):
    device = pick_device(args.device)
    net, stats, cfg = load_policy(args.ckpt, args.which, device)
    seeds = parse_seeds(args.seeds)
    start = time.time()
    recs = evaluate_batched(net, stats, cfg, seeds, args.exec_steps, args.ddim_steps, device)
    summary = summarize(recs) | {"ckpt": str(args.ckpt), "which": args.which, "seeds": args.seeds,
                                 "exec_steps": args.exec_steps, "ddim_steps": args.ddim_steps,
                                 "seconds": round(time.time() - start, 1)}
    print(json.dumps(summary, indent=2))
    out = Path(args.out) if args.out else (
        OUT / f"eval_{Path(args.ckpt).stem}_{args.which}_x{args.exec_steps}_d{args.ddim_steps}"
              f"_{args.seeds.replace(':', '-')}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "episodes": recs}))
    print("saved", out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--weighting", choices=["uniform", "late3x"], default="late3x")
    t.add_argument("--epochs", type=int, default=80)
    t.add_argument("--history", type=int, default=3)
    t.add_argument("--horizon", type=int, default=16)
    t.add_argument("--batch-size", type=int, default=256)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--ema-decay", type=float, default=0.995)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--device", default="auto")
    t.add_argument("--out")
    e = sub.add_parser("eval")
    e.add_argument("--ckpt", required=True)
    e.add_argument("--which", choices=["final", "best_val"], default="final")
    e.add_argument("--seeds", default="100000:100050", help="half-open range lo:hi")
    e.add_argument("--exec-steps", type=int, default=1)
    e.add_argument("--ddim-steps", type=int, default=100)
    e.add_argument("--device", default="auto")
    e.add_argument("--out")
    args = p.parse_args()
    train(args) if args.cmd == "train" else eval_cli(args)


if __name__ == "__main__":
    main()
