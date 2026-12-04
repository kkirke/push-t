"""Training and inference for every learned policy in the project.

One `Config` describes a run. `kind` selects the model:
    "mlp"        regression: MLP + MSE predicts the action chunk directly
    "diffusion"  DDPM: conditional 1D U-Net predicts the noise in the chunk

Both share the same data pipeline, chunking and receding-horizon execution, so
comparing them isolates the effect of the generative (diffusion) objective.
"""

import copy
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from pusht_dp.data import ACTION_DIM, OBS_DIM, Normalizer, PushTWindowDataset, load_episodes, train_val_split
from pusht_dp.diffusion import NoiseSchedule
from pusht_dp.models import MLP, ConditionalUnet1D


@dataclass
class Config:
    name: str = "diffusion"
    kind: str = "diffusion"  # "diffusion" | "mlp"
    obs_horizon: int = 2  # To: observation history length
    pred_horizon: int = 16  # Tp: length of the predicted action chunk (multiple of 4 for the U-Net)
    action_horizon: int = 8  # Ta: actions executed before replanning
    relative_actions: bool = True
    # model
    down_dims: tuple = (128, 256, 512)
    mlp_hidden: int = 256
    # diffusion
    diffusion_steps: int = 100  # K, training
    sampler: str = "ddim"
    sample_steps: int = 16  # DDIM inference steps
    # optimization
    epochs: int = 500
    batch_size: int = 256
    lr: float = 1e-4
    weight_decay: float = 1e-6
    warmup_steps: int = 500
    ema_max_decay: float = 0.9999
    use_ema: bool = True
    val_frac: float = 0.1
    seed: int = 0
    checkpoint_every: int = 0  # also save intermediate checkpoints every N epochs (0 = off)
    extra: dict = field(default_factory=dict)


class ChunkPolicy:
    """Wraps a trained network as a `Policy` for pusht_dp.evaluate.

    predict() receives raw observation histories (B, To, 18), predicts a chunk
    of Tp actions, and returns the Ta actions starting at the current step
    (index To-1 of the chunk, since the chunk is aligned with the oldest obs).
    """

    def __init__(self, cfg: Config, net, obs_norm: Normalizer, act_norm: Normalizer, device="cuda"):
        self.cfg = cfg
        self.net = net.to(device).eval()
        self.obs_norm, self.act_norm = obs_norm, act_norm
        self.device = device
        self.obs_horizon = cfg.obs_horizon
        self.schedule = NoiseSchedule(cfg.diffusion_steps).to(device) if cfg.kind == "diffusion" else None
        self.generator = torch.Generator(device=device).manual_seed(cfg.seed)
        # Overridable at eval time for ablations without retraining.
        self.action_horizon = cfg.action_horizon
        self.sampler = cfg.sampler
        self.sample_steps = cfg.sample_steps

    def reseed(self, seed: int):
        self.generator.manual_seed(seed)
        return self

    @torch.no_grad()
    def predict_chunk(self, obs_history: np.ndarray) -> np.ndarray:
        """(B, To, 18) raw -> (B, Tp, 2) raw pixel targets."""
        obs = torch.as_tensor(self.obs_norm.normalize(obs_history), dtype=torch.float32, device=self.device)
        shape = (len(obs), self.cfg.pred_horizon, ACTION_DIM)
        if self.cfg.kind == "diffusion":
            a = self.schedule.sample(self.net, obs, shape, steps=self.sample_steps,
                                     sampler=self.sampler, generator=self.generator)
        else:
            a = self.net(obs)
        a = self.act_norm.unnormalize(a.cpu().numpy())
        if self.cfg.relative_actions:
            a = a + obs_history[:, -1, None, :2]  # back to absolute pixel targets
        return a

    def predict(self, obs_history: np.ndarray) -> np.ndarray:
        # Chunks start at the oldest observed frame; a current-only MLP returns just the current action.
        start = 0 if self.cfg.extra.get("current_only") else self.cfg.obs_horizon - 1
        return self.predict_chunk(obs_history)[:, start:start + self.action_horizon]


def build_net(cfg: Config):
    if cfg.kind == "diffusion":
        return ConditionalUnet1D(OBS_DIM, cfg.obs_horizon, ACTION_DIM, down_dims=tuple(cfg.down_dims))
    # extra["current_only"]: predict just the action at the current frame (the
    # last of the To observed frames) instead of a chunk. Used by the
    # observation-history ablation so every variant has the same target.
    out = 1 if cfg.extra.get("current_only") else cfg.pred_horizon
    return MLP(OBS_DIM, cfg.obs_horizon, out, hidden=cfg.mlp_hidden,
               depth=cfg.extra.get("mlp_depth", 3),  # depth 0 = linear regression
               repeat_current=cfg.extra.get("repeat_current", False))


def mlp_target(cfg: Config, a):
    """Training target for the MLP: the whole chunk, or only the current action."""
    return a[:, cfg.obs_horizon - 1:cfg.obs_horizon] if cfg.extra.get("current_only") else a


def train(cfg: Config, out_dir: str | Path = "checkpoints", device: str | None = None, log=print) -> ChunkPolicy:
    """Train one model and save `<out_dir>/<name>/model.pt` + `history.json`."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    out = Path(out_dir) / cfg.name
    out.mkdir(parents=True, exist_ok=True)

    episodes = load_episodes()
    kw = dict(obs_horizon=cfg.obs_horizon, pred_horizon=cfg.pred_horizon, relative_actions=cfg.relative_actions)
    if cfg.val_frac > 0:
        train_ep, val_ep = train_val_split(episodes, cfg.val_frac, seed=cfg.seed)
        train_ds = PushTWindowDataset(train_ep, **kw)
        val_ds = PushTWindowDataset(val_ep, obs_normalizer=train_ds.obs_normalizer,
                                    action_normalizer=train_ds.action_normalizer, **kw)
        vx, va = val_ds.tensors(device)
    else:  # final model: train on every demonstration, no validation loss
        train_ds = PushTWindowDataset(episodes, **kw)
        vx = va = None
    tx, ta = train_ds.tensors(device)

    net = build_net(cfg).to(device)
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    n_params = sum(p.numel() for p in net.parameters())
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps_per_epoch = math.ceil(len(tx) / cfg.batch_size)
    total = cfg.epochs * steps_per_epoch
    lr_at = lambda s: min(1.0, (s + 1) / cfg.warmup_steps) * 0.5 * (1 + math.cos(math.pi * s / total))  # noqa: E731
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    schedule = NoiseSchedule(cfg.diffusion_steps).to(device)

    # Fixed noise and timesteps for the validation loss so epochs are comparable.
    if vx is not None:
        g = torch.Generator(device=device).manual_seed(123)
        val_k = torch.randint(0, cfg.diffusion_steps, (len(vx),), device=device, generator=g)
        val_eps = torch.randn(va.shape, device=device, generator=g)

    def loss_fn(model, x, a):
        if cfg.kind == "diffusion":
            return schedule.loss(model, a, x)
        return torch.nn.functional.mse_loss(model(x), mlp_target(cfg, a))

    @torch.no_grad()
    def val_loss(model):
        if vx is None:
            return float("nan")
        model.eval()
        if cfg.kind == "diffusion":
            pred = torch.cat([model(schedule.add_noise(va[i:i + 4096], val_k[i:i + 4096], val_eps[i:i + 4096]),
                                    val_k[i:i + 4096], vx[i:i + 4096]) for i in range(0, len(vx), 4096)])
            return torch.nn.functional.mse_loss(pred, val_eps).item()
        return torch.nn.functional.mse_loss(model(vx), mlp_target(cfg, va)).item()

    log(f"[{cfg.name}] {cfg.kind}: {n_params / 1e6:.2f}M params, {len(tx)} train / {0 if vx is None else len(vx)} val windows, "
        f"{total} steps on {device}")
    hist = {"epoch": [], "train_loss": [], "val_loss": [], "val_loss_ema": [], "lr": []}
    step, t0 = 0, time.time()
    for epoch in range(1, cfg.epochs + 1):
        net.train()
        perm = torch.randperm(len(tx), device=device)
        running = torch.zeros((), device=device)
        for i in range(0, len(tx), cfg.batch_size):
            b = perm[i:i + cfg.batch_size]
            loss = loss_fn(net, tx[b], ta[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            # EMA with a warm-up: decay grows from 0 toward ema_max_decay.
            decay = min(cfg.ema_max_decay, 1 - (1 + step) ** -0.75)
            with torch.no_grad():
                for pe, p in zip(ema.parameters(), net.parameters()):
                    pe.lerp_(p, 1 - decay)
                for be, b_ in zip(ema.buffers(), net.buffers()):
                    be.copy_(b_)
            running += loss.detach() * len(b)
        hist["epoch"].append(epoch)
        hist["train_loss"].append((running / len(tx)).item())
        hist["val_loss"].append(val_loss(net))
        hist["val_loss_ema"].append(val_loss(ema))
        hist["lr"].append(sched.get_last_lr()[0])
        if epoch == 1 or epoch % max(1, cfg.epochs // 20) == 0 or epoch == cfg.epochs:
            log(f"[{cfg.name}] epoch {epoch:4d}/{cfg.epochs} | train {hist['train_loss'][-1]:.4f} | "
                f"val {hist['val_loss'][-1]:.4f} | val(ema) {hist['val_loss_ema'][-1]:.4f} | "
                f"{time.time() - t0:.0f}s")
        if cfg.checkpoint_every and epoch % cfg.checkpoint_every == 0 and epoch != cfg.epochs:
            _save(out / f"epoch{epoch:04d}.pt", cfg, ema if cfg.use_ema else net, train_ds)

    final = ema if cfg.use_ema else net
    _save(out / "model.pt", cfg, final, train_ds)
    if cfg.use_ema:  # keep the raw weights too, for the EMA ablation
        _save(out / "model_raw.pt", cfg, net, train_ds)
    hist["train_time_s"] = time.time() - t0
    hist["n_params"] = n_params
    (out / "history.json").write_text(json.dumps(hist))
    return ChunkPolicy(cfg, final, train_ds.obs_normalizer, train_ds.action_normalizer, device)


def _save(path, cfg, net, ds):
    torch.save({"config": asdict(cfg), "state_dict": net.state_dict(),
                "obs_norm": ds.obs_normalizer.state_dict(), "act_norm": ds.action_normalizer.state_dict()}, path)


def load_policy(path: str | Path, device: str | None = None) -> ChunkPolicy:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = Config(**ck["config"])
    net = build_net(cfg)
    net.load_state_dict(ck["state_dict"])
    return ChunkPolicy(cfg, net, Normalizer.from_state_dict(ck["obs_norm"]),
                       Normalizer.from_state_dict(ck["act_norm"]), device)
