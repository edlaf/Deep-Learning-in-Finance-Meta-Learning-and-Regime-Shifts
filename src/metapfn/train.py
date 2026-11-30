"""Episodic fine-tuning (meta-training) of FinPFN.

Each optimiser step sees ``batch_size`` independent episodes drawn from the
training period.  After every epoch the model is evaluated on a *fixed* set
of validation episodes; the test period is never touched here.

Everything is written to disk *while* training runs, so progress can be
inspected (or resumed) at any time::

    <checkpoint_dir>/best.ckpt          lowest validation NLL so far (= train.output_checkpoint)
    <checkpoint_dir>/last.ckpt          weights after the latest epoch
    <checkpoint_dir>/epoch_XXX.ckpt     every ``save_every`` epochs
    <checkpoint_dir>/last_state.pt      optimiser + RNG state of the last epoch (for --resume)
    <log_dir>/steps.csv                 one row per optimiser step (loss, grad norm)
    <log_dir>/history.csv               one row per epoch (train / valid NLL, time)
    <log_dir>/loss_curve.png            refreshed every epoch
"""
from __future__ import annotations

import csv
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from schedulefree import AdamWScheduleFree

from .config import EpisodeConfig, SplitConfig, TrainConfig
from .episodes import CrossSectionStore, EpisodeSampler, collate
from .model import FinPFN
from .utils import get_device, get_logger, set_seed

log = get_logger()


@torch.no_grad()
def evaluate_nll(model: FinPFN, episodes, device: str, batch_size: int = 64) -> float:
    model.eval()
    losses, weights = [], []
    for i in range(0, len(episodes), batch_size):
        b = collate(episodes[i : i + batch_size], device)
        logits = model(b["x_ctx"], b["y_ctx"], b["x_qry"])
        losses.append(model.loss(logits, b["y_qry"]).item())
        weights.append(b["y_qry"].shape[1])
    return float(np.average(losses, weights=weights))


class TrainingLogger:
    """Append-only CSV logs + a loss-curve figure refreshed every epoch."""

    def __init__(self, log_dir: Path, resume: bool):
        self.dir = Path(log_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.steps_path, self.hist_path = self.dir / "steps.csv", self.dir / "history.csv"
        if not resume:
            for p in (self.steps_path, self.hist_path):
                p.unlink(missing_ok=True)

    def _append(self, path: Path, row: dict) -> None:
        new = not path.exists()
        with open(path, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)

    def step(self, **row):
        self._append(self.steps_path, row)

    def epoch(self, **row):
        self._append(self.hist_path, row)
        self.plot()

    def history(self) -> pd.DataFrame:
        return pd.read_csv(self.hist_path)

    def plot(self) -> None:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        from .plotting import set_style, training_curve

        set_style()
        h = self.history()
        fig = training_curve(h)
        if self.steps_path.exists():
            s = pd.read_csv(self.steps_path)
            ax = fig.axes[0]
            x = s["step"] / max(1, s.groupby("epoch").size().iloc[0])  # steps -> fractional epochs
            ax.plot(x, s["loss"].rolling(10, min_periods=1).mean(), color="#c8c8c8", lw=1, zorder=0,
                    label="train NLL (10-step avg)")
            ax.legend()
        fig.savefig(self.dir / "loss_curve.png")
        plt.close(fig)


def _save_state(path: Path, opt, rng, epoch: int, best: float, bad_epochs: int, step: int, elapsed: float):
    torch.save(
        {"optimizer": opt.state_dict(), "numpy_rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state(),
         "epoch": epoch, "best": best, "bad_epochs": bad_epochs, "step": step, "elapsed": elapsed},
        path,
    )


def fine_tune(
    store: CrossSectionStore,
    split: SplitConfig,
    ep_cfg: EpisodeConfig,
    cfg: TrainConfig,
    log_dir: str | Path = "results/training",
) -> tuple[FinPFN, pd.DataFrame]:
    set_seed(cfg.seed)
    device = get_device(cfg.device)
    rng = np.random.default_rng(cfg.seed)
    ckpt_dir = Path(cfg.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_path, last_path, state_path = Path(cfg.output_checkpoint), ckpt_dir / "last.ckpt", ckpt_dir / "last_state.pt"

    resume = cfg.resume and last_path.exists() and state_path.exists()
    model = FinPFN.load(last_path if resume else cfg.base_checkpoint, device=device, seed=cfg.seed)
    log.info(f"{'Resuming from' if resume else 'Loaded base model'} "
             f"({model.n_parameters() / 1e6:.1f}M params) on {device}")

    sampler = EpisodeSampler(store, ep_cfg.seq_len, ep_cfg.n_past)
    train_pool = store.date_indices(split.train_start, split.valid_start)
    valid_pool = store.date_indices(split.valid_start, split.test_start)
    valid_eps = sampler.fixed_episodes(valid_pool, cfg.n_valid_dates, cfg.n_valid_groups, seed=cfg.seed)
    log.info(f"Train dates: {len(train_pool)} | valid episodes: {len(valid_eps)} | "
             f"{sampler.k} stocks/date, {ep_cfg.n_past} context day(s)")

    opt = AdamWScheduleFree(model.transformer.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    logger = TrainingLogger(log_dir, resume)

    if resume:
        st = torch.load(state_path, map_location="cpu", weights_only=False)
        opt.load_state_dict(st["optimizer"])
        rng.bit_generator.state = st["numpy_rng"]
        torch.set_rng_state(st["torch_rng"])
        start_epoch, best, bad_epochs, step, elapsed0 = st["epoch"] + 1, st["best"], st["bad_epochs"], st["step"], st["elapsed"]
        log.info(f"resumed at epoch {start_epoch}, best valid NLL {best:.4f}")
    else:
        opt.eval()
        best = evaluate_nll(model, valid_eps, device)
        log.info(f"epoch 0 | valid NLL {best:.4f} (zero-shot TabPFN)")
        logger.epoch(epoch=0, train_nll=np.nan, valid_nll=best, best_valid_nll=best, seconds=0.0, elapsed_min=0.0)
        model.save(best_path)
        start_epoch, bad_epochs, step, elapsed0 = 1, 0, 0, 0.0

    start = time.time() - elapsed0
    for epoch in range(start_epoch, cfg.max_epochs + 1):
        model.train()
        opt.train()
        t0, train_losses = time.time(), []
        for _ in range(cfg.steps_per_epoch):
            b = collate(sampler.random_batch(train_pool, cfg.batch_size, rng), device)
            logits = model(b["x_ctx"], b["y_ctx"], b["x_qry"])
            loss = model.loss(logits, b["y_qry"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gnorm = torch.nn.utils.clip_grad_norm_(model.transformer.parameters(), cfg.grad_clip).item()
            opt.step()
            step += 1
            train_losses.append(loss.item())
            logger.step(step=step, epoch=epoch, loss=loss.item(), grad_norm=gnorm)

        opt.eval()  # schedule-free: evaluate / save the averaged weights
        valid = evaluate_nll(model, valid_eps, device)
        improved = valid < best - 1e-5
        if improved:
            best, bad_epochs = valid, 0
            model.save(best_path)
        else:
            bad_epochs += 1
        model.save(last_path)
        if cfg.save_every and epoch % cfg.save_every == 0:
            shutil.copy(last_path, ckpt_dir / f"epoch_{epoch:03d}.ckpt")
        elapsed = time.time() - start
        _save_state(state_path, opt, rng, epoch, best, bad_epochs, step, elapsed)
        logger.epoch(epoch=epoch, train_nll=float(np.mean(train_losses)), valid_nll=valid, best_valid_nll=best,
                     seconds=time.time() - t0, elapsed_min=elapsed / 60)
        log.info(f"epoch {epoch:>2} | train NLL {np.mean(train_losses):.4f} | valid NLL {valid:.4f}"
                 f"{'  *best*' if improved else ''} | {time.time() - t0:.0f}s | total {elapsed / 60:.1f} min")
        if bad_epochs >= cfg.patience:
            log.info("Early stopping (no validation improvement).")
            break
        if elapsed / 60 > cfg.time_limit_min:
            log.info("Time limit reached.")
            break

    best_model = FinPFN.load(best_path, device=device, seed=cfg.seed)
    return best_model, logger.history()
