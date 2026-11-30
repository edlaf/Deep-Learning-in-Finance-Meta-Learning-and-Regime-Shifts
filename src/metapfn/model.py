"""FinPFN model wrapper around a TabPFN-v2 Prior-data Fitted Network.

What is learned and what is fixed
---------------------------------
* The *architecture* is TabPFN v2's per-feature transformer (12 layers,
  192-dim embeddings, 6 heads, ~11M parameters).  Fixed.
* The *initial weights* are TabPFN's, meta-trained by Prior Labs on millions of
  synthetic tabular regression tasks (a generic prior over functions).
* FinPFN = those weights **fine-tuned on financial episodes**: the model is
  shown (context, query) pairs cut from real stock cross-sections and learns
  to output the predictive distribution of the query returns.

Objective
---------
The output head is a "bar distribution": a softmax over ``B = 5000`` bins
(``logits`` -> ``p_b``) whose edges are fixed by the checkpoint, plus
half-normal tails.  The training loss is the negative log-likelihood of the
realised (z-scored) query returns under that predictive distribution::

    L(theta) = - E_{episodes} [ 1/k sum_i  log p_theta( y_i^qry | x_i^qry, D^ctx ) ]

i.e. the standard PFN objective, which is an approximation of the Bayesian
posterior predictive.  Point forecasts are the mean (or median) of the
predictive distribution.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import torch
from tabpfn.model.loading import load_model_criterion_config

warnings.filterwarnings("ignore", message=".*non-contiguous.*")


class FinPFN(torch.nn.Module):
    def __init__(self, transformer: torch.nn.Module, criterion, raw_config: dict):
        super().__init__()
        self.transformer = transformer
        self.criterion = criterion  # FullSupportBarDistribution (holds the bin borders)
        self.raw_config = raw_config

    # ------------------------------------------------------------------ io
    @classmethod
    def load(cls, path: str | Path, device: str = "cpu", seed: int = 0) -> "FinPFN":
        path = Path(path)
        transformer, criterion, _ = load_model_criterion_config(
            model_path=path,
            check_bar_distribution_criterion=True,
            cache_trainset_representation=False,
            which="regressor",
            version="v2",
            download=False,
            model_seed=seed,
        )
        raw = torch.load(path, map_location="cpu", weights_only=False)["config"]
        model = cls(transformer, criterion, raw)
        return model.to(device)

    def save(self, path: str | Path) -> None:
        """Save in TabPFN's checkpoint format (so ``TabPFNRegressor(model_path=...)`` can load it too)."""
        state = {f"{k}": v.detach().cpu() for k, v in self.transformer.state_dict().items()}
        state.update({f"criterion.{k}": v.detach().cpu() for k, v in self.criterion.state_dict().items()})
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": state, "config": self.raw_config}, str(path))

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.transformer.parameters())

    # ------------------------------------------------------------------ forward
    def forward(self, x_ctx: torch.Tensor, y_ctx: torch.Tensor, x_qry: torch.Tensor) -> torch.Tensor:
        """Logits of the predictive bar distribution.

        x_ctx: (n_ctx, B, F)   y_ctx: (n_ctx, B)   x_qry: (n_qry, B, F)
        returns: (n_qry, B, n_bins)
        """
        # TabPFN expects z-normalised context labels (already true by construction,
        # kept for safety when contexts are not standardised upstream).
        mu = y_ctx.mean(0, keepdim=True)
        sd = y_ctx.std(0, keepdim=True).clamp_min(1e-6)
        out = self.transformer(train_x=x_ctx, train_y=(y_ctx - mu) / sd, test_x=x_qry)
        return out.float()

    def loss(self, logits: torch.Tensor, y_qry: torch.Tensor) -> torch.Tensor:
        """Mean negative log-likelihood of the query targets (bar distribution)."""
        return self.criterion(logits=logits, y=y_qry).mean()

    @torch.no_grad()
    def predict(self, x_ctx, y_ctx, x_qry) -> dict[str, torch.Tensor]:
        """Point forecasts (mean, median) and predictive std, shape (n_qry, B)."""
        logits = self.forward(x_ctx, y_ctx, x_qry)
        mean = self.criterion.mean(logits)
        median = self.criterion.median(logits)
        var = self.criterion.mean_of_square(logits) - mean**2
        return {"mean": mean, "median": median, "std": var.clamp_min(0).sqrt()}
