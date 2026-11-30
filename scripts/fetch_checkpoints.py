"""Download the model checkpoints (not committed to git, ~44 MB each).

* ``tabpfn-v2-regressor.ckpt`` - TabPFN v2 base weights (Prior Labs), the
  starting point of the fine-tuning.  Downloaded from Hugging Face.
* ``finpfn_90feats_us.ckpt`` / ``finpfn_30feats_csi500.ckpt`` (optional, --authors) - the
  checkpoints released by Wang & Lera (US: zero-shot comparison in Part 3; CSI 500: Part 1).

Our own fine-tuned weights (``models/finpfn_us_resid/best.ckpt``) are committed to the repository
and are loaded automatically by the pipeline (training is skipped when they exist).

    python scripts/fetch_checkpoints.py [--authors]
"""
import argparse
import urllib.request
from pathlib import Path

URLS = {
    "tabpfn-v2-regressor.ckpt": [
        "https://huggingface.co/Prior-Labs/TabPFN-v2-reg/resolve/main/tabpfn-v2-regressor.ckpt",
        "https://github.com/wangy8989/FinPFN/raw/master/models/tabpfn-v2-regressor.ckpt",
    ],
    "finpfn_90feats_us.ckpt": ["https://github.com/wangy8989/FinPFN/raw/master/models/finpfn_90feats_us.ckpt"],
    "finpfn_30feats_csi500.ckpt": ["https://github.com/wangy8989/FinPFN/raw/master/models/finpfn_30feats_csi500.ckpt"],
}


def fetch(name: str, out_dir: Path) -> None:
    dest = out_dir / name
    if dest.exists():
        print(f"{dest} already exists")
        return
    for url in URLS[name]:
        try:
            print(f"downloading {url}")
            urllib.request.urlretrieve(url, dest)
            print(f"  -> {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
            return
        except Exception as exc:  # try the next mirror
            print(f"  failed: {exc}")
    raise SystemExit(f"could not download {name}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--authors", action="store_true", help="also fetch the authors' released US checkpoint")
    p.add_argument("--out", default="models")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    fetch("tabpfn-v2-regressor.ckpt", out)
    if a.authors:
        fetch("finpfn_90feats_us.ckpt", out)
        fetch("finpfn_30feats_csi500.ckpt", out)
