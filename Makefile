PY ?= python
CONFIG ?= configs/default.yaml

.PHONY: install checkpoints data train predict baselines evaluate all quick test notebook slides

install:            ## install the package and pinned dependencies
	$(PY) -m pip install -r requirements.txt && $(PY) -m pip install -e .

checkpoints:        ## download TabPFN base weights (+ authors' ckpt for comparison)
	$(PY) scripts/fetch_checkpoints.py --authors

data train predict baselines evaluate:
	$(PY) -m metapfn.pipeline --config $(CONFIG) --stages $@

all:                ## regenerate every headline result (~1h on an M-series laptop)
	$(PY) -m metapfn.pipeline --config $(CONFIG)

test:
	$(PY) -m pytest -q

notebook:           ## build + execute the report notebook
	$(PY) scripts/build_notebook.py && $(PY) -m jupyter nbconvert --to notebook --execute --inplace notebooks/finpfn_report.ipynb

slides:
	cd presentation && latexmk -pdf slides.tex
