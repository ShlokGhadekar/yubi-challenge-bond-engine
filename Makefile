IMAGE ?= yubi-bond-engine:1.0.0
PY    ?= python3
VENV  := .venv

.PHONY: run run-local test bench explore clean

## One command: build the pinned image, run tests + end-to-end pricing + benchmark.
run:
	docker build -t $(IMAGE) .
	docker run --rm $(IMAGE)

## Same flow without Docker (hash-verified venv).
$(VENV)/.ok: requirements.lock
	$(PY) -m venv $(VENV)
	$(VENV)/bin/pip install -q --require-hashes --no-deps -r requirements.lock
	touch $@

run-local: $(VENV)/.ok
	$(VENV)/bin/python -m pytest -q
	PYTHONPATH=src $(VENV)/bin/python -m bondengine run --data data/sample --out out

test: $(VENV)/.ok
	$(VENV)/bin/python -m pytest -q

## 2000 fresh examples per property instead of the derandomised CI profile.
explore: $(VENV)/.ok
	HYPOTHESIS_PROFILE=explore $(VENV)/bin/python -m pytest -q

bench: $(VENV)/.ok
	PYTHONPATH=src $(VENV)/bin/python -m bondengine bench --bonds 20000 --settles 5

clean:
	rm -rf out .pytest_cache .hypothesis
