# One command: `make run` builds the container and runs the whole pipeline end to end.
IMAGE ?= yubi-bondval:1.0
DATA  ?= data/sample
OUT   ?= out

.PHONY: run test docker-build value local local-test simulate clean

run: docker-build                      ## build + simulate + backtest + value + report (Docker)
	@mkdir -p $(OUT)
	docker run --rm -v "$(CURDIR)/$(OUT):/app/out" $(IMAGE) run --data $(DATA) --out out

test: docker-build                     ## full invariant/property/statistical test suite (Docker)
	docker run --rm --entrypoint python $(IMAGE) -m pytest

docker-build:
	docker build -t $(IMAGE) .

value: docker-build                    ## value your own data: make value DATA_DIR=/abs/path AS_OF=2024-12-02
	docker run --rm -v "$(DATA_DIR):/data:ro" -v "$(CURDIR)/$(OUT):/app/out" $(IMAGE) value --data /data --out out $(if $(AS_OF),--as-of $(AS_OF),)

# ---- without Docker (Python 3.12) ---------------------------------------------------------
.venv:
	python3.12 -m venv .venv && .venv/bin/pip install --require-hashes -r requirements.lock

local: .venv
	PYTHONPATH=src .venv/bin/python -m bondval run --data $(DATA) --out $(OUT)

local-test: .venv
	PYTHONPATH=src .venv/bin/python -m pytest

simulate: .venv
	PYTHONPATH=src .venv/bin/python -m bondval simulate --out $(DATA)

clean:
	rm -rf $(OUT) data .pytest_cache .hypothesis
