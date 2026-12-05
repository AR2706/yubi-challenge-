PYTHON ?= python
IMAGE_NAME ?= yubi-bond-pricing:latest

.PHONY: setup test run api docker-build docker-run clean

setup:
	$(PYTHON) -m pip install --no-cache-dir --no-deps -r requirements.lock

test:
	PYTHONHASHSEED=0 $(PYTHON) -m pytest -v

run: setup
	PYTHONHASHSEED=0 $(PYTHON) -m pytest -q
	PYTHONHASHSEED=0 $(PYTHON) -m src.cli --sample data/sample_bonds.json --benchmark-size 10000 --seed 42

api:
	PYTHONHASHSEED=0 $(PYTHON) -m uvicorn src.api.app:app --host 0.0.0.0 --port 8000

docker-build:
	docker build -t $(IMAGE_NAME) .

docker-run: docker-build
	docker run --rm $(IMAGE_NAME)

clean:
	$(PYTHON) -c "import shutil, pathlib; [shutil.rmtree(p, ignore_errors=True) for p in pathlib.Path('.').rglob('__pycache__')]; shutil.rmtree('.pytest_cache', ignore_errors=True); shutil.rmtree('.hypothesis', ignore_errors=True)"
