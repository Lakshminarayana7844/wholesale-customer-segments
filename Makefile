.PHONY: install test train docker clean

install:
	python -m pip install -r requirements.txt

test:
	PYTHONPATH=src python -m pytest -q

train:
	PYTHONPATH=src python -m wholesale_segments.cli --data data/wholesale_customers.csv --out metrics.json

docker:
	docker build -t wholesale-segments .
	docker run --rm wholesale-segments

clean:
	rm -rf .pytest_cache __pycache__ src/**/__pycache__ tests/__pycache__
