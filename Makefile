.PHONY: install install-ml sample lint format demo demo-telegram dashboard check-models replay-check \
	precompute-birdnet precompute-speciesnet parse-speciesnet calibrate recorder notebook \
	simulate-absence chlorophyll evaluate-water thermal evaluate-thermal compare-forecasters

install:
	uv sync

install-ml:
	uv sync --extra ml

sample:
	uv run eco ingest --start 2023-01-01 --end 2023-06-30 --save-sample

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff check --fix .
	uv run ruff format .

demo:
	uv run eco demo

demo-telegram:
	uv run eco demo --telegram

dashboard:
	uv run eco dashboard --demo

check-models:
	uv run --extra ml python scripts/check_models.py

replay-check:
	uv run python scripts/check_replay_2020.py

# модели считаются один раз, результат лежит в data/sample/precomputed
precompute-birdnet:
	uv run --extra ml python scripts/precompute_birdnet.py

precompute-speciesnet:
	uv run --extra ml python scripts/precompute_speciesnet.py

parse-speciesnet:
	uv run python scripts/parse_speciesnet.py

calibrate:
	uv run python scripts/calibrate_birdnet.py

recorder:
	uv run python scripts/build_recorder.py

SEASONS ?= 100
simulate-absence:
	uv run python scripts/simulate_absence.py $(SEASONS)

chlorophyll:
	uv run python scripts/fetch_chlorophyll.py

evaluate-water:
	uv run python scripts/evaluate_water_rule.py

thermal:
	uv run --extra geo python scripts/fetch_thermal.py

evaluate-thermal:
	uv run python scripts/evaluate_thermal_rule.py

compare-forecasters:
	uv run --extra ml python scripts/compare_forecasters.py

notebook:
	uv run --group notebook jupyter nbconvert --to notebook --execute --inplace \
		notebooks/threshold_calibration.ipynb
