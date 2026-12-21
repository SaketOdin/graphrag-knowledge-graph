.PHONY: install lint test eval eval-rules eval-live demo run up down

install:
	pip install -e ".[dev]"

lint:
	ruff check . && mypy gkg evals tests

test:
	pytest -q

eval:
	python -m evals.run_eval --out evals/results/offline.json

eval-rules:  ## ablation: weaker rule-based extraction
	python -m evals.run_eval --extractor rules --out evals/results/rules.json

eval-live:  ## costs money: real Claude extraction + answering
	python -m evals.run_eval --live --out evals/results/live.json

demo:
	gkg ask "Which teams depend on LedgerCore, directly or indirectly?" --mode all

run:
	uvicorn gkg.main:app --reload

up:
	docker compose up --build -d

down:
	docker compose down -v
