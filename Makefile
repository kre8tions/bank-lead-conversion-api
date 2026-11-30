PYTHON ?= python3

.PHONY: train serve test image validate
train: ## Train (synthetic replica unless data/leads.csv exists) and save artifacts
	$(PYTHON) -m model.train

serve: ## Run the API locally with reload
	uvicorn app.main:app --reload

test: ## Run the test suite
	pytest -q

image: ## Build the Docker image
	docker build -t bank-lead-api .

validate: ## Data-quality gate (Great Expectations suite lands in Wk4)
	@echo "make validate: Great Expectations suite lands in Wk4 (see PLAN.md)"
