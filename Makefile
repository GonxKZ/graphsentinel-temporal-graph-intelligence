# The CI gives these same orders, so what passes here passes there.

SHELL := bash
.SHELLFLAGS := -eu -o pipefail -c
.DEFAULT_GOAL := help

RUN := uv run --no-sync
TOOL := docker compose --file .github/tools/compose.yaml run --rm
TRIVY := $(TOOL) trivy --ignorefile .github/trivyignore.yaml

export REPOSITORY := $(CURDIR)
export GIT_FOLDER := $(shell git rev-parse --path-format=absolute --git-common-dir)

.PHONY: help
help: ## Show this list
	@awk -F ':.*## ' '/^[a-z-]+:.*## / { printf "%-18s%s\n", $$1, $$2 }' $(MAKEFILE_LIST)

.PHONY: setup
setup: ## Install the project with its tools and PyTorch for the processor
	uv sync --locked --extra cpu --extra service --all-groups

.PHONY: demo
demo: ## Learn from synthetic operations, score new ones and explain an alert
	$(RUN) graphsentinel demo

.PHONY: check
check: lint types test tables ## What has to pass before a push

.PHONY: format
format: ## Write the code as Ruff wants it
	$(RUN) ruff check --fix .
	$(RUN) ruff format .

.PHONY: lint
lint: ## Look at the rules, the format and the lockfile
	uv lock --check
	$(RUN) ruff check .
	$(RUN) ruff format --check .

.PHONY: types
types: ## Check the types with Pyright in its strict mode
	$(RUN) pyright

.PHONY: test
test: ## Run the tests that need neither Docker nor a GPU, and tell which lines they do not reach
	$(RUN) pytest --cov --cov-report=term-missing:skip-covered

.PHONY: tables
tables: ## Look for tables and figures of the documents that do not say what results/ says
	$(RUN) graphsentinel report --check

.PHONY: experiments
experiments: ## Run the small experiments, or go on with them, and leave their results in build/
	$(RUN) graphsentinel experiments run experiments/smoke/*.toml --results build/results

.PHONY: package
package: ## Build the package and run its demonstration in an empty environment
	rm -rf dist
	uv build
	uv run --isolated --no-project --with dist/*.whl graphsentinel demo

.PHONY: image
image: export GRAPHSENTINEL_COMMIT = $(shell git describe --always --abbrev=40 --dirty --exclude '*')
image: ## Build the image, which has no Git to ask from which commit it comes
	docker compose build

.PHONY: integration
integration: ## Run the tests that need Docker
	$(RUN) pytest -m docker

.PHONY: security
security: secrets code advisories licenses workflows image-advisories ## Everything below

.PHONY: secrets
secrets: ## Look for keys, data and models in the whole history
	$(TOOL) gitleaks git --no-banner --redact .
	python3 -I .github/scripts/reject_data.py

.PHONY: code
code: ## Look for dangerous code
# Ruff already applies what Bandit calls low, and without --exclude it skips .github, which begins like .git.
	$(RUN) bandit --quiet --severity-level medium --exclude __pycache__ --recursive src .github/scripts
	$(TOOL) semgrep semgrep scan --quiet --error \
	  --config p/python --config p/security-audit --config p/dockerfile --config p/github-actions

.PHONY: advisories
advisories: ## Look for known faults in what is installed, and for unsafe settings
	mkdir -p build
# PyPI does not know the versions that end in +cpu, nor pyg-lib, which only the tests use.
	uv export --locked --quiet --all-groups --extra cpu --extra service --no-emit-project --no-emit-package pyg-lib \
	  --no-hashes | sed 's/+cpu//' > build/requirements.txt
	sed -n 's/^  - id: \(CVE-.*\)/--ignore-vuln \1/p' .github/trivyignore.yaml | \
	  xargs $(RUN) pip-audit --strict --no-deps --disable-pip --requirement build/requirements.txt
	$(TRIVY) fs --quiet --table-mode detailed --scanners vuln,misconfig --include-dev-deps --skip-dirs .venv --exit-code 1 .

.PHONY: licenses
licenses: ## Look for licenses that nobody has read
	mkdir -p build
	$(RUN) pip-licenses --output-file build/licenses.txt

.PHONY: workflows
workflows: ## Look for faults in the workflows and in the Dockerfile
	$(TOOL) actionlint -color .github/workflows/*.yml
	$(TOOL) hadolint hadolint Dockerfile
	$(RUN) zizmor .github

.PHONY: image-advisories
image-advisories: image ## Look for known faults in the image, if somebody has fixed them
	mkdir -p build
	docker save --output build/image.tar graphsentinel
	$(TRIVY) image --quiet --table-mode detailed --ignore-unfixed --exit-code 1 --input build/image.tar
	rm build/image.tar
