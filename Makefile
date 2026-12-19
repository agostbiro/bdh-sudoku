# This file has the commands of the project. Run `make` on the host. The scripts of the project run
# in the dev container of this folder. The README tells the order of the targets. `make` with no
# target shows the list of the targets.

DC := devcontainer exec --workspace-folder .

DATA_URL := https://huggingface.co/datasets/sapientinc/sudoku-extreme/resolve/58942f96baeb572ca3127e2a9e9c70f330783d6b/train.csv
DATA_SHA256 := 64b46674db0148e0d73a16346dadeb2b1c00824d3fca3f85b2ae7037f6b4b38e
TEST_URL := $(dir $(DATA_URL))test.csv

# Start a command in the background, in a new session. Its output goes to the end of LOG. The shell
# of make reads the command and its arguments one time. Bash gives them to setsid as "$@".
LOG := runs/monitor/output.log
background = $(DC) bash -c \
	'mkdir -p runs/monitor && setsid --fork "$$@" < /dev/null >> $(LOG) 2>&1' _ $(1)

.PHONY: help container rebuild lock data test-data split data-notebook train train-one stop \
	monitor gpu-limit score freeze freeze-analysis results results-notebook results-html \
	startup-tests tests gpu-tests interpretability-jobs interpretability-analysis \
	interpretability-notebook interpretability-y-off interpretability-y-off-summary \
	rule-copy-jobs rule-copy-analysis rule-copy-notebook backtracking backtracking-notebook \
	maze maze-notebook sat sat-notebook shared shared-notebook \
	trained trained-again trained-kinds trained-notebook \
	inner inner-again inner-shared inner-shared-again inner-answers inner-answers-again \
	inner-small inner-notebook

help: ## Show the list of the targets.
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F ':.*## ' '{printf "%-26s %s\n", $$1, $$2}'

container: ## Make the dev container and install the packages.
	devcontainer up --workspace-folder . --frozen-lockfile

rebuild: ## Remove the old container of this folder and make a new one.
	devcontainer up --workspace-folder . --remove-existing-container --frozen-lockfile

lock: ## Make requirements.lock again from requirements.in.
	$(DC) bash .devcontainer/lock.sh

data: ## Download train.csv into data/ and test its checksum.
	$(DC) bash -c 'mkdir -p data && cd data && \
	  curl --fail --location --output train.csv.part $(DATA_URL) && \
	  echo "$(DATA_SHA256)  train.csv.part" | sha256sum --check && mv train.csv.part train.csv'

test-data: ## After the approval of the official test, download test.csv into data/.
	$(DC) bash -c 'mkdir -p data && cd data && \
	  curl --fail --location --output test.csv.part $(TEST_URL) && mv test.csv.part test.csv'

split: ## Make the training set and the two validation sets.
	$(DC) python -m bdh_sudoku.split

data-notebook: ## Run notebook 1 and save its outputs.
	$(DC) jupyter nbconvert --to notebook --execute --inplace \
	  --ExecutePreprocessor.record_timing=False notebooks/data.ipynb

train: ## Start the training script in the background. CONFIG and USED_HOURS are optional.
	$(call background,python -m bdh_sudoku.run_training $(CONFIG) $(USED_HOURS:%=--used-hours %))

train-one: ## Run the trainer one time in the foreground, with no monitor. Give CONFIG.
	$(if $(CONFIG),,$(error Give the config file of the run in CONFIG))
	$(DC) python -m bdh_sudoku.train $(CONFIG) $(if $(RESUME),--resume)

stop: ## Stop the training script and its run.
	$(DC) pkill -f 'bdh_sudoku[.]run_training'

monitor: ## Show the status and the last messages each 30 seconds.
	$(DC) watch -n 30 \
	  'python -m json.tool runs/monitor/status.json; tail -n 5 runs/monitor/messages.log'

gpu-limit: ## Show the temperature of the GPU and its distance to the limit.
	$(DC) nvidia-smi --query-gpu=temperature.gpu,temperature.gpu.tlimit --format=csv

score: ## Start the evaluation script in the background. Give its arguments in ARGS.
	$(if $(ARGS),,$(error Give the arguments of the evaluation script in ARGS))
	$(call background,python -m bdh_sudoku.evaluate $(ARGS))

freeze: ## Freeze the official model. Give the folder of its selection score in SCORE.
	$(if $(SCORE),,$(error Give the folder of the selection score in SCORE))
	$(DC) python -m bdh_sudoku.evaluate freeze $(SCORE)

freeze-analysis: ## Save the checksums of the analysis code and the analysis of the official model.
	$(DC) python -m bdh_sudoku.results --freeze

results: ## Make the public results in results/.
	$(DC) python -m bdh_sudoku.results

results-notebook: ## Run notebook 2 and save its outputs.
	$(DC) jupyter nbconvert --to notebook --execute --inplace \
	  --ExecutePreprocessor.record_timing=False notebooks/results.ipynb

results-html: ## Make the HTML copy of notebook 2.
	$(DC) jupyter nbconvert --to html notebooks/results.ipynb

INTERPRETABILITY_JOBS := J0 J3 J4 J5 J7 J6 J1 J2 J8 J10 J9

interpretability-jobs: ## Start the GPU jobs of the interpretability study in the background. JOBS is optional.
	$(call background,python -m bdh_sudoku.interpretability.jobs $(or $(JOBS),$(INTERPRETABILITY_JOBS)))

interpretability-analysis: ## Make the summaries of the interpretability study in results/interpretability/.
	$(DC) python -m bdh_sudoku.interpretability.summary

interpretability-y-off: ## Start the exploratory GPU jobs with the silent or rare y neurons off.
	$(call background,python -m bdh_sudoku.interpretability.y_off run)

interpretability-y-off-summary: ## Make results/interpretability/y_off.json.
	$(DC) python -m bdh_sudoku.interpretability.y_off summary

interpretability-notebook: ## Run the interpretability notebook and save its outputs.
	$(DC) jupyter nbconvert --to notebook --execute --inplace \
	  --ExecutePreprocessor.record_timing=False notebooks/interpretability.ipynb

rule-copy-jobs: ## Start the trace job of the rule-based copy study in the background.
	$(call background,python -m bdh_sudoku.rule_copy.jobs)

rule-copy-analysis: ## Make the summaries of the rule-based copy study in results/rule_copy/.
	$(DC) python -m bdh_sudoku.rule_copy.summary

rule-copy-notebook: ## Run the rule-based copy notebook and save its outputs.
	$(DC) jupyter nbconvert --to notebook --execute --inplace \
	  --ExecutePreprocessor.record_timing=False notebooks/rule_copy.ipynb

backtracking: ## Run the backtracking model on all puzzles of train.csv (CPU, about 25 minutes).
	$(DC) python -m bdh_sudoku.backtracking.evaluate

backtracking-notebook: ## Run the backtracking notebook and save its outputs.
	$(DC) jupyter nbconvert --to notebook --execute --inplace \
	  --ExecutePreprocessor.record_timing=False notebooks/backtracking.ipynb

maze: ## Compare the maze model with a normal program on 222,000 mazes (CPU, about 7 minutes).
	$(DC) python -m bdh_sudoku.backtracking.maze

maze-notebook: ## Run the maze notebook and save its outputs.
	$(DC) jupyter nbconvert --to notebook --execute --inplace \
	  --ExecutePreprocessor.record_timing=False notebooks/maze.ipynb

sat: ## Compare the SAT model with a normal program on 262,000 formulas (CPU, about 8 minutes).
	$(DC) python -m bdh_sudoku.backtracking.sat

sat-notebook: ## Run the SAT notebook and save its outputs.
	$(DC) jupyter nbconvert --to notebook --execute --inplace \
	  --ExecutePreprocessor.record_timing=False notebooks/sat.ipynb

shared: ## Compare the model for three tasks with three normal programs (CPU, about 2.5 hours).
	$(DC) python -m bdh_sudoku.backtracking.shared

shared-notebook: ## Run the notebook of the model for three tasks and save its outputs.
	$(DC) jupyter nbconvert --to notebook --execute --inplace \
	  --ExecutePreprocessor.record_timing=False notebooks/shared.ipynb

trained: ## Compare the model with trained rules with three normal programs (CPU, 2.5 hours).
	$(DC) python -m bdh_sudoku.backtracking.trained

trained-again: ## Train the rules of the three tasks again (GPU, about 15 minutes), then compare.
	$(DC) python -m bdh_sudoku.backtracking.trained --train

trained-kinds: ## Train each rule with a part of the kinds of examples (GPU, about 15 minutes).
	$(DC) python -m bdh_sudoku.backtracking.trained --kinds

trained-notebook: ## Run the notebook of the trained rules and save its outputs.
	$(DC) jupyter nbconvert --to notebook --execute --inplace \
	  --ExecutePreprocessor.record_timing=False notebooks/trained.ipynb

inner: ## Compare the model with inner neurons with three programs on a sample (CPU, 12 minutes).
	$(DC) python -m bdh_sudoku.backtracking.inner

inner-again: ## Train the chains with inner neurons again (GPU, about 40 minutes), then compare.
	$(DC) python -m bdh_sudoku.backtracking.inner --train

inner-shared: ## Compare the model with the method shared in each chain with three programs (CPU, 15 minutes).
	$(DC) python -m bdh_sudoku.backtracking.inner --shared

inner-shared-again: ## Train each chain with the method shared again (GPU, about 50 minutes), then compare.
	$(DC) python -m bdh_sudoku.backtracking.inner --shared --train

inner-answers: ## Compare the model with the three chains of Sudoku trained from puzzles and answers (CPU, 15 minutes).
	$(DC) python -m bdh_sudoku.backtracking.inner --answers

inner-answers-again: ## Train each chain again, the three of Sudoku from puzzles and answers (GPU, about 70 minutes), then compare.
	$(DC) python -m bdh_sudoku.backtracking.inner --answers --train

inner-small: ## Train each chain of a small model with three seeds (GPU, about 15 minutes).
	$(DC) python -m bdh_sudoku.backtracking.inner --small

inner-notebook: ## Run the notebook of the inner neurons and save its outputs.
	$(DC) jupyter nbconvert --to notebook --execute --inplace \
	  --ExecutePreprocessor.record_timing=False notebooks/inner.ipynb

startup-tests: ## Do the startup tests.
	$(DC) python -m bdh_sudoku.startup_tests

tests: ## Do the tests that use only the CPU.
	$(DC) python -m pytest

gpu-tests: ## Do the test that uses the GPU.
	$(DC) python -m pytest -m gpu

.PHONY: part-times
part-times: ## Measure the seconds of each test file, for the parts of the tests on GitHub.
	$(DC) python -m pytest --write-part-times=tests/part_times.json
