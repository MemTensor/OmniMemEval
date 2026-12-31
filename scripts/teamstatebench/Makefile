PYTHON ?= python
export PYTHONPATH := src
TIMELINE ?= team_update/click-11

.PHONY: check test demo

check:
	$(PYTHON) -m teamstatebench check

test:
	$(PYTHON) -m pytest tests -q -p no:cacheprovider

demo:
	$(PYTHON) examples/inspect_timeline.py $(TIMELINE)
	$(PYTHON) -m teamstatebench dryrun --memory bm25 --timelines $(TIMELINE)

.PHONY: verify
verify: check test
	@$(PYTHON) -m teamstatebench paper plan
	@$(PYTHON) scripts/offline_replay.py
