PYTHON ?= python

.PHONY: install run run-mock validate test clean

install:
	$(PYTHON) -m pip install -r requirements.txt

run:
	$(PYTHON) main.py --tickets tickets.json --schema label_schema.json

run-mock:
	$(PYTHON) main.py --tickets tickets.json --schema label_schema.json --provider mock

validate:
	$(PYTHON) validate.py

test:
	$(PYTHON) -m pytest -q

clean:
	rm -rf outputs
