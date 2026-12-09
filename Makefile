.PHONY: run test scan snapshot ai ai-analyze clean

run:
	python3 -m twelve.cli serve

test:
	python3 -m unittest discover -s tests -v

scan:
	python3 -m twelve.cli scan --root . --max-depth 3 --max-entries 600

snapshot:
	python3 -m twelve.cli snapshot --root . --max-depth 3 --max-entries 600

ai:
	python3 -m twelve.cli ai-status

ai-analyze:
	python3 -m twelve.cli analyze --goal recon --max-hypotheses 8

clean:
	rm -rf .twelve
