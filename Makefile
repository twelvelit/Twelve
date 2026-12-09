.PHONY: run test scan snapshot ai ai-analyze brain brain-status brain-train brain-evolve brain-audit brain-backup brain-restore bench clean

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

brain: brain-status

brain-status:
	python3 -m twelve.cli brain-status

brain-train:
	python3 -m twelve.cli brain-train --epochs 24

brain-evolve:
	python3 -m twelve.cli brain-evolve --generations 3 --population 5

brain-audit:
	python3 -m twelve.cli brain-audit

brain-backup:
	python3 -m twelve.cli brain-backup --label "manual checkpoint"

brain-restore:
	python3 -m twelve.cli brain-restore golden_base

bench:
	python3 tests/benchmark_vs_llm.py --llm-samples 24

clean:
	rm -rf .twelve
