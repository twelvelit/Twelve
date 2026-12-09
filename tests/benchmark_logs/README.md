# Benchmark logs

Run the benchmark from the repository root:

```bash
python3 tests/benchmark_vs_llm.py
# or
make bench
```

The script writes a timestamped `bench_*.json` and `bench_*.md` pair here. It
compares the trained `oracle_exit` head with a warm local Ollama model on the
same stratified blind subset. If Ollama is not running, it still records the
brain-only measurement and exits successfully.

The current checked-in run is the baseline used by the README table. Timings
are host-specific; accuracy depends on the model and prompt, so keep the raw
JSON when comparing future runs.
