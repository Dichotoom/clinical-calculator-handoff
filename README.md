# Mapping and Moving the Handoff Between Language Models and Clinical Calculators

Results reproduction supplement for our HEALTHINF 2027 paper.

## Run on a CPU

With Python 3.11–3.13, run these commands from this directory.

```sh
python -m pip install -r requirements.txt
python -X utf8 reproduce.py
```

The script checks the data hashes and reproduces Tables 1–3, the counts in Figure 2, and the additional numerical analyses using the included scored records. It prints a pass message after checking the displayed numbers against a verification fixture. Add `--json` for machine-readable output.

| Evaluation | Cases | Calculators |
|---|---:|---:|
| Table 1, aligned C0–C3 | 987 | 51 |
| Table 2, matched direct and scratchpad | 246 | 51 |
| Table 3 and Figure 2, frozen adaptation test | 1,040 | 52 |

The analyses use case-level scores from the original evaluation. Model inference, response scoring, and training are outside the scope of this supplement.

For the SFT–GRPO comparison, the script recomputes the point estimates and reads the published confidence bounds from [the archived intervals](data/historical_intervals.json).

## Benchmark attribution

The benchmark is maintained by Nikhil Khandekar and collaborators under CC BY-SA 4.0. The released records contain study-specific scores and cohort flags derived from it. [Benchmark source](https://github.com/nikhilk7153/MedCalc-Bench-Verified) · [Benchmark paper](https://proceedings.neurips.cc/paper_files/paper/2024/hash/99e81750f3fdfcaf9613db2dbf4bd623-Abstract-Datasets_and_Benchmarks_Track.html) · [Benchmark license](https://creativecommons.org/licenses/by-sa/4.0/legalcode)
