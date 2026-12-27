# Pédantix

A French word-guessing game and an NLP agent that tries to recover a hidden Wikipedia article title.

## Setup

Use Python 3.12 or 3.13. From the project root on macOS or Linux, run

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Play the first example without the proximity model using

```sh
python pedantix.py --no-proximity
```

## Local data

Keep the course-provided `data/` directory in the project root. It is excluded from Git. The article base uses `data/base/passages.jsonl` and `data/base/embeddings.npy`. The game loads its proximity model from `data/modeles/`. The validation set is `data/validation.json`.

With the data in place, run `python pedantix.py` to play with proximity hints or `python test_agent.py` to run the agent's initialization and print diagnostics.

## V5 agent

`AtoiniNya/agent_v5.py` is the standalone submission agent. It combines Bayesian topic updates with two retrieval rankings, one for introductions and one for passages. It also searches visible passages for candidate titles that match the order and lengths of missing words.

Run the unit tests and the course examples from the project root.

```sh
python -m unittest test_agent_v5
python evaluer.py AtoiniNya/agent_v5.py --articles exemples.json --base data/base
```

The validation driver uses the course evaluator and the same sampling seeds as the report. Choose a fresh output filename for each run.

```sh
python reproduce_v5.py development --output development.json
python reproduce_v5.py additional --output additional.json
python reproduce_v5.py confirmation --output confirmation.json
```

Use `--without-windows` to disable the ordered title search, or `--agent AtoiniNya/agent_v44.py` to run the earlier version on the same sample. The development summary excludes the four example games.
