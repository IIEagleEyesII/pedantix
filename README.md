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

## Agent progress

`AtoiniNya/agent.py` extracts lemmas with spaCy, counts document frequencies, averages E5 passage embeddings for each introduction and groups the normalized article vectors into 50 clusters using K-means.

Guess selection is still under development. The current `next_guesses` method references the starter agent's `self.words`, which the new initializer no longer creates. Use `agent_exemple.py` for a playable baseline.
