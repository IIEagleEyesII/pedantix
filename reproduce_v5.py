"""Reproduce local validation runs. Run from the course pedantix directory.

    python reproduce_v5.py development --output development.json
    python reproduce_v5.py additional --output additional.json
    python reproduce_v5.py confirmation --output confirmation.json
    python reproduce_v5.py development --without-windows --output control.json

Use --agent AtoiniNya/agent_v44.py to reproduce the V4.4 comparison.

This offline driver samples the supplied validation pages for the evaluator.
Only the evaluator loads the proximity model.
The submitted agent does not import this script. No data are bundled.
Use --without-windows to test the rank-fusion control. Use --agent to run
a different agent from the development repository on exactly the same sample.

Sources: [1] UMONS, Défi 3 (2026–27), evaluer.py, pedantix.py and course samples.
         [5] https://github.com/IIEagleEyesII/pedantix.git (commit e7e6ed1).
Prepared by the Atoini / Nya team with ChatGPT and Codex assistance.
"""

import argparse
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile


def select_articles(split, load_articles):
    examples = load_articles("exemples.json")
    development = load_articles("data/validation.json", sample=100, seed=0)
    if split == "development":
        return examples + development

    # An exploratory run had already used this seed-0 sample of 250.
    previous = load_articles("data/validation.json", sample=250, seed=0)
    used = {a["pageid"] for a in examples + development + previous}
    pool = [a for a in load_articles("data/validation.json") if a["pageid"] not in used]
    pool.sort(key=lambda a: a["pageid"])
    additional = random.Random(44).sample(pool, 300)
    if split == "additional":
        return additional
    # Drawn only after selecting the final agent. No further tuning on this set.
    used.update(a["pageid"] for a in additional)
    remaining = [a for a in pool if a["pageid"] not in used]
    return random.Random(20261227).sample(remaining, 300)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("split", choices=["development", "additional", "confirmation"])
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument("--agent", type=Path, default=Path(__file__).parent / "AtoiniNya" / "agent_v5.py")
    variant.add_argument("--without-windows", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output filename.")
    if not Path("evaluer.py").is_file() or not Path("data/base").is_dir():
        parser.error("Run from the course directory containing evaluer.py and data/base.")
    from evaluer import load_articles
    from pedantix import split_title

    articles = select_articles(args.split, load_articles)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "articles.json"
        path.write_text(json.dumps({"articles": articles}, ensure_ascii=False), encoding="utf-8")
        agent_path = args.agent.resolve()
        if args.without_windows:
            # The evaluator imports the file as a module, then instantiates Agent.
            # Disable just this one switch in a temporary, standalone copy.
            source = agent_path.read_text(encoding="utf-8")
            agent_path = Path(tmp) / "control.py"
            agent_path.write_text(source + "\nAgent.USE_TITLE_WINDOWS = False\n", encoding="utf-8")
        subprocess.run([
            sys.executable, "evaluer.py", str(agent_path),
            "--articles", str(path), "--base", "data/base", "--workers", "1",
            "--threads", "2", "--output", str(args.output),
        ], check=True)

    outcomes = json.loads(args.output.read_text(encoding="utf-8"))["results"]
    if [a["pageid"] for a in outcomes] != [a["pageid"] for a in articles]:
        raise RuntimeError("The evaluation sample changed.")
    if args.split == "development":
        # The original runs include four examples first. Do not mix them into
        # the 100-page summary reported in the paper.
        outcomes = outcomes[4:]
    if any(r["error"] or not r["hidden_from_base"] for r in outcomes):
        raise RuntimeError("Inspect the output for evaluator errors or unmasked validation pages.")
    wins = sum(r["won"] for r in outcomes)
    score = sum(r["score"] for r in outcomes) / len(outcomes)
    print(f"{args.split} only | {wins}/{len(outcomes)} wins | mean score {score:.2f}")
    for multiple, label in [(False, "Single word"), (True, "Multiple words")]:
        group = [r for r in outcomes if (len(split_title(r["title"])) > 1) == multiple]
        print(f"{label} | {sum(r['won'] for r in group)}/{len(group)}")
    for threshold in (10, 20, 30, 40, 50):
        cumulative = sum(r["won"] and r["rounds"] <= threshold for r in outcomes)
        print(f"Through round {threshold} | {cumulative} wins")


if __name__ == "__main__":
    main()
