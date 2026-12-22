"""Local inspection only. Do not submit with the agent."""
import argparse

from base import Base
from AtoiniNya.agent import Agent


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect article clusters and information gain.")
    parser.add_argument("--cluster", type=int, help="Only show this cluster ID")
    parser.add_argument("--limit", type=int, help="Maximum number of titles per cluster")
    parser.add_argument("--ranking", action="store_true", help="Show the global top 50 instead")
    args = parser.parse_args()
    agent = Agent(Base.load("data/base"))
    if args.ranking:
        agent.display_lemma_by_IG()
    else:
        agent.display_clusters(cluster_id=args.cluster, limit=args.limit)
