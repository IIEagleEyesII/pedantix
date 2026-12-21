"""Agent d'exemple : montre l'interface attendue par evaluer.py, et joue au hasard.

À chaque manche, il propose k mots tirés au hasard parmi les mots des introductions de la
base qui ont la longueur d'un mot encore caché. Il ne tient compte ni des mots révélés, ni
des propositions proches, et ne fait aucune recherche dans la base. Il perd donc presque
toutes ses parties. Sans base (evaluer.py sans --base), il n'a aucun mot à proposer.
"""
import random
import re
from collections import defaultdict

# Mots d'au moins 2 lettres (ceux d'une lettre sont révélés d'office), sans chiffres
WORD_RE = re.compile(r"[^\W\d_]{2,}")


class Agent:
    def __init__(self, base):
        # Chargement des modèles et précalculs : une seule fois, avant toutes les parties.
        # Ici, les mots des introductions de la base (en minuscules), rangés par longueur.
        # Aucun article n'est masqué pendant __init__ : en validation, ces mots comprennent
        # aussi ceux de l'article joué. C'est sans effet sur un tirage au hasard ; un agent qui
        # construit ses propres index doit, lui, filtrer leurs résultats avec base.visible(i).
        words = defaultdict(set)
        for _, passage in base:
            if passage["section"] is None:          # passage de l'introduction d'un article
                for word in WORD_RE.findall(passage["text"]):
                    words[len(word)].add(word.lower())
        # Listes triées : l'ordre d'un ensemble change d'une exécution à l'autre, et le tirage
        # ne serait pas reproductible
        self.words = {length: sorted(ws) for length, ws in words.items()}
        self.rng = random.Random(0)

    def new_game(self):
        # Début d'une partie (facultatif). Ici, la graine du tirage est remise à zéro : le
        # résultat d'une partie ne dépend ni de l'ordre des parties, ni de --workers.
        self.rng = random.Random(0)

    def next_guesses(self, state, k):
        proposed = {answer["word"] for r in state["history"] for answer in r["answers"]}
        # Longueur de chaque mot caché : une longueur fréquente est tirée plus souvent
        lengths = [t["length"] for t in state["tokens"] if t["type"] == "word" and "length" in t]
        lengths = [n for n in lengths if n in self.words]
        guesses = []
        # Un mot tiré peut déjà avoir été proposé : on en tire un autre, 10 k fois au plus
        for _ in range(10 * k):
            if len(guesses) == k or not lengths:
                break
            word = self.rng.choice(self.words[self.rng.choice(lengths)])
            if word not in proposed and word not in guesses:
                guesses.append(word)
        return guesses
