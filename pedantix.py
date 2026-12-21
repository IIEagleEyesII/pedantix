#!/usr/bin/env python3
"""Moteur de jeu similaire à Pédantix (https://pedantix.certitudes.org/).

Le jeu consiste à deviner un article de Wikipédia dont l'introduction est masquée.
Chaque mot caché apparaît comme une case dont on voit la longueur. Sont visibles dès le
début : la ponctuation, les mots vides ("stop words" : le, de, et...), les mots d'une
lettre, les mots qui contiennent un chiffre (nombres, dates) et les mots sans lettre latine
(grec, cyrillique...). À chaque manche, l'agent propose au plus k mots :
- une proposition exacte (sans tenir compte de la casse ni des accents) révèle
  toutes les occurrences du mot ;
- une proposition qui a le même lemme (spaCy) que des mots cachés révèle ces mots tels
  qu'ils sont écrits dans le texte, marqués "même lemme" ("née" révèle "né") ;
- dans tous les cas, la proposition s'affiche aussi dans chaque case encore cachée dont
  le mot lui est assez proche, avec un niveau de proximité (froid, tiède, chaud, brûlant)
  calculé avec un modèle réservé au moteur ; chaque case garde sa meilleure proposition.

La partie est gagnée quand tous les mots du titre (hors parenthèse de désambiguïsation et
mots vides) sont trouvés : proposés, ou révélés dans l'introduction (sous la même forme ou
sous une forme de même lemme). Un mot du titre absent de l'introduction doit être proposé.

Usage (sous Windows, python au lieu de python3) :
    python3 pedantix.py                 # partie interactive sur un article d'exemples.json
    python3 pedantix.py 2 --k 5         # troisième article, 5 mots par manche
    python3 pedantix.py --no-proximity  # sans modèle de proximité

L'agent ne reçoit que game.state() (par l'évaluateur, voir evaluer.py), un dictionnaire
sérialisable en JSON qui ne contient aucune information secrète.
"""
import argparse
import functools
import json
import os
import re
import sys
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent

# Un mot est une suite maximale de lettres (accents compris) et de chiffres ;
# tout le reste (espaces, ponctuation, apostrophes, traits d'union) est visible.
WORD_RE = re.compile(r"[^\W_]+")

# Mots vides révélés d'office (en minuscules, avec leurs accents : "ne" est un mot vide,
# mais pas "né").
STOP_WORDS = set("""
le la les l un une des de du d au aux à et ou ni mais donc or car
c j m t
en dans par pour sur sous avec sans entre vers chez
ce cet cette ces se s qui que qu dont où y
il elle ils elles on lui leur leurs son sa ses
ne n pas plus
est sont a ont ait aient été eu était étaient avait avaient fut furent être avoir
""".split())


def revealed_from_start(word):
    """Mots révélés d'office : mots vides (voir STOP_WORDS), mots d'une seule lettre,
    nombres (années, dates...) et mots sans lettre latine (grec, cyrillique...)."""
    return (word.lower() in STOP_WORDS
            or len(word) == 1
            or any(ch.isdigit() for ch in word)
            or not any(ch.isalpha() and "LATIN" in unicodedata.name(ch, "") for ch in word))


# Modèle de proximité du moteur : les 200 000 mots les plus fréquents du fastText français de
# Common Crawl (cc.fr.300). Interdit dans l'agent.
DEFAULT_PROXIMITY_MODEL = HERE / "data" / "modeles" / "cc.fr.300.200k.bin"

# Niveaux de proximité : (nom, seuil minimal de similarité cosinus), du plus froid au plus
# chaud. En dessous du premier seuil, rien n'est affiché.
DEFAULT_LEVELS = [("froid", 0.40), ("tiède", 0.50), ("chaud", 0.60), ("brûlant", 0.70)]


# Couleurs du terminal (256 couleurs) pour les niveaux de proximité, du jaune au rouge.
# Uniquement pour l'affichage.
LEVEL_COLORS = [226, 214, 202, 196]
FOUND_COLOR = 40  # Vert pour les mots trouvés (forme exacte ou même lemme).


def colorize(text, color):
    return f"\033[1;38;5;{color}m{text}\033[0m"


def utf8_output():
    """Sorties standard en UTF-8. Sous Windows, une sortie redirigée vers un fichier est sinon
    en cp1252, qui n'a ni "█" ni beaucoup de lettres des titres (Łódź...)."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure") and (stream.encoding or "").lower().replace("-", "") != "utf8":
            stream.reconfigure(encoding="utf-8")


@functools.lru_cache(maxsize=None)
def terminal_colors():
    """Le terminal affiche-t-il les couleurs (codes ANSI) ? Sous Windows, les active d'abord."""
    if not sys.stdout.isatty():
        return False
    if os.name != "nt":
        return True
    try:
        import ctypes
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetStdHandle(-11)            # sortie standard
        mode = ctypes.c_uint32()
        return bool(kernel32.GetConsoleMode(handle, ctypes.byref(mode))
                    and kernel32.SetConsoleMode(handle, mode.value | 0x0004))   # codes ANSI
    except Exception:
        return False


def normalize(word):
    """Minuscules, sans accents, ligatures œ et æ développées."""
    word = word.lower().replace("œ", "oe").replace("æ", "ae")
    decomposed = unicodedata.normalize("NFD", word)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def split_title(title):
    """Mots du titre à trouver : sans la parenthèse de désambiguïsation ni les mots vides."""
    title = re.sub(r"\s*\([^)]*\)\s*$", "", title)
    return [w for w in WORD_RE.findall(title) if w.lower() not in STOP_WORDS]


class Word2VecProximity:
    """Similarité cosinus entre deux mots avec un modèle word2vec (None si un mot est inconnu).
    Un mot absent du vocabulaire est cherché en minuscules, puis sans tenir compte des accents
    ni de la casse ("ecole" donne "école", "bonaparte" donne "Bonaparte")."""

    def __init__(self, path):
        from gensim.models import KeyedVectors
        self.model = KeyedVectors.load_word2vec_format(str(path), binary=True)
        # Forme normalisée -> mot le plus fréquent du vocabulaire qui a cette forme
        # (le vocabulaire est trié du plus fréquent au moins fréquent).
        self.accented = {}
        for word in self.model.index_to_key:
            self.accented.setdefault(normalize(word), word)

    def restore(self, word):
        """Mot du vocabulaire correspondant à word (None s'il n'y en a pas)."""
        for w in (word, word.lower()):
            if w in self.model.key_to_index:
                return w
        return self.accented.get(normalize(word))

    def __call__(self, a, b):
        a, b = self.restore(a), self.restore(b)
        if a is None or b is None:
            return None
        return float(self.model.similarity(a, b))


class Game:
    """Une partie sur un article (titre et introduction).
    - nlp : modèle spaCy, pour les lemmes ;
    - proximity : fonction (mot, mot) -> similarité, ou None si un mot est inconnu (par exemple
      Word2VecProximity) ; sans elle, pas de proximité. Sa méthode restore, si elle existe,
      sert à retrouver les accents des propositions ;
    - k : nombre maximal de mots par manche ; max_rounds : plafond de manches ;
    - levels : niveaux de proximité (voir DEFAULT_LEVELS)."""

    def __init__(self, title, intro, nlp, proximity=None, k=10, max_rounds=50, levels=DEFAULT_LEVELS):
        self.title = title
        self.nlp = nlp
        self.proximity = proximity
        self.k = k
        self.max_rounds = max_rounds
        self.levels = levels
        self.round = 0
        self.history = []
        self.guessed = set()  # formes normalisées déjà proposées

        # Découpage de l'introduction en séparateurs visibles et en mots
        self.tokens = []
        pos = 0
        for m in WORD_RE.finditer(intro):
            if m.start() > pos:
                self.tokens.append({"word": False, "text": intro[pos:m.start()]})
            word = m.group()
            self.tokens.append({"word": True, "text": word, "start": m.start(), "end": m.end(),
                                "norm": normalize(word), "status": None, "near": None})
            pos = m.end()
        if pos < len(intro):
            self.tokens.append({"word": False, "text": intro[pos:]})
        self.words = [t for t in self.tokens if t["word"]]

        # Formes qui permettent de trouver chaque mot : la forme normalisée, son lemme en
        # contexte (spaCy sur toute l'introduction) et son lemme hors contexte (qui
        # rattrape certaines erreurs, par exemple "chimiste" lemmatisé en "chimist" en contexte).
        # La proximité est calculée à la fois sur le mot et sur ses lemmes.
        context_lemmas = self._context_lemmas(intro)
        isolated = self._isolated_lemmas({t["text"] for t in self.words})
        for t in self.words:
            lemmas = {isolated[t["text"]], context_lemmas.get(t["start"])} - {None}
            t["forms"] = {t["norm"]} | {normalize(lemma) for lemma in lemmas}
            t["prox_words"] = {t["text"]} | lemmas
            if revealed_from_start(t["text"]):
                t["status"] = "d'office"

        self.title_words = split_title(title)

    # ------------------------------------------------------------------ lemmes
    def _context_lemmas(self, intro):
        """Lemme (en minuscules) de chaque mot, indexé par sa position, quand spaCy découpe
        le mot de la même façon (sinon, par exemple pour "Jean-Paul", pas de lemme)."""
        lemmas = {}
        by_start = {t["start"]: t for t in self.words}
        for tok in self.nlp(intro):
            t = by_start.get(tok.idx)
            if t is not None and normalize(tok.text) == t["norm"]:
                lemmas[tok.idx] = tok.lemma_.lower()
        return lemmas

    def _isolated_lemmas(self, words):
        """Lemme (en minuscules) de chaque mot, calculé sur le mot seul."""
        words = sorted(words)
        return {w: doc[0].lemma_.lower() if len(doc) else w.lower()
                for w, doc in zip(words, self.nlp.pipe(words))}

    # ------------------------------------------------------------------ jeu
    def _found(self):
        """Formes normalisées trouvées : propositions, et mots révélés avec leurs lemmes."""
        found = set(self.guessed)
        for t in self.words:
            if t["status"]:
                found |= t["forms"]
        return found

    @property
    def won(self):
        found = self._found()
        return all(normalize(w) in found for w in self.title_words)

    @property
    def over(self):
        return self.won or self.round >= self.max_rounds

    def level(self, similarity):
        """Nom du niveau atteint par une similarité (None : sous le premier seuil, ou inconnue)."""
        if similarity is None:
            return None
        reached = [name for name, threshold in self.levels if similarity >= threshold]
        return reached[-1] if reached else None

    def play_round(self, guesses):
        """Joue une manche : au plus k mots (liste de chaînes), traités dans l'ordre. Renvoie la
        réponse à chaque mot ; les mots qui suivent une victoire ne sont pas joués.
        Réponses : {"word": mot, "result": r, ...} où r vaut
        - "exact" ou "même lemme", avec "revealed" (nombre de mots révélés) et "level" (niveau
          de proximité atteint dans les autres cases, ou None) ;
        - "proche", avec "level" ;
        - "rien", "déjà proposé" ou "invalide"."""
        if self.over:
            raise RuntimeError("La partie est terminée.")
        if isinstance(guesses, str):
            raise TypeError("play_round attend une liste de mots, pas une chaîne.")
        guesses = list(guesses)[: self.k]
        # Variantes de chaque proposition : telle quelle, et avec ses accents retrouvés dans le
        # vocabulaire du modèle de proximité ("ecoles" donne aussi "écoles"), pour que les
        # lemmes fonctionnent même sans accents.
        restore = getattr(self.proximity, "restore", None)
        variants = {}
        for g in guesses:
            if isinstance(g, str) and WORD_RE.fullmatch(g):
                variants[g] = {g} | ({restore(g)} - {None} if restore else set())
        lemmas = self._isolated_lemmas(set().union(*variants.values()) if variants else set())
        answers = []
        for guess in guesses:
            # Mots qui représentent la proposition : ses variantes et leurs lemmes
            forms = variants.get(guess, ()) if isinstance(guess, str) else ()
            words = set(forms) | {lemmas[v] for v in forms}
            answers.append(self._play_word(guess, words))
            if self.won:
                break
        self.round += 1
        self.history.append({"round": self.round, "answers": answers})
        return answers

    def _play_word(self, guess, guess_words):
        if not isinstance(guess, str) or not WORD_RE.fullmatch(guess):
            return {"word": guess, "result": "invalide"}
        norm = normalize(guess)
        if norm in self.guessed:
            return {"word": guess, "result": "déjà proposé"}
        self.guessed.add(norm)

        hidden = [t for t in self.words if t["status"] is None]
        exact = [t for t in hidden if t["norm"] == norm]
        for t in exact:
            t["status"] = "exact"
        forms = {norm} | {normalize(w) for w in guess_words}
        close = [t for t in hidden if t["status"] is None and t["forms"] & forms]
        for t in close:
            t["status"] = "même lemme"
        # Proximité avec les cases encore cachées, même si la proposition a révélé des mots
        best = self._update_near(guess, guess_words)
        if exact or close:
            result = "exact" if exact else "même lemme"
            return {"word": guess, "result": result, "revealed": len(exact) + len(close),
                    "level": self.level(best)}
        if best is None:
            return {"word": guess, "result": "rien"}
        return {"word": guess, "result": "proche", "level": self.level(best)}

    def _update_near(self, guess, guess_words):
        """Met à jour la meilleure proposition proche de chaque case cachée ; renvoie la meilleure
        similarité atteinte au-dessus du premier seuil (None s'il n'y en a pas)."""
        best = None
        if self.proximity is not None:
            similarities = {}
            for t in self.words:
                if t["status"] is not None:
                    continue
                if t["norm"] not in similarities:
                    # Meilleure similarité entre les formes de la proposition et celles du
                    # mot caché (mots et lemmes : "savants" profite de "savant")
                    sims = [self.proximity(a, b) for a in guess_words for b in t["prox_words"]]
                    sims = [x for x in sims if x is not None]
                    similarities[t["norm"]] = max(sims) if sims else None
                sim = similarities[t["norm"]]
                if self.level(sim) is None:
                    continue
                if t["near"] is None or sim > t["near"][1]:
                    t["near"] = (guess, sim)
                best = sim if best is None else max(best, sim)
        return best

    # ------------------------------------------------------------------ affichage
    def state(self):
        """État visible par l'agent (sérialisable en JSON, sans information secrète)."""
        def word_state(t):
            if t["status"]:
                return {"type": "word", "text": t["text"], "status": t["status"]}
            near = None
            if t["near"]:
                near = {"word": t["near"][0], "level": self.level(t["near"][1])}
            return {"type": "word", "length": len(t["text"]), "near": near}

        found = self._found()
        title = [{"type": "word", "text": w} if normalize(w) in found else {"type": "word", "length": len(w)}
                 for w in self.title_words]
        return {
            "k": self.k,
            "round": self.round,
            "max_rounds": self.max_rounds,
            "won": self.won,
            "over": self.over,
            "title": title,
            "tokens": [word_state(t) if t["word"] else {"type": "sep", "text": t["text"]} for t in self.tokens],
            "history": self.history,
        }

    def level_color(self, level):
        """Couleur d'un niveau : du jaune (le plus froid) au rouge (le plus chaud)."""
        names = [name for name, _ in self.levels]
        i = names.index(level)
        return LEVEL_COLORS[round(i * (len(LEVEL_COLORS) - 1) / max(len(names) - 1, 1))]

    def render(self, reveal=False, color=False):
        """Texte pour un humain : cases en █, meilleure proposition proche entre crochets.
        En couleur, les mots trouvés sont verts et les propositions proches vont
        du jaune au rouge selon leur niveau."""
        parts = []
        for t in self.tokens:
            if color and t.get("status") in ("exact", "même lemme"):
                parts.append(colorize(t["text"], FOUND_COLOR))
            elif not t["word"] or t["status"] or reveal:
                parts.append(t["text"])
            elif t["near"]:
                word, level = t["near"][0], self.level(t["near"][1])
                parts.append(f"[{colorize(word, self.level_color(level))}]" if color else f"[{word}:{level}]")
            else:
                parts.append("█" * len(t["text"]))
        found = self._found()
        automatic = {form for t in self.words if t["status"] == "d'office" for form in t["forms"]}

        def title_word(w):
            norm = normalize(w)
            if norm in found:
                return colorize(w, FOUND_COLOR) if color and norm not in automatic else w
            return w if reveal else "█" * len(w)

        title = " ".join(title_word(w) for w in self.title_words)
        text = f"Titre : {title}\n\n" + "".join(parts)
        if color and not reveal:
            legend = " ".join(colorize(name, self.level_color(name)) for name, _ in self.levels)
            text = f"Proximité : {legend}\n" + text
        return text


def main():
    parser = argparse.ArgumentParser(description="Partie de Pédantix dans le terminal.")
    parser.add_argument("article", nargs="?", type=int, default=0, help="numéro de l'article dans exemples.json")
    parser.add_argument("--k", type=int, default=10, help="nombre maximal de mots par manche")
    parser.add_argument("--max-rounds", type=int, default=50, help="plafond de manches")
    parser.add_argument("--no-proximity", action="store_true", help="jouer sans modèle de proximité")
    parser.add_argument("--no-color", action="store_true", help="affichage sans couleurs")
    args = parser.parse_args()
    utf8_output()

    import spacy
    articles = json.loads((HERE / "exemples.json").read_text(encoding="utf-8"))["articles"]
    if not 0 <= args.article < len(articles):
        parser.error(f"numéro d'article entre 0 et {len(articles) - 1}")
    article = articles[args.article]
    proximity = None
    if not args.no_proximity:
        if DEFAULT_PROXIMITY_MODEL.exists():
            print("Chargement du modèle de proximité (fastText cc.fr.300)...")
            proximity = Word2VecProximity(DEFAULT_PROXIMITY_MODEL)
        else:
            print(f"Modèle de proximité introuvable ({DEFAULT_PROXIMITY_MODEL}) : partie sans proximité.")
    game = Game(article["title"], article["intro"], spacy.load("fr_core_news_md"), proximity,
                k=args.k, max_rounds=args.max_rounds)

    color = terminal_colors() and not args.no_color
    while not game.over:
        print("\n" + game.render(color=color) + "\n")
        try:
            line = input(f"Manche {game.round + 1}, jusqu'à {game.k} mots : ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line.strip():                    # ligne vide : pas de manche jouée
            continue
        for answer in game.play_round(re.split(r"[\s,;]+", line.strip())):
            print("  ", answer)
    print("\n" + game.render(reveal=True, color=color))
    rounds = f"{game.round} manche{'s' if game.round > 1 else ''}"
    print(f"\nGagné en {rounds} !" if game.won else f"\nPerdu. C'était : {game.title}")


if __name__ == "__main__":
    main()
