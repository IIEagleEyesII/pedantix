#!/usr/bin/env python3
"""Évaluateur Pédantix : fait jouer un agent sur une liste d'articles et calcule son score.

Usage (sous Windows, python au lieu de python3) :
    python3 evaluer.py agent_exemple.py --articles exemples.json --base data/base
    python3 evaluer.py mon_agent.py --articles data/validation.json --base data/base --sample 100 --workers 8
    python3 evaluer.py mon_agent.py --articles data/validation.json --base data/base --sample 1 --watch

Interface de l'agent (un fichier Python qui définit une classe Agent ; les fichiers dont il a
besoin, y compris ses propres modules Python, vont dans le même dossier) :

    class Agent:
        def __init__(self, base):            # chargement des modèles, précalculs
            ...
        def new_game(self):                  # facultatif : appelé au début de chaque partie
            ...
        def next_guesses(self, state, k):    # renvoie une liste d'au plus k mots
            ...

- base est la base documentaire (voir base.py). Pendant une partie de validation, l'article
  joué y est masqué : base.search, l'itération, len(base), base.pageids et base.contains ne le
  voient plus. Un agent qui construit ses propres index doit filtrer leurs résultats avec
  base.visible(i).
- state est l'état du jeu (Game.state() dans pedantix.py), plus "time_left", le temps restant
  dans le budget de la partie, en secondes.

L'agent tourne dans un sous-processus : il ne voit jamais le moteur ni le texte caché.
Chaque worker garde le même processus d'agent d'une partie à l'autre (les modèles ne sont
chargés qu'une fois). Le chargement (__init__) n'est pas décompté du budget, mais il est limité
à 10 minutes : un index long à calculer se prépare à l'avance, dans le dossier de l'agent. Le
temps passé dans new_game et next_guesses est décompté du budget de la partie ; s'il est
dépassé, la partie est perdue et l'agent est relancé. Une exception de l'agent fait aussi perdre
la partie (sa trace complète s'affiche sur la sortie d'erreur). Une partie perdue compte pour
100 manches, soit deux fois le plafond de 50 manches : perdre coûte plus cher que gagner tard.
Les print de l'agent s'affichent aussi sur la sortie d'erreur.

Avec --watch, les parties sont jouées une par une et chaque manche s'affiche dans le terminal :
le texte tel que le voit l'agent, puis ses mots et la réponse du moteur à chacun. Une pause
(0,5 s par défaut, --watch 2 pour 2 s) permet de suivre ; elle n'est pas décomptée du budget.

L'évaluateur fonctionne sous Linux (Colab compris), macOS et Windows. Chaque worker lance son
propre agent (0,5 Go de mémoire pour la base seule, plus ses modèles) ; sous macOS et Windows, il
reçoit aussi sa propre copie des modèles du moteur (environ 1,5 Go). Avec 8 Go de mémoire, mieux
vaut s'en tenir à 1 ou 2 workers. Sans le modèle de proximité du moteur (data/modeles),
--no-proximity fait jouer sans indices de proximité. Sur une machine plus lente que celle de
l'évaluation finale, --budget donne plus de temps par partie (l'évaluation finale garde 100 s).

Chaque agent est limité à --threads threads de calcul (2 par défaut : variables d'environnement
OMP_NUM_THREADS, MKL_NUM_THREADS, OPENBLAS_NUM_THREADS, VECLIB_MAXIMUM_THREADS et
RAYON_NUM_THREADS, que PyTorch, NumPy et les tokenizers de Hugging Face respectent), pour que les
temps mesurés ne dépendent pas des autres agents qui tournent en parallèle. Avec 8 workers et
2 threads, il faut 16 threads.

Évaluation finale : l'enseignant utilise ce même évaluateur (mêmes règles, budget de 100 s,
2 threads), sous Linux, mais avec l'agent isolé :
- pas de réseau : l'agent ne peut rien télécharger ;
- l'agent tourne avec l'environnement Python de l'enseignant (versions de requirements.txt) et
  son cache de Hugging Face (modèles autorisés, déjà téléchargés) ; une bibliothèque installée en
  plus avec pip est permise, à condition de la signaler dans le rendu (voir l'énoncé), pour que
  l'enseignant l'installe ;
- il ne voit, en lecture seule, que le système, pedantix.py et base.py, la base, frWaC
  (base.FRWAC_PATH) et son propre dossier (le rendu) ; le dossier personnel est masqué, et
  l'agent ne peut écrire que dans /tmp, vide au départ.
Les fichiers dont l'agent a besoin vont donc dans son dossier, et il les lit par des chemins
relatifs à son fichier (Path(__file__).parent / "modeles") ou au dossier courant, qui est le
sien : ces chemins marchent sur votre machine comme lors de l'évaluation finale.
"""
import argparse
import importlib.util
import json
import os
import queue
import random
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent

# Règles et délai de démarrage fixes (la version de l'enseignant peut les changer)
K = 10                  # mots par manche
MAX_ROUNDS = 50         # plafond de manches
LOSS_SCORE = 100        # score d'une partie perdue
INIT_TIMEOUT = 600      # délai de démarrage de l'agent (chargement de ses modèles), en secondes


# =====================================================================================
# Côté agent : exécuté dans le sous-processus (python3 evaluer.py --run-agent ...)
# =====================================================================================

def run_agent(agent_path, base_dir):
    """Charge l'agent et répond aux messages de l'évaluateur (une ligne JSON par message)."""
    protocol = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)               # les print de l'agent partent sur la sortie d'erreur
    sys.stdout = sys.stderr

    def send(message):
        protocol.write(json.dumps(message, ensure_ascii=False) + "\n")
        protocol.flush()

    sys.path.insert(0, str(HERE))
    from base import Base
    try:
        base = Base.load(base_dir) if base_dir else Base.empty()
        sys.path.insert(1, str(Path(agent_path).resolve().parent))   # modules du dossier de l'agent
        spec = importlib.util.spec_from_file_location("agent", agent_path)
        module = importlib.util.module_from_spec(spec)
        sys.modules["agent"] = module       # nécessaire aux dataclasses et à pickle
        spec.loader.exec_module(module)
        agent = module.Agent(base)
    except Exception:
        send({"error": traceback.format_exc()})
        return
    send({"ready": True})

    for line in sys.stdin:
        try:
            message = json.loads(line)
            if message["cmd"] == "new_game":
                base._set_hidden(message["hide"])
                if hasattr(agent, "new_game"):
                    agent.new_game()
                send({"ok": True})
            elif message["cmd"] == "next":
                words = agent.next_guesses(message["state"], message["k"])
                if isinstance(words, str) or not isinstance(words, (list, tuple)) \
                        or not all(isinstance(w, str) for w in words):
                    raise TypeError(f"next_guesses doit renvoyer une liste de chaînes, pas {words!r:.200}")
                send({"words": list(words)})
            else:
                raise ValueError(f"commande inconnue : {message['cmd']!r}")
        except Exception:
            traceback.print_exc()           # trace complète sur la sortie d'erreur, pour déboguer
            send({"error": traceback.format_exc()})


# =====================================================================================
# Côté évaluateur
# =====================================================================================

class AgentError(Exception):
    pass


def agent_command(agent_path, base_dir):
    """Commande qui lance l'hôte de l'agent dans un sous-processus (la version de l'enseignant
    en donne une autre, qui isole l'agent)."""
    cmd = [sys.executable, str(Path(__file__).resolve()), "--run-agent", str(agent_path)]
    if base_dir:
        cmd += ["--base", str(base_dir)]
    return cmd


class AgentProcess:
    """Processus de l'agent, avec lequel on échange une ligne JSON par message.

    Si l'agent ne démarre pas, self.failure contient la raison, et toute requête lève
    AgentError : ses parties sont perdues, mais l'évaluation continue."""

    def __init__(self, cfg, command=agent_command):
        self.cfg = cfg
        self.command = command
        self.proc = None
        self.failure = None
        self.start()

    def start(self):
        try:
            self._start()
            self.failure = None
        except AgentError as e:
            self.kill()
            self.failure = str(e)

    def _start(self):
        cfg = self.cfg
        agent_path = Path(cfg["agent"]).resolve()
        base_dir = Path(cfg["base"]).resolve() if cfg["base"] else None
        cmd = self.command(agent_path, base_dir)
        threads = str(cfg["threads"])
        # UTF-8 pour les échanges et les fichiers de l'agent (sous Windows, Python utilise sinon cp1252)
        env = dict(os.environ, OMP_NUM_THREADS=threads, MKL_NUM_THREADS=threads,
                   OPENBLAS_NUM_THREADS=threads, VECLIB_MAXIMUM_THREADS=threads, RAYON_NUM_THREADS=threads,
                   TOKENIZERS_PARALLELISM="false",
                   PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env,
                                     text=True, encoding="utf-8", cwd=agent_path.parent)
        # Les lignes de l'agent sont lues par un thread et rangées dans une file, ce qui permet
        # d'attendre avec un délai sur tous les systèmes (select ne marche pas sur les tubes
        # sous Windows) ; une chaîne vide signale la fin du processus.
        self.lines = queue.Queue()
        threading.Thread(target=self._read, args=(self.proc.stdout, self.lines), daemon=True).start()
        try:
            message = self.receive(cfg["init_timeout"])
        except AgentError as e:
            raise AgentError(f"l'agent n'a pas démarré : {e} (voir la sortie d'erreur)")
        if message is None:
            raise AgentError(f"l'agent n'a pas démarré en {cfg['init_timeout']} s")
        if "ready" not in message:
            raise AgentError("l'agent n'a pas démarré :\n" + message.get("error", str(message)))

    @staticmethod
    def _read(stream, lines):
        try:
            for line in stream:
                lines.put(line)
        except (OSError, ValueError):       # tube fermé pendant la lecture
            pass
        lines.put("")

    def receive(self, timeout):
        """Message suivant de l'agent, ou None si le délai est dépassé."""
        try:
            line = self.lines.get(timeout=max(timeout, 0))
        except queue.Empty:
            return None
        if not line:
            self.kill()                 # attend sa fin : alive() sera faux, et l'agent relancé
            raise AgentError("le processus de l'agent s'est arrêté")
        try:
            return json.loads(line)
        except json.JSONDecodeError:
            self.kill()                 # ses réponses suivantes seraient décalées : il sera relancé
            raise AgentError(f"message illisible de l'agent : {line[:200]!r}")

    def alive(self):
        return self.failure is None and self.proc is not None and self.proc.poll() is None

    def request(self, message, timeout):
        if self.failure:
            raise AgentError(self.failure)
        try:
            self.proc.stdin.write(json.dumps(message, ensure_ascii=False) + "\n")
            self.proc.stdin.flush()
        except OSError:                 # BrokenPipeError, ou EINVAL sous Windows
            self.kill()
            raise AgentError("le processus de l'agent s'est arrêté")
        return self.receive(timeout)

    def restart(self):
        self.kill()
        self.start()

    def kill(self):
        if self.proc and self.proc.poll() is None:
            self.proc.kill()
        if self.proc:
            self.proc.wait()

    def close(self):
        if self.proc is None:
            return
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=5)
        except Exception:
            self.kill()


# Objets partagés par les workers (chargés une fois, avant la création des workers). Sous Linux,
# les workers sont créés par fork et en héritent ; ailleurs (pas de fork sous Windows, fork peu sûr
# sous macOS), ils sont lancés à neuf et en reçoivent une copie.
SHARED = {}
START_METHOD = "fork" if sys.platform.startswith("linux") else "spawn"


def init_worker(shared):
    SHARED.update(shared)
    from pedantix import utf8_output
    utf8_output()


def play_game(agent, article):
    """Joue une partie ; renvoie le résultat (le score d'une partie perdue est loss_score)."""
    from pedantix import Game
    cfg = SHARED["cfg"]
    game = Game(article["title"], article["intro"], SHARED["nlp"], SHARED["proximity"],
                k=cfg["k"], max_rounds=cfg["max_rounds"], levels=SHARED["levels"])
    pageid = article.get("pageid")
    hide = pageid if pageid in SHARED["base_pageids"] else None    # validation sur la base
    used, error = 0.0, None

    def ask(message):
        nonlocal used
        t0 = time.monotonic()
        answer = agent.request(message, cfg["budget"] - used)
        used += time.monotonic() - t0
        if answer is None:
            raise TimeoutError
        if "error" in answer:
            raise AgentError(answer["error"])
        return answer

    try:
        ask({"cmd": "new_game", "hide": hide})
        while not game.over:
            state = game.state()
            state["time_left"] = round(cfg["budget"] - used, 3)
            before = used
            answers = game.play_round(ask({"cmd": "next", "state": state, "k": cfg["k"]})["words"])
            if cfg["watch"] is not None:
                show_round(game, answers, used - before, cfg["budget"] - used, cfg["watch"])
    except TimeoutError:
        error = f"budget de {cfg['budget']} s dépassé"
        agent.restart()
    except AgentError as e:
        error = "erreur de l'agent : " + (str(e).strip().splitlines() or ["?"])[-1]
        if not agent.failure and not agent.alive():
            agent.restart()

    won = game.won and error is None
    return {"title": article["title"], "pageid": pageid, "hidden_from_base": hide is not None,
            "won": won, "rounds": game.round, "score": game.round if won else cfg["loss_score"],
            "time": round(used, 3), "error": error}


def describe_answer(game, answer, color):
    """Réponse du moteur à un mot, en clair (pour --watch)."""
    from pedantix import colorize
    level = answer.get("level")
    shown = level
    if level and color:
        shown = colorize(level, game.level_color(level))
    result = answer["result"]
    if result in ("exact", "même lemme"):
        n = answer["revealed"]
        text = f"{result}, {n} mot{'s' if n > 1 else ''} révélé{'s' if n > 1 else ''}"
        return text + (f", et {shown} ailleurs" if level else "")
    if result == "proche":
        return shown
    return result


def show_round(game, answers, seconds, time_left, delay):
    """Affiche une manche (--watch) : le texte tel que le voit l'agent, puis ses mots."""
    from pedantix import terminal_colors
    color = terminal_colors()
    width = max((len(str(a["word"])) for a in answers), default=0)
    lines = ["\033[H\033[2J" + game.render(color=color) if color else "\n" + game.render(), "",
             f"Manche {game.round}/{game.max_rounds} : {seconds:.2f} s de calcul pour l'agent, "
             f"{time_left:.1f} s de budget restant"]
    lines += [f"  {str(a['word']):{width}}  {describe_answer(game, a, color)}" for a in answers]
    if not answers:
        lines.append("  (aucun mot)")
    print("\n".join(lines), flush=True)
    time.sleep(delay)


def play_chunk(chunk):
    """Toutes les parties d'un worker, avec un seul processus d'agent : [(numéro, résultat)]."""
    agent = AgentProcess(SHARED["cfg"], SHARED["command"])
    if agent.failure:
        print(agent.failure, file=sys.stderr, flush=True)
    results = []
    try:
        for index, article in chunk:
            r = play_game(agent, article)
            rounds = f"{r['rounds']} manche{'s' if r['rounds'] > 1 else ''}"
            outcome = f"gagné en {rounds}" if r["won"] else f"perdu ({r['error'] or 'plafond atteint'})"
            print(f"  {r['title']} : {outcome}, {r['time']:.1f} s", flush=True)
            results.append((index, r))
            if SHARED["cfg"]["watch"]:
                time.sleep(4 * SHARED["cfg"]["watch"])    # le temps de lire le résultat
    finally:
        agent.close()
    return results


def evaluate(agent, articles, base=None, nlp=None, proximity=None, levels=None, k=K, max_rounds=MAX_ROUNDS,
             loss_score=LOSS_SCORE, budget=100.0, workers=1, threads=2, init_timeout=INIT_TIMEOUT,
             watch=None, command=agent_command):
    """Fait jouer l'agent (chemin de son fichier) sur les articles ; renvoie résultats et résumé.
    watch : None, ou pause en secondes entre deux manches affichées (un seul worker).
    command : fonction (chemin de l'agent, dossier de la base) -> commande qui lance l'agent."""
    from base import Base
    from pedantix import DEFAULT_LEVELS
    SHARED.update(
        levels=levels or DEFAULT_LEVELS, command=command,
        cfg={"agent": str(agent), "base": str(base) if base else None, "k": k, "max_rounds": max_rounds,
             "loss_score": loss_score, "budget": budget, "init_timeout": init_timeout,
             "threads": threads, "watch": watch},
        nlp=nlp, proximity=proximity,
        base_pageids=Base.read_pageids(base) if base else set(),
    )
    t0 = time.monotonic()
    workers = 1 if watch is not None else max(1, min(workers, len(articles)))
    numbered = list(enumerate(articles))
    chunks = [numbered[i::workers] for i in range(workers)]
    if workers == 1:
        done = play_chunk(chunks[0])
    else:
        import multiprocessing
        context = multiprocessing.get_context(START_METHOD)
        with context.Pool(workers, initializer=init_worker, initargs=(dict(SHARED),)) as pool:
            done = [r for chunk in pool.imap_unordered(play_chunk, chunks) for r in chunk]
    results = [r for _, r in sorted(done, key=lambda x: x[0])]      # dans l'ordre des articles
    elapsed = time.monotonic() - t0

    n = len(results)
    summary = {
        "games": n,
        "wins": sum(r["won"] for r in results),
        "mean_score": sum(r["score"] for r in results) / n if n else None,
        "errors": sum(r["error"] is not None for r in results),
        "total_time": round(elapsed, 1),
        "mean_game_time": round(sum(r["time"] for r in results) / n, 3) if n else None,
        "workers": workers,
    }
    return {"config": SHARED["cfg"], "summary": summary, "results": results}


def load_articles(path, sample=None, seed=0):
    """Articles à jouer : un JSON {"articles": [...]} (comme exemples.json ou data/validation.json)
    ou un JSONL (un article par ligne), avec au moins "title" et "intro" (et "pageid" si possible).
    L'échantillon est tiré après un tri par identifiant : il ne dépend que de la graine et de
    l'ensemble des articles, pas de leur ordre dans le fichier."""
    path = Path(path)
    if path.suffix == ".jsonl":
        articles = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    articles.append(json.loads(line))
                except json.JSONDecodeError:            # ligne en cours d'écriture
                    continue
    else:
        articles = json.loads(path.read_text(encoding="utf-8"))["articles"]
    articles = [a for a in articles if a.get("title") and a.get("intro")]
    if sample is not None and sample < len(articles):
        articles.sort(key=lambda a: (a.get("pageid") is None, a.get("pageid") or 0, a["title"]))
        articles = random.Random(seed).sample(articles, sample)
    return articles


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--run-agent":
        p = argparse.ArgumentParser()
        p.add_argument("--run-agent", required=True)
        p.add_argument("--base")
        a = p.parse_args()
        run_agent(a.run_agent, a.base)
        return

    p = make_parser()
    run(p, p.parse_args())


def make_parser():
    """Options de la ligne de commande (la version de l'enseignant en ajoute)."""
    p = argparse.ArgumentParser(description="Évalue un agent Pédantix sur une liste d'articles.")
    p.add_argument("agent", help="fichier Python de l'agent (classe Agent)")
    p.add_argument("--articles", required=True, help="articles à jouer (.json comme exemples.json, ou .jsonl)")
    p.add_argument("--base", help="dossier de la base documentaire (passages.jsonl, embeddings.npy)")
    p.add_argument("--sample", type=int, help="ne jouer qu'un échantillon de ce nombre d'articles")
    p.add_argument("--seed", type=int, default=0, help="graine de l'échantillon")
    p.add_argument("--budget", type=float, default=100.0, help="budget de temps par partie, en secondes")
    p.add_argument("--workers", type=int, default=1, help="nombre de parties jouées en parallèle")
    p.add_argument("--threads", type=int, default=2, help="threads de calcul par agent")
    p.add_argument("--no-proximity", action="store_true", help="moteur sans modèle de proximité")
    p.add_argument("--watch", type=float, nargs="?", const=0.5, metavar="SECONDES",
                   help="afficher chaque manche dans le terminal, avec une pause (0,5 s par défaut)")
    p.add_argument("--output", help="fichier JSON des résultats")
    return p


def run(p, args, model_path=None, **options):
    """Vérifie les arguments, charge les modèles du moteur, fait jouer l'agent et affiche le score.
    model_path : modèle de proximité (par défaut celui de data/modeles) ; options : paramètres de
    evaluate qui changent les règles ou le lancement de l'agent (version de l'enseignant)."""
    for path, what in [(args.agent, "agent"), (args.articles, "--articles"), (args.base, "--base")]:
        if path and not Path(path).exists():
            p.error(f"{what} : fichier ou dossier introuvable : {path}")
    for name in ("sample", "budget", "workers", "threads"):
        if getattr(args, name) is not None and getattr(args, name) <= 0:
            p.error(f"--{name} : nombre strictement positif attendu")

    import spacy
    from pedantix import DEFAULT_LEVELS, DEFAULT_PROXIMITY_MODEL, Word2VecProximity, utf8_output
    utf8_output()
    articles = load_articles(args.articles, args.sample, args.seed)
    if not articles:
        p.error(f"aucun article (avec titre et introduction) dans {args.articles}")
    model_path = Path(model_path or DEFAULT_PROXIMITY_MODEL)
    if not args.no_proximity and not model_path.exists():
        p.error(f"modèle de proximité introuvable : {model_path} (--no-proximity pour jouer sans)")
    if args.watch is not None:
        if args.watch < 0:
            p.error("--watch : pause positive, en secondes")
        args.workers = 1
    k, max_rounds = options.get("k", K), options.get("max_rounds", MAX_ROUNDS)
    loss_score = options.get("loss_score", LOSS_SCORE)
    levels = options.pop("levels", None) or DEFAULT_LEVELS
    print(f"{len(articles)} articles, k = {k}, plafond {max_rounds} manches, "
          f"budget {args.budget:g} s par partie, {args.workers} worker(s) de {args.threads} thread(s)")
    if args.workers * args.threads > (os.cpu_count() or 1):
        print(f"Attention : {args.workers} x {args.threads} threads, pour {os.cpu_count()} threads sur cette "
              "machine ; les temps mesurés seront plus longs que prévu.")
    nlp = spacy.load("fr_core_news_md")
    proximity = None
    if not args.no_proximity:
        print(f"Chargement du modèle de proximité ({model_path.name})...")
        proximity = Word2VecProximity(model_path)
        print("Niveaux : " + ", ".join(f"{name} {x:g}" for name, x in levels))

    out = evaluate(args.agent, articles, base=args.base, nlp=nlp, proximity=proximity, levels=levels,
                   budget=args.budget, workers=args.workers, threads=args.threads, watch=args.watch,
                   **options)
    s = out["summary"]
    print(f"\nScore moyen : {s['mean_score']:.2f} manches (parties perdues comptées pour {loss_score:g})")
    print(f"Victoires : {s['wins']}/{s['games']} ; parties perdues sur erreur ou budget dépassé : {s['errors']}")
    print(f"Temps : {s['total_time']:.0f} s au total, {s['mean_game_time']:.1f} s par partie en moyenne")
    if args.output:
        Path(args.output).write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"Résultats détaillés : {args.output}")


if __name__ == "__main__":
    main()
