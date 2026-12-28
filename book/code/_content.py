"""Parsers for the plain-text quiz and problem-bank formats (LaTeX written as-is, no JSON escaping).

QUIZ FILE  (book/quizzes/NN.txt, questions separated by a line containing only ---):
    Q: question text, may span lines and contain $math$ and <code>x</code>
    A) option
    B) option
    C) option
    D) option
    ANSWER: B
    WHY: explanation (may span lines)

PROBLEM FILE (book/problems/*.txt, problems separated by a line containing only ---):
    TITLE: short name
    TOPIC: one of the TOPICS below
    LEVEL: 1-5
    STYLE: free label, e.g. "Market making", "Brainteaser"
    Q: problem statement
    HINT1: gentle nudge
    HINT2: stronger nudge
    HINT3: near-giveaway (optional)
    ANSWER: final answer (short)
    SOLUTION: full worked solution
"""
import os, re

TOPICS = [
    "Counting & Combinatorics", "Conditional Probability & Bayes", "Expectation & Linearity",
    "Dice, Coins & Cards", "Random Walks & Gambler's Ruin", "Markov Chains",
    "Order Statistics & Uniforms", "Geometric Probability", "Distributions & Tails",
    "Betting, Kelly & Edge", "Market-Making & EV Games", "Game Theory & Strategic Games", "Paradoxes & Brainteasers",
    "Martingales & Stopping", "Variance, Covariance & Correlation", "Statistics & Estimation",
    "Fermi & Mental Math",
]

def _blocks(text):
    return [b.strip("\n") for b in re.split(r"(?m)^---\s*$", text) if b.strip()]

def _fields(block, keys):
    """Split block into {KEY: multi-line value} using KEY: markers at line starts."""
    pat = re.compile(r"(?m)^(" + "|".join(keys) + r"):[ \t]*")
    out, ms = {}, list(pat.finditer(block))
    for i, m in enumerate(ms):
        end = ms[i + 1].start() if i + 1 < len(ms) else len(block)
        out[m.group(1)] = block[m.end():end].strip()
    return out

def inline_md(s):
    """Tiny markdown subset for quiz/problem text: **bold**, *italic*, `code`, blank line -> paragraph."""
    math = []
    def stash(m):
        math.append(m.group(0).replace("<", r"\lt ").replace(">", r"\gt ")); return "\x00%d\x00" % (len(math) - 1)
    s = re.sub(r"\$\$.+?\$\$", stash, s, flags=re.S)
    s = re.sub(r"(?<!\\)\$[^\n$]+?(?<!\\)\$", stash, s)
    s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)", r"<i>\1</i>", s)
    s = "".join("<p>%s</p>" % p.strip().replace("\n", " ") if p.strip() else "" for p in re.split(r"\n\s*\n", s))
    return re.sub(r"\x00(\d+)\x00", lambda m: math[int(m.group(1))], s)

def parse_quiz(path):
    qs = []
    for n, b in enumerate(_blocks(open(path, encoding="utf-8").read()), 1):
        b = re.sub(r"(?m)^([A-E])\)[ \t]*", r"OPT\1: ", b)
        f = _fields(b, ["Q", "OPTA", "OPTB", "OPTC", "OPTD", "OPTE", "ANSWER", "WHY"])
        opts = [f[k] for k in ("OPTA", "OPTB", "OPTC", "OPTD", "OPTE") if k in f]
        ans = "ABCDE".index(f["ANSWER"].strip()[0])
        assert len(opts) >= 3 and ans < len(opts) and f.get("Q") and f.get("WHY"), "%s question %d malformed" % (path, n)
        qs.append({"q": inline_md(f["Q"]), "options": [inline_md(o) for o in opts], "answer": ans, "explain": inline_md(f["WHY"])})
    return qs

def parse_problems(path, prefix):
    out = []
    for n, b in enumerate(_blocks(open(path, encoding="utf-8").read()), 1):
        f = _fields(b, ["TITLE", "TOPIC", "LEVEL", "STYLE", "Q", "HINT1", "HINT2", "HINT3", "ANSWER", "SOLUTION"])
        for k in ("TITLE", "TOPIC", "LEVEL", "Q", "HINT1", "HINT2", "ANSWER", "SOLUTION"):
            assert f.get(k), "%s problem %d missing %s" % (path, n, k)
        assert f["TOPIC"] in TOPICS, "%s problem %d bad topic %r" % (path, n, f["TOPIC"])
        lvl = int(f["LEVEL"]); assert 1 <= lvl <= 5
        out.append({
            "id": "%s%02d" % (prefix, n), "title": f["TITLE"], "topic": f["TOPIC"], "level": lvl,
            "style": f.get("STYLE", "Classic"), "q": inline_md(f["Q"]),
            "hints": [inline_md(f[k]) for k in ("HINT1", "HINT2", "HINT3") if f.get(k)],
            "answer": inline_md(f["ANSWER"]), "solution": inline_md(f["SOLUTION"]),
        })
    return out

def load_all_problems(pdir):
    allp = []
    for fn in sorted(os.listdir(pdir)):
        if fn.endswith(".txt"):
            allp += parse_problems(os.path.join(pdir, fn), fn[:-4] + "-")
    return allp


def parse_layers(path):
    """DIAGRAM LAYER FILE (book/diagrams/NAME.layers.txt): blocks separated by '---' in walk-through order.
        ID: matches data-layer="ID" on a <g class="layer"> in NAME.svg
        TITLE: short name
        SHAPE: tensor shapes in/out, e.g. (T, d) -> (T, d)
        DOES: plain-English description of what happens in this layer
        MATH: the formula(s), LaTeX in $...$ (optional)
        CONNECTS: what feeds this layer and where its output goes
        WHY: why the authors put it there / what breaks without it
    """
    out = []
    for b in _blocks(open(path, encoding="utf-8").read()):
        f = _fields(b, ["ID", "TITLE", "SHAPE", "DOES", "MATH", "CONNECTS", "WHY"])
        assert f.get("ID") and f.get("TITLE") and f.get("DOES"), "%s: layer block missing ID/TITLE/DOES: %r" % (path, b[:60])
        out.append({"id": f["ID"].strip(), "title": inline_md(f["TITLE"]).replace("<p>", "").replace("</p>", ""),
                    **{k.lower(): inline_md(f[k]) for k in ("SHAPE", "DOES", "MATH", "CONNECTS", "WHY") if f.get(k)}})
    return out
