"""
Internal helper (not a chapter script): builds a real static HTML site from
the book's Markdown chapters -- the "Jekyll-style" pipeline. Produces a
reading app with:
  - a persistent left sidebar with the FULL table of contents (grouped by
    part, current chapter highlighted, with a quick filter box) on every page
  - the chapter text in the middle
  - a sticky image rail on the right, synced to scroll position
  - text-highlighting with colored popup notes, persisted in localStorage
  - MathJax for formulas
On narrow/mobile screens the sidebar becomes a slide-in drawer (hamburger
button) and the image rail collapses, with images shown inline instead.

Run with:  python3 book/code/_build_site.py
Then serve with:  python3 -m http.server 8000 --directory book/site
and open:  http://localhost:8000/
"""
import os
import re
import shutil
import json
import sys
import markdown
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _content

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # book/
CHAPTERS_DIR = os.path.join(BASE, "chapters")
IMAGES_DIR = os.path.join(BASE, "images")
ASSETS_DIR = os.path.join(BASE, "site_assets")
SITE_DIR = os.environ.get("SITE_OUT") or os.path.join(BASE, "site")
QUIZ_DIR = os.path.join(BASE, "quizzes")
DIAGRAM_DIR = os.path.join(BASE, "diagrams")
PROB_DIR = os.path.join(BASE, "problems")


def json_for_script(obj):
    return json.dumps(obj, ensure_ascii=False).replace("</", "<\\/")


BLOCK_TAGS = ("p", "li", "blockquote", "h2", "h3")

_DISPLAY_MATH_RE = re.compile(r"\$\$(.+?)\$\$", re.DOTALL)
_INLINE_MATH_RE = re.compile(r"(?<!\\)\$(?!\$)([^\n$]+?)(?<!\\)\$(?!\$)")


def protect_math(text):
    """Pull every $$...$$ and $...$ span out of the raw Markdown BEFORE
    conversion, replacing each with an inert alphanumeric placeholder, and
    return (protected_text, {placeholder: original_span}).

    Why this is necessary: Markdown's emphasis parser treats underscores and
    asterisks as formatting markers. A formula like $$\\underbrace{P(H\\mid
    E)}_{\\text{posterior}} = ... \\underbrace{P(E)}_{\\text{evidence}}$$ has
    TWO underscores that aren't surrounded by word characters, so Markdown
    pairs them up as <em>...</em> and silently deletes the underscores --
    corrupting the LaTeX before MathJax ever sees it. Extracting math first
    and restoring it verbatim after conversion sidesteps this entirely.
    """
    placeholders = {}
    counter = {"n": 0}

    def stash(match):
        counter["n"] += 1
        key = "XMATHPLACEHOLDER{0}X".format(counter["n"])
        placeholders[key] = match.group(0)
        return key

    text = _DISPLAY_MATH_RE.sub(stash, text)
    text = _INLINE_MATH_RE.sub(stash, text)
    return text, placeholders


def restore_math(html_body, placeholders):
    for key, original in placeholders.items():
        html_body = html_body.replace(key, original)
    return html_body

# (part title, inclusive range of chapter-number prefixes)
PARTS = [
    ("Orientation", range(0, 1)),
    ("Part I - Describing the World", range(1, 9)),
    ("Part II - Inferring From Data", range(9, 16)),
    ("Part III - The Bridge Into Machine Learning", range(16, 21)),
    ("Part IV - The Statistics Inside Modern AI", range(21, 27)),
    ("Part V - The Statistical Frontier of Modern AI", range(27, 28)),
    ("Part VI - Advanced AI Algorithms: The Statistical Engine Room", range(28, 37)),
    ("Part VII - Aligning AI With Human Preferences: The Statistics of RLHF", range(37, 40)),
    ("Part VIII - Uncertainty, Evaluation and Decisions", range(40, 46)),
    ("Part IX - The Quant Track", range(46, 50)),
    ("Part X - Advanced AI Research: Papers Explained", range(50, 100)),
]

PAGE_SHELL = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="theme-color" content="#ffffff">
<title>{title}</title>
<link rel="icon" type="image/x-icon" href="{root}assets/ironman.ico">
<link rel="shortcut icon" href="{root}assets/ironman.ico">
<script>(function(){{var t=null;try{{t=localStorage.getItem("sa_theme")}}catch(e){{}}if(t!=="dark"&&t!=="light"){{t=(window.matchMedia&&matchMedia("(prefers-color-scheme: dark)").matches)?"dark":"light"}}document.documentElement.setAttribute("data-theme",t)}})()</script>
<link rel="stylesheet" href="{root}assets/app.css">
<script>
window.MathJax = {{
  tex: {{ inlineMath: [['$','$']], displayMath: [['$$','$$']], processEscapes: true }},
  chtml: {{ displayOverflow: 'linebreak', linebreaks: {{ inline: true, width: 'container', lineleading: 0.2 }} }},
  options: {{ enableMenu: false }}
}};
</script>
<script defer src="https://cdn.jsdelivr.net/npm/mathjax@4/tex-mml-chtml.js"></script>
</head>
<body data-chapter="{chapter_id}" data-root="{root}">
<svg width="0" height="0" style="position:absolute" aria-hidden="true"><defs><marker id="archArrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" style="fill:var(--ink-soft)"/></marker></defs></svg>
<div class="topbar">
  <div class="left">
    <button class="iconbtn sq hamburger" id="btnSidebarToggle" aria-label="Chapters"><svg class="ico" viewBox="0 0 24 24" aria-hidden="true"><path d="M4 7h16M4 12h16M4 17h16"/></svg></button>
    <a class="brand" href="{root}index.html">Statistics for AI<span class="bar" aria-hidden="true">|</span><svg class="mklogo" viewBox="28 16 180 64" role="img" aria-label="MK"><g fill="none" stroke="currentColor" stroke-width="10" stroke-linecap="round" stroke-linejoin="round"><path d="M36 72 L36 24 L88 72 L140 24 L140 72"/><path d="M160 24 L160 72"/><path d="M160 48 L200 24"/><path d="M160 48 L200 72"/></g></svg></a>
  </div>
  <div class="right">
    <a class="iconbtn" href="{root}progress.html" aria-label="My progress"><svg class="ico" viewBox="0 0 24 24" aria-hidden="true"><path d="M4 20V10M10 20V4M16 20v-7M22 20H2"/></svg><span class="txt">Progress</span></a>
    <button class="iconbtn" id="btnNotesPanel" aria-label="My notes"><svg class="ico" viewBox="0 0 24 24" aria-hidden="true"><path d="M7 3h8l4 4v14H7z"/><path d="M15 3v4h4M10 12h6M10 16h6"/></svg><span class="txt">Notes</span></button>
    <button class="iconbtn sq" id="btnTheme" title="Light or dark"><svg class="ico themeicon-sun" viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/></svg><svg class="ico themeicon-moon" viewBox="0 0 24 24" aria-hidden="true"><path d="M20 14.5A8 8 0 0 1 9.5 4a8 8 0 1 0 10.5 10.5z"/></svg></button>
  </div>
</div>
<div id="sidebarOverlay"></div>
<div class="layout">
  <nav class="sidebar" id="sidebar">
    <input type="text" id="sidebarFilter" placeholder="Search chapters" aria-label="Search chapters">
{sidebar_parts}
    <div class="sidefoot"><button class="linkbtn" id="btnStorage" type="button">Storage</button></div>
  </nav>
  <div class="pane-left">
    <div class="article" id="article">
{body}
    </div>
    <div class="navfooter">
      <span>{prev_link}</span>
      <span>{next_link}</span>
    </div>
  </div>
  <div class="pane-right">
    <h4>Figures in this chapter</h4>
    <div id="railContent"></div>
  </div>
</div>

<!-- floating selection toolbar -->
<div id="selToolbar">
  <button data-color="yellow" title="Interesting" aria-label="Highlight yellow"><i class="dot yellow"></i></button>
  <button data-color="green" title="Understood" aria-label="Highlight green"><i class="dot green"></i></button>
  <button data-color="red" title="Confusing" aria-label="Highlight red"><i class="dot red"></i></button>
  <button data-color="blue" title="Review later" aria-label="Highlight blue"><i class="dot blue"></i></button>
  <button id="btnAddNote" title="Highlight and add a note" aria-label="Add a note"><svg class="ico" viewBox="0 0 24 24" aria-hidden="true"><path d="M12 20h9"/><path d="M16.5 3.5a2.1 2.1 0 0 1 3 3L7 19l-4 1 1-4z"/></svg></button>
</div>

<!-- note edit popup -->
<div id="notePopup">
  <textarea placeholder="Write a note to yourself"></textarea>
  <div class="row">
    <button class="danger" id="btnDeleteHl">Remove highlight</button>
    <div>
      <button id="btnCloseNote">Close</button>
      <button class="primary" id="btnSaveNote">Save</button>
    </div>
  </div>
</div>

<!-- notes side panel -->
<div id="notesOverlay"></div>
<div id="notesPanel">
  <div class="header">
    <b>Notes on this page</b>
    <button class="iconbtn sq" id="btnCloseNotesPanel" aria-label="Close"><svg class="ico" viewBox="0 0 24 24" aria-hidden="true"><path d="M6 6l12 12M18 6L6 18"/></svg></button>
  </div>
  <div class="list" id="notesList"></div>
  <div class="footer">
    <button id="btnExportNotes">Export notes</button>
    <button id="btnImportNotes">Import notes</button>
    <input type="file" id="importFile" accept="application/json" style="display:none;">
  </div>
</div>

<script src="{root}assets/persist.js"></script>
<script src="{root}assets/app.js"></script>
<script src="{root}assets/numcheck.js"></script>
<script src="{root}assets/quiz.js"></script>
<script src="{root}assets/problems.js"></script>
<script src="{root}assets/labs.js"></script>
<script src="{root}assets/diagrams.js"></script>
</body>
</html>
"""


CITE_RE = re.compile(r"\[(\d{1,3}(?:\s*[,\u2013\-]\s*\d{1,3})*)\]")
MATH_RE = re.compile(r"(\$\$.+?\$\$|\$[^$\n]+?\$|\\\(.+?\\\)|\\\[.+?\\\])", re.S)


def link_citations(html_body):
    """Turn "[3]" or "[2, 5]" in running text into links to the References list at the end of the
    chapter, and give each reference entry an id. Skips code, math and anything that is not a known entry."""
    m = re.search(r'<h2[^>]*id="references"[^>]*>', html_body)
    if not m:
        return html_body
    head, refs = html_body[: m.start()], html_body[m.start():]
    known = set()

    def ref_p(mm):
        n = int(mm.group(2))
        known.add(n)
        return '<p class="ref" id="ref-%d"><span class="refn">[%d]</span> %s</p>' % (n, n, mm.group(3))

    refs = re.sub(r"<p([^>]*)>\[(\d+)\]\s*(.*?)</p>", ref_p, refs, flags=re.S)
    if not known:
        return html_body

    def link_one(mm):
        parts = []
        for tok in re.split(r"\s*,\s*", mm.group(1)):
            rng = re.split(r"\s*[\u2013\-]\s*", tok)
            nums = list(range(int(rng[0]), int(rng[-1]) + 1)) if len(rng) == 2 else [int(tok)]
            if not all(n in known for n in nums):
                return mm.group(0)
            parts.append("\u2013".join('<a href="#ref-%d">%d</a>' % (n, n) for n in ([nums[0], nums[-1]] if len(nums) > 1 else nums)))
        return '<span class="cite">[' + ", ".join(parts) + "]</span>"

    out, skip = [], 0
    for tok in re.split(r"(<script\b.*?</script>|<style\b.*?</style>|<[^>]+>)", head, flags=re.S):
        if tok.startswith("<script") or tok.startswith("<style"):
            out.append(tok)
        elif tok.startswith("<"):
            tag = re.match(r"</?\s*([a-zA-Z0-9]+)", tok)
            if tag and tag.group(1).lower() in ("code", "pre", "script", "style", "a"):
                skip += -1 if tok.startswith("</") else 1
                skip = max(skip, 0)
            out.append(tok)
        elif skip:
            out.append(tok)
        else:
            out.append("".join(seg if i % 2 else CITE_RE.sub(link_one, seg) for i, seg in enumerate(MATH_RE.split(tok))))
    return "".join(out) + refs


def render_diagram(name, caption):
    svg_path = os.path.join(DIAGRAM_DIR, name + ".svg")
    lay_path = os.path.join(DIAGRAM_DIR, name + ".layers.txt")
    svg = open(svg_path, encoding="utf-8").read()
    svg = re.sub(r"<\?xml[^>]*\?>", "", svg).strip()
    layers = _content.parse_layers(lay_path)
    ids = set(re.findall(r'data-layer="([^"]+)"', svg))
    missing = [l["id"] for l in layers if l["id"] not in ids]
    assert not missing, "diagram %s: layers without svg group: %s" % (name, missing)
    return ('<figure class="arch" data-diagram="{n}"><figcaption><b>Interactive diagram.</b> {c}</figcaption>'
            '<div class="archsvg">{svg}</div>'
            '<div class="archctl"><button data-act="play">\u25B6 Walk through</button><button data-act="prev">\u25C0</button><button data-act="next">\u25B6</button><span class="archstep"></span></div>'
            '<div class="archpanel"></div>'
            '<script type="application/json" class="archdata">{d}</script></figure>').format(
                n=name, c=_content.inline_md(caption).replace("<p>", "").replace("</p>", "") if caption else "Tap a block to see what happens inside it.", svg=svg, d=json_for_script(layers))


def inject_block_ids(html_body):
    """Add a stable data-bid="b<N>" to every prose block element, so
    highlights/notes can be persisted and re-attached across reloads."""
    counter = {"n": 0}

    def repl(match):
        tag = match.group(1)
        rest = match.group(2) or ""
        counter["n"] += 1
        return '<{0} data-bid="b{1}"{2}>'.format(tag, counter["n"], rest)

    pattern = re.compile(r"<(" + "|".join(BLOCK_TAGS) + r")(\s[^>]*)?>")
    return pattern.sub(repl, html_body)


def mark_figures_for_rail(html_body):
    """Tag each image (and its following *caption* paragraph, if any) so the
    client-side script can ALSO clone it into the right-hand rail as a
    scroll-synced quick reference. The image itself always stays inline in
    the article text -- this never hides or removes it, only adds a copy."""
    fig_counter = {"n": 0}

    def repl(match):
        img_tag = match.group(1)
        caption_block = match.group(2) or ""
        fig_counter["n"] += 1
        fig_id = "f{0}".format(fig_counter["n"])

        img_tag2 = re.sub(r"^<img ", '<img class="has-rail" data-figid="{0}" '.format(fig_id), img_tag)

        if caption_block:
            caption_block2 = re.sub(
                r"^<p([^>]*)>", r'<p\1 class="img-caption has-rail" data-figid="{0}">'.format(fig_id),
                caption_block
            )
        else:
            caption_block2 = ""

        return img_tag2 + caption_block2

    pattern = re.compile(r"<p>\s*(<img [^>]+/?>)\s*</p>\s*(<p[^>]*><em>.*?</em></p>)?", re.DOTALL)
    return pattern.sub(repl, html_body)


def build_sidebar(titles, md_files, current_fname, chapter_href_prefix):
    """titles: dict fname -> title. chapter_href_prefix: '' when rendering
    chapter pages (siblings in the same folder), 'chapters/' for index.html."""
    out = []
    for part_title, num_range in PARTS:
        items = [f for f in md_files if int(f[:2]) in num_range]
        if not items:
            continue
        out.append('<details open><summary>{0}</summary><ul>'.format(part_title))
        for fname in items:
            is_current = "current" if fname == current_fname else ""
            href = chapter_href_prefix + fname.replace(".md", ".html")
            title = titles[fname]
            data_title = title.lower().replace('"', "")
            out.append(
                '<li class="{0}" data-title="{1}"><a href="{2}">{3}</a></li>'.format(
                    is_current, data_title, href, title
                )
            )
        out.append("</ul></details>")
    pb_href = "../problems.html" if chapter_href_prefix == "" else "problems.html"
    out.append('<details open><summary>Practice</summary><ul><li class="{0}" data-title="probability problem bank quant interview"><a href="{1}">Probability Problem Bank (quant interviews)</a></li><li class="{2}" data-title="references sources bibliography"><a href="{3}">All references</a></li></ul></details>'.format(
        "current" if current_fname == "__problems__" else "", pb_href,
        "current" if current_fname == "__refs__" else "", "../references.html" if chapter_href_prefix == "" else "references.html"))
    return "\n".join(out)


def build():
    if os.path.exists(SITE_DIR):
        shutil.rmtree(SITE_DIR)
    os.makedirs(os.path.join(SITE_DIR, "chapters"))
    shutil.copytree(IMAGES_DIR, os.path.join(SITE_DIR, "images"))
    shutil.copytree(ASSETS_DIR, os.path.join(SITE_DIR, "assets"))
    # Tell GitHub Pages to serve the files as-is instead of running them
    # through Jekyll (which would otherwise skip files/folders beginning
    # with an underscore). Harmless when serving locally.
    with open(os.path.join(SITE_DIR, ".nojekyll"), "w", encoding="utf-8") as f:
        f.write("")

    md_files = sorted(f for f in os.listdir(CHAPTERS_DIR) if f.endswith(".md"))

    # First pass: cheaply pull each chapter's title straight from its first
    # markdown heading, so the full sidebar can be built before rendering.
    titles = {}
    for fname in md_files:
        with open(os.path.join(CHAPTERS_DIR, fname), encoding="utf-8") as f:
            first_text = f.read()
        m = re.search(r"^# (.+)$", first_text, re.MULTILINE)
        titles[fname] = m.group(1).strip() if m else fname

    md = markdown.Markdown(extensions=["extra", "fenced_code", "sane_lists", "toc"])

    for i, fname in enumerate(md_files):
        md.reset()
        with open(os.path.join(CHAPTERS_DIR, fname), encoding="utf-8") as f:
            text = f.read()

        text = re.sub(r"(?m)^\{\{diagram:([A-Za-z0-9_\-]+)(?:\|([^}]*))?\}\}\s*$", lambda m: "\n\nXDIAGRAM%sX\n\n" % m.group(1).replace("_", "ZZ").replace("-", "YY"), text)
        diag_names = {}
        for dm in re.finditer(r"(?m)^\{\{diagram:([A-Za-z0-9_\-]+)(?:\|([^}]*))?\}\}\s*$", open(os.path.join(CHAPTERS_DIR, fname), encoding="utf-8").read()):
            diag_names[dm.group(1).replace("_", "ZZ").replace("-", "YY")] = (dm.group(1), dm.group(2) or "")
        protected_text, placeholders = protect_math(text)
        html_body = md.convert(protected_text)
        html_body = restore_math(html_body, placeholders)

        html_body = link_citations(html_body)
        html_body = mark_figures_for_rail(html_body)
        html_body = inject_block_ids(html_body)
        for key, (dname, cap) in diag_names.items():
            html_body = re.sub(r"<p[^>]*>XDIAGRAM%sX</p>" % key, lambda m, d=dname, c=cap: render_diagram(d, c), html_body)

        quiz_path = os.path.join(QUIZ_DIR, fname[:2] + ".txt")
        if os.path.exists(quiz_path):
            qs = _content.parse_quiz(quiz_path)
            html_body += '\n<section class="quiz" id="quiz"></section>\n<script type="application/json" id="quizdata">' + json_for_script(qs) + '</script>\n'

        title = titles[fname]
        chapter_id = fname[:-3]

        out_name = fname.replace(".md", ".html")
        prev_link = f'<a href="{md_files[i-1].replace(".md",".html")}">&larr; Previous chapter</a>' if i > 0 else ""
        next_link = f'<a href="{md_files[i+1].replace(".md",".html")}">Next chapter &rarr;</a>' if i < len(md_files)-1 else ""

        sidebar_parts = build_sidebar(titles, md_files, fname, chapter_href_prefix="")

        page = PAGE_SHELL.format(title=title, body=html_body, root="../", chapter_id=chapter_id,
                                  sidebar_parts=sidebar_parts,
                                  prev_link=prev_link, next_link=next_link)
        out_path = os.path.join(SITE_DIR, "chapters", out_name)
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(page)

        print("built", out_name)

    # Landing page uses the exact same shell (sidebar, rail, notes panel),
    # just with a welcome blurb as the article body and no figures.
    welcome_body = """
<div class="hero">
<h1>Statistics for AI<span class="bar" aria-hidden="true"> | </span><svg class="mklogo" viewBox="28 16 180 64" role="img" aria-label="MK"><g fill="none" stroke="currentColor" stroke-width="10" stroke-linecap="round" stroke-linejoin="round"><path d="M36 72 L36 24 L88 72 L140 24 L140 72"/><path d="M160 24 L160 72"/><path d="M160 48 L200 24"/><path d="M160 48 L200 72"/></g></svg></h1>
<p class="lede" data-bid="idx1">The maths behind modern machine learning, from the first idea of a probability to how today's language models are trained and served.</p>
</div>
<div class="resume" id="resume"></div>
<p data-bid="idx2">Every chapter explains an idea in plain words first, then builds the formulas and works them through with real numbers. Many have small simulations you can drag around, and every chapter ends with a short quiz. If you are new, start at the top of the list. If you already know the basics, jump straight to the papers.</p>
<ul class="rowlinks">
<li><a href="chapters/00_how_to_use_this_book.html"><span><span class="what">Start at the beginning</span><span class="sub">How the book works, and what you need to know first</span></span><svg class="go" viewBox="0 0 24 24"><path d="M9 5l7 7-7 7"/></svg></a></li>
<li><a href="chapters/60_attention_is_all_you_need.html"><span><span class="what">Papers explained</span><span class="sub">Transformer, Llama 3, DeepSeek, FlashAttention, Mamba, LoRA and more, with an interactive diagram for each</span></span><svg class="go" viewBox="0 0 24 24"><path d="M9 5l7 7-7 7"/></svg></a></li>
<li><a href="problems.html"><span><span class="what">Problem bank</span><span class="sub">828 quant-interview style problems with hints and typed-answer checking</span></span><svg class="go" viewBox="0 0 24 24"><path d="M9 5l7 7-7 7"/></svg></a></li>
</ul>
<p data-bid="idx3" style="margin-top:28px">Select any text to highlight it or attach a note. Formulas wrap to fit your screen, so nothing needs sideways scrolling on a phone. The first time you visit you are asked whether the book may remember your place on this device. You can change that at any time from the bottom of the chapter list.</p>
"""
    sidebar_parts = build_sidebar(titles, md_files, current_fname=None, chapter_href_prefix="chapters/")
    index_page = PAGE_SHELL.format(title="Statistics for AI", body=welcome_body, root="", chapter_id="__index__",
                                    sidebar_parts=sidebar_parts, prev_link="", next_link="")
    with open(os.path.join(SITE_DIR, "index.html"), "w", encoding="utf-8") as f:
        f.write(index_page)
    print("built index.html")

    problems = _content.load_all_problems(PROB_DIR) if os.path.isdir(PROB_DIR) else []
    pb_body = (
        '<h1>Problem bank</h1>'
        '<p>{n} problems in the style of quantitative-trading and quant-research interviews: dice, cards and coins, Bayes, random walks, expected value, market making, betting and game theory. '
        'They are original write-ups of classic question types, not copies of any firm\'s questions. The style tag tells you the flavour, not where a question came from.</p>'
        '<p>Give each one a few honest minutes, open a hint only when you are stuck, and type your answer to check it. Fractions, decimals and percentages are all accepted. Tick a problem once you have solved it.</p>'
        '<div id="pbank"></div>'
        '<script type="application/json" id="pbtopics">{topics}</script>'
        '<script type="application/json" id="pbdata">{data}</script>'
    ).format(n=len(problems), topics=json_for_script(_content.TOPICS), data=json_for_script(problems))
    sb = build_sidebar(titles, md_files, current_fname="__problems__", chapter_href_prefix="chapters/")
    with open(os.path.join(SITE_DIR, "problems.html"), "w", encoding="utf-8") as f:
        f.write(PAGE_SHELL.format(title="Probability Problem Bank", body=pb_body, root="", chapter_id="__problems__",
                                  sidebar_parts=sb, prev_link="", next_link=""))
    print("built problems.html with", len(problems), "problems")

    # one page with every chapter's references, grouped by chapter
    parts_html = []
    nrefs = 0
    for fname in md_files:
        src = open(os.path.join(CHAPTERS_DIR, fname), encoding="utf-8").read()
        mm = re.search(r"(?mi)^##\s+References\s*$", src)
        if not mm:
            continue
        entries = re.findall(r"(?m)^\[(\d+)\]\s+(.*)$", src[mm.end():])
        if not entries:
            continue
        nrefs += len(entries)
        items = []
        for n, txt in entries:
            items.append('<p class="ref"><span class="refn">[%s]</span> %s</p>' % (n, markdown.markdown(txt).replace("<p>", "").replace("</p>", "")))
        parts_html.append('<h3 id="%s"><a href="chapters/%s.html#references">%s</a></h3>\n%s' % (fname[:2], fname[:-3], titles[fname], "\n".join(items)))
    refs_body = ('<h1>All references</h1><p>Every source cited in the book, listed chapter by chapter. The numbers match the markers in the text of each chapter. '
                 '{n} entries.</p>').format(n=nrefs) + "\n".join(parts_html)
    sb = build_sidebar(titles, md_files, current_fname="__refs__", chapter_href_prefix="chapters/")
    with open(os.path.join(SITE_DIR, "references.html"), "w", encoding="utf-8") as f:
        f.write(PAGE_SHELL.format(title="All references", body=refs_body, root="", chapter_id="__refs__",
                                  sidebar_parts=sb, prev_link="", next_link=""))
    print("built references.html with", nrefs, "entries")

    # progress page: filled in by persist.js from what the reader has allowed us to remember
    rows = []
    for part_title, num_range in PARTS:
        for fname in md_files:
            if int(fname[:2]) in num_range:
                qp = os.path.join(QUIZ_DIR, fname[:2] + ".txt")
                nq = len(_content.parse_quiz(qp)) if os.path.exists(qp) else 0
                rows.append({"id": fname[:-3], "title": titles[fname], "part": part_title, "q": nq})
    pg_body = (
        '<h1>Your progress</h1>'
        '<p>What you have opened, which chapters you read to the end, and how your quizzes went. This lives only in this browser, and only for the things you allowed it to remember.</p>'
        '<div id="progressPage"></div>'
        '<script type="application/json" id="pgdata">' + json_for_script({"chapters": rows, "problems": len(problems)}) + '</script>'
    )
    sb = build_sidebar(titles, md_files, current_fname="__progress__", chapter_href_prefix="chapters/")
    with open(os.path.join(SITE_DIR, "progress.html"), "w", encoding="utf-8") as f:
        f.write(PAGE_SHELL.format(title="Your progress", body=pg_body, root="", chapter_id="__progress__",
                                  sidebar_parts=sb, prev_link="", next_link=""))
    print("built progress.html")

    print(f"\nSite built at {SITE_DIR}")
    print("Serve it with:  python3 -m http.server 8000 --directory \"%s\"" % SITE_DIR)
    print("Then open:      http://localhost:8000/")


if __name__ == "__main__":
    build()
