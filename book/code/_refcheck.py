#!/usr/bin/env python3
"""Check the "## References" section of book chapters against the live sources.

Usage:  python3 book/code/_refcheck.py 03 04 05          (chapter numbers)
        python3 book/code/_refcheck.py --all

For every entry "[n] ..." it checks:
  * arXiv links:   the arXiv API record exists and its title matches the entry text
  * DOI links:     Crossref knows the DOI and its title matches the entry text
  * other URLs:    the page loads (HTTP 200) and contains a distinctive word of the entry
  * every [n] used in the chapter text has an entry, and every entry is cited at least once
Output per entry: OK, WEAK (could not confirm automatically: verify by hand) or FAIL.
Exit code 1 if any FAIL.
"""
import glob
import os
import re
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
CHAPTERS = os.path.join(HERE, "..", "chapters")
UA = "Mozilla/5.0 (X11; Linux x86_64) refcheck/1.0 (book reference verification)"
STOP = set("the a an of and for in on to with from by at as is are be this that its into over under via using use".split())


def fetch(url, timeout=25):
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "*/*"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, r.read().decode("utf-8", "replace")


def words(s):
    s = re.sub(r"<[^>]+>", " ", s)
    s = s.lower().replace("\u2019", "'")
    return [w for w in re.findall(r"[a-z0-9]+", s) if w not in STOP and len(w) > 1]


def title_match(title, entry):
    tw = words(title)
    ew = set(words(entry))
    if not tw:
        return 0.0
    return sum(1 for w in tw if w in ew) / len(tw)


def split_refs(text):
    """Return (body_without_refs, {n: entry_text}) for one chapter markdown."""
    m = re.search(r"(?mi)^##\s+References\s*$", text)
    if not m:
        return text, {}
    body, refs = text[: m.start()], text[m.end():]
    out = {}
    cur = None
    for line in refs.splitlines():
        mm = re.match(r"^\[(\d+)\]\s+(.*)$", line)
        if mm:
            cur = int(mm.group(1))
            out[cur] = mm.group(2).strip()
        elif cur is not None and line.strip() and not line.startswith("#"):
            out[cur] += " " + line.strip()
    return body, out


def cited_numbers(body):
    body = re.sub(r"<script\b.*?</script>", "", body, flags=re.S)
    body = re.sub(r"```.*?```", "", body, flags=re.S)
    body = re.sub(r"\$\$.*?\$\$", "", body, flags=re.S)
    body = re.sub(r"\$[^$\n]+?\$", "", body)
    body = re.sub(r"`[^`\n]*`", "", body)
    nums = set()
    for m in re.finditer(r"\[(\d{1,3}(?:\s*[,\u2013\-]\s*\d{1,3})*)\]", body):
        for part in re.split(r"\s*,\s*", m.group(1)):
            if re.search(r"[\u2013\-]", part):
                a, b = re.split(r"\s*[\u2013\-]\s*", part)
                nums.update(range(int(a), int(b) + 1))
            else:
                nums.add(int(part))
    return nums


def check_arxiv(aid, entry):
    aid = re.sub(r"v\d+$", "", aid)
    status, xml = fetch("https://export.arxiv.org/api/query?id_list=" + urllib.parse.quote(aid))
    root = ET.fromstring(xml)
    ns = {"a": "http://www.w3.org/2005/Atom"}
    e = root.find("a:entry", ns)
    if e is None or e.find("a:title", ns) is None or "Error" in (e.find("a:title", ns).text or ""):
        return "FAIL", "arXiv:%s not found" % aid
    title = " ".join((e.find("a:title", ns).text or "").split())
    score = title_match(title, entry)
    first = e.find("a:author/a:name", ns)
    fa = (first.text or "").split()[-1].lower() if first is not None else ""
    ok_author = (not fa) or fa in entry.lower()
    if score >= 0.8 and ok_author:
        return "OK", "arXiv:%s \"%s\"" % (aid, title[:70])
    return "FAIL", "arXiv:%s is \"%s\" by %s (title match %.2f, first author in entry: %s)" % (aid, title[:80], fa, score, ok_author)


def check_doi(doi, entry):
    doi = doi.rstrip(".,;)")
    status, js = fetch("https://api.crossref.org/works/" + urllib.parse.quote(doi))
    import json
    msg = json.loads(js)["message"]
    title = " ".join((msg.get("title") or [""])[0].split())
    cont = " ".join((msg.get("container-title") or [""])[0].split())
    score = max(title_match(title, entry), title_match(title + " " + cont, entry))
    fa = ""
    if msg.get("author"):
        fa = (msg["author"][0].get("family") or "").lower()
    ok_author = (not fa) or fa.split()[-1] in entry.lower()
    if score >= 0.7 and ok_author:
        return "OK", "doi:%s \"%s\"" % (doi, title[:70])
    return "FAIL", "doi:%s is \"%s\" (%s) first author %s (title match %.2f, author in entry: %s)" % (doi, title[:80], cont[:40], fa, score, ok_author)


def check_url(url, entry):
    try:
        status, html = fetch(url)
    except urllib.error.HTTPError as e:
        if e.code in (401, 403, 429, 999):
            return "WEAK", "HTTP %d (site blocks bots): verify by hand: %s" % (e.code, url)
        return "FAIL", "HTTP %d for %s" % (e.code, url)
    except Exception as e:  # network or SSL problem
        return "WEAK", "could not load (%s): %s" % (type(e).__name__, url)
    cand = [w for w in words(entry) if len(w) > 4][:12]
    page = " ".join(words(html[:400000]))
    hit = sum(1 for w in cand if w in page)
    if cand and hit >= max(2, len(cand) // 3):
        return "OK", "page loads and mentions the title (%d/%d key words)" % (hit, len(cand))
    return "WEAK", "page loads but few title words found (%d/%d): verify by hand" % (hit, len(cand))


def check_entry(n, entry):
    m = re.search(r"arxiv\.org/(?:abs|pdf)/([0-9]{4}\.[0-9]{4,5}|[a-z\-]+(?:\.[A-Z]{2})?/[0-9]{7})(v\d+)?", entry, re.I)
    if m:
        return check_arxiv(m.group(1), entry)
    m = re.search(r"doi\.org/(10\.\d{4,9}/[^\s<>)\]]+)", entry, re.I) or re.search(r"\bdoi:\s*(10\.\d{4,9}/[^\s<>)\]]+)", entry, re.I)
    if m:
        return check_doi(m.group(1), entry)
    m = re.search(r"https?://[^\s<>)\]]+", entry)
    if m:
        return check_url(m.group(0).rstrip(".,;"), entry)
    return "FAIL", "no link (arXiv, DOI or URL) in the entry"


def check_chapter(path):
    text = open(path, encoding="utf-8").read()
    body, refs = split_refs(text)
    name = os.path.basename(path)
    results = []
    if not refs:
        return name, [("FAIL", 0, "no '## References' section with [n] entries")]
    used = cited_numbers(body)
    for n in sorted(refs):
        try:
            st, msg = check_entry(n, refs[n])
        except Exception as e:
            st, msg = "WEAK", "check error %s: %s" % (type(e).__name__, str(e)[:80])
        if n not in used:
            st, msg = "FAIL", "entry is never cited in the text. " + msg
        results.append((st, n, msg))
        time.sleep(0.4)
    for n in sorted(used - set(refs)):
        results.append(("FAIL", n, "cited in the text but missing from References"))
    return name, results


def main():
    args = sys.argv[1:]
    if not args:
        print(__doc__)
        return 2
    if args == ["--all"]:
        files = sorted(glob.glob(os.path.join(CHAPTERS, "*.md")))
    else:
        files = []
        for a in args:
            if a.endswith(".md"):
                files.append(a)
            else:
                files += sorted(glob.glob(os.path.join(CHAPTERS, "%02d_*.md" % int(a))))
    bad = 0
    for f in files:
        name, res = check_chapter(f)
        c = {"OK": 0, "WEAK": 0, "FAIL": 0}
        for st, n, msg in res:
            c[st] += 1
            if st != "OK":
                print("  %-4s %s [%s] %s" % (st, name[:2], n, msg))
        print("%s: %d OK, %d WEAK, %d FAIL" % (name, c["OK"], c["WEAK"], c["FAIL"]))
        bad += c["FAIL"]
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
