"""Pre-submission checks for the paper. Run from Project1/paper:  python checks/check_submission.py

1. Citation existence: every arXiv eprint in references.bib resolves on the arXiv API and its
   title matches the .bib title (case/punctuation-insensitive).
2. Text overlap: longest verbatim word runs shared between main.tex prose and the abstracts of
   every cited arXiv paper (8-word shingles). Anything flagged must be rewritten or quoted.
3. Leftovers: placeholders, red text, TODO/FIXME, LaTeX comments, undefined refs, overfull boxes.
4. arXiv packaging: figures referenced exist as PDF, no spaces in file names, .bbl produced,
   no \\usepackage{pdfpages}.
"""
import re
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
TEX = (HERE / "main.tex").read_text(encoding="utf-8")
BIB = (HERE / "references.bib").read_text(encoding="utf-8")
NS = {"a": "http://www.w3.org/2005/Atom"}
problems = []


def norm(t):
    return re.sub(r"[^a-z0-9 ]", "", re.sub(r"\s+", " ", t.lower())).strip()


def prose(tex):
    t = re.sub(r"(?<!\\)%.*", "", tex)
    t = t.split(r"\begin{document}", 1)[1]
    t = re.sub(r"\\(cite[pt]?|ref|label|includegraphics|url|bibliography|bibliographystyle)\*?(\[[^\]]*\])?\{[^}]*\}", " ", t)
    t = re.sub(r"\$[^$]*\$", " ", t)
    t = re.sub(r"\\[a-zA-Z]+\*?", " ", t)
    t = re.sub(r"[{}\[\]~]", " ", t)
    return norm(t).split()


# 1. citations
entries = []
for chunk in BIB.split("@")[1:]:
    k = re.match(r"\w+\{(\w+),", chunk)
    t = re.search(r"title\s*=\s*\{(.+?)\},\s*\n", chunk, re.S)
    e = re.search(r"eprint\s*=\s*\{([0-9.]+)\}", chunk)
    if k and t and e:
        entries.append((k.group(1), t.group(1), e.group(1)))
abstracts = {}
for key, title, eid in entries:
    url = f"http://export.arxiv.org/api/query?id_list={eid}"
    try:
        xml = urllib.request.urlopen(url, timeout=30).read()
    except Exception as e:
        problems.append(f"[cite] {key} arXiv:{eid}: API unreachable ({e})")
        continue
    entry = ET.fromstring(xml).find("a:entry", NS)
    got = entry.findtext("a:title", default="", namespaces=NS) if entry is not None else ""
    abstracts[key] = entry.findtext("a:summary", default="", namespaces=NS) if entry is not None else ""
    want = norm(re.sub(r"[{}]", "", title))
    ok = norm(got) == want
    print(f"[cite] {'OK ' if ok else 'BAD'} {key:24s} arXiv:{eid}  {got.strip()[:80]}")
    if not ok:
        problems.append(f"[cite] {key}: bib title does not match arXiv title '{got.strip()}'")
    time.sleep(3)  # arXiv API etiquette

# 2. overlap
words = prose(TEX)
mine = {" ".join(words[i:i + 8]) for i in range(len(words) - 7)}
for key, ab in abstracts.items():
    aw = norm(ab).split()
    hits = [" ".join(aw[i:i + 8]) for i in range(len(aw) - 7) if " ".join(aw[i:i + 8]) in mine]
    print(f"[overlap] {key:24s} shared 8-word runs: {len(hits)}")
    if hits:
        problems.append(f"[overlap] {key}: {hits[:3]}")

for src in sorted((HERE / "sources").glob("*.txt")):
    aw = norm(src.read_text(encoding="utf-8", errors="ignore")).split()
    theirs = {" ".join(aw[i:i + 8]) for i in range(len(aw) - 7)}
    hits = sorted(mine & theirs)
    print(f"[overlap] {src.name:24s} (full text) shared 8-word runs: {len(hits)}")
    if hits:
        problems.append(f"[overlap] {src.name}: {hits[:5]}")

# 3. leftovers
for pat, why in [(r"REPLACE-ME", "repo URL placeholder"), (r"\\textcolor\{red\}", "red placeholder text"),
                 (r"\bTODO\b|\bFIXME\b|\bXXX\b", "TODO marker"), (r"\[AFFILIATION\]|\[EMAIL\]", "author placeholder")]:
    n = len(re.findall(pat, TEX))
    if n:
        problems.append(f"[leftover] {why}: {n}")
comments = [l for l in TEX.splitlines() if re.match(r"\s*%(?!-{5})", l)]
if comments:
    problems.append(f"[leftover] {len(comments)} LaTeX comment lines (arXiv publishes source; strip before upload)")
log = (HERE / "main.log").read_text(encoding="latin-1") if (HERE / "main.log").exists() else ""
for pat in ["undefined", "Overfull"]:
    n = log.count(pat)
    if n:
        problems.append(f"[build] '{pat}' x{n} in main.log")

# 4. packaging
for fig in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", TEX):
    if not (HERE / "figures" / fig).exists():
        problems.append(f"[pkg] missing figure {fig}")
    if " " in fig:
        problems.append(f"[pkg] space in figure name {fig}")
if not (HERE / "main.bbl").exists():
    problems.append("[pkg] main.bbl missing (arXiv needs it; run latexmk)")
if "pdfpages" in TEX:
    problems.append("[pkg] pdfpages used (arXiv rejects PDF wrappers)")

print("\n" + ("NO PROBLEMS" if not problems else f"{len(problems)} ITEM(S) TO FIX:"))
for p in problems:
    print(" -", p)
sys.exit(1 if problems else 0)
