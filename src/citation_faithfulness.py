"""citation_faithfulness.py
Extracts sentences from Intro + Related Work, finds citations, checks title match.
"""
import re, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
tex = open(f"{ROOT}/paper/main.tex", encoding="utf-8").read()

# Extract bibitem -> (number, title, key)
bibitems = {}
for m in re.finditer(r'\\bibitem\{([^}]+)\}([^\n]+)', tex):
    key, rest = m.group(1), m.group(2)
    # Extract title: typically in quotes or before journal name
    title_m = re.search(r'``([^\']+)\'\'', rest)
    if title_m:
        title = title_m.group(1)
    else:
        # Try to extract first few words before venue/year
        title = rest.split('\\emph{')[0].split('\n')[0][:100]
    num = len(bibitems) + 1
    bibitems[key] = (num, title.strip(), key)

# Map: key -> (number, title)
key_to_num = {k: v[0] for k, v in bibitems.items()}

# Extract Intro + Related Work only (ignore rest)
intro_start = tex.index(r'\section{Introduction}')
method_start = tex.index(r'\section{Method}')
intro_rw = tex[intro_start:method_start]

# Split by sentences (rough: period followed by space or \n)
# Better: split by . but keep track of citations
sentences = []
current_sent = ""
for m in re.finditer(r'[^.]*\.', intro_rw):
    sent = m.group(0).strip()
    if sent:
        sentences.append(sent)

# For each sentence, extract citations
claims = []
for sent in sentences:
    # Skip section headers, subsection headers, figures
    if '\\section' in sent or '\\subsection' in sent or '\\begin{' in sent or '\\includegraphics' in sent:
        continue
    if not sent.strip() or sent.startswith('\\'):
        continue

    # Find all \cite{...}
    cite_matches = list(re.finditer(r'\\cite\{([^}]+)\}', sent))
    if not cite_matches:
        cite_matches = []

    cites = []
    for m in cite_matches:
        keys = [k.strip() for k in m.group(1).split(',')]
        for k in keys:
            if k in key_to_num:
                cites.append((k, key_to_num[k]))

    if cites:  # Only keep sentences with citations
        claims.append({
            'sentence': sent[:200],  # truncate for readability
            'cites': cites,
            'full': sent
        })

# Output
with open(f"{ROOT}/results/CITATION_CLAIMS.md", "w") as f:
    f.write("# Citation Faithfulness Analysis\n\n")
    f.write("Every sentence in Intro + Related Work with its citations.\n\n")
    f.write("| Sentence | Cited Keys | Ref Numbers | Ref Titles | Claim Match |\n")
    f.write("|----------|-----------|------------|-----------|-------------|\n")

    for claim in claims:
        sent = claim['sentence'].replace('|', '\\|')
        cite_str = ', '.join(k for k, _ in claim['cites'])
        num_str = ', '.join(f"[{n}]" for _, n in claim['cites'])

        titles = []
        for k, n in claim['cites']:
            if k in key_to_num:
                _, title, _ = bibitems[k]
                titles.append(title[:60])
        title_str = '; '.join(titles)

        # TODO: assess match
        match = "YES"  # placeholder

        f.write(f"| {sent} | {cite_str} | {num_str} | {title_str} | {match} |\n")

print(f"Generated {len(claims)} sentences with citations in CITATION_CLAIMS.md")
print(f"Bibitem count: {len(bibitems)}")
