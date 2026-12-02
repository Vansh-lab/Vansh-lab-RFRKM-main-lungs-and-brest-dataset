"""check_citation_order.py
Extracts first-citation order from paper/main.tex and compares to bibitem numbering.
Prints: (a) bibitem order, (b) first-citation order, (c) out-of-order pairs.
"""
import re, sys, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
tex = open(f"{ROOT}/paper/main.tex", encoding="utf-8").read()

# 1. Extract bibitem keys in order (= reference numbers [1], [2], ...)
bibitem_order = re.findall(r'\\bibitem\{([^}]+)\}', tex)
key_to_num = {k: i + 1 for i, k in enumerate(bibitem_order)}

# 2. Strip bibliography section to avoid counting bibitems as citations
bib_start = tex.index(r'\begin{thebibliography}')
body = tex[:bib_start]

# 3. Find all \cite{...} commands in order; for each, record first appearance
first_seen = {}
for m in re.finditer(r'\\cite\{([^}]+)\}', body):
    keys = [k.strip() for k in m.group(1).split(',')]
    for k in keys:
        if k not in first_seen:
            first_seen[k] = m.start()

# 4. Sort keys by first appearance in text
first_citation_order = sorted(first_seen.keys(), key=lambda k: first_seen[k])

print("=== BIBITEM ORDER (reference numbers) ===")
for i, k in enumerate(bibitem_order):
    print(f"  [{i+1:2d}] {k}")

print("\n=== FIRST-CITATION ORDER IN TEXT ===")
for rank, k in enumerate(first_citation_order):
    num = key_to_num.get(k, "?")
    print(f"  cite-rank {rank+1:2d}: [{num:2}] {k}")

print("\n=== OUT-OF-ORDER FIRST CITATIONS ===")
nums = [key_to_num.get(k, 9999) for k in first_citation_order]
issues = []
for i in range(1, len(nums)):
    if nums[i] < nums[i - 1]:
        ka, kb = first_citation_order[i - 1], first_citation_order[i]
        issues.append(
            f"  cite-rank {i} -> {i+1}: [{nums[i-1]}] {ka} then [{nums[i]}] {kb}"
        )

if issues:
    print(f"  {len(issues)} inversion(s) found:")
    for s in issues:
        print(s)
else:
    print("  None — citations appear in bibitem order.")

# 5. Keys cited in text but missing from bibliography
missing_in_bib = [k for k in first_seen if k not in key_to_num]
if missing_in_bib:
    print(f"\n=== CITED BUT NO BIBITEM ({len(missing_in_bib)}) ===")
    for k in missing_in_bib:
        print(f"  {k}")

# 6. Bibitems never cited
never_cited = [k for k in bibitem_order if k not in first_seen]
if never_cited:
    print(f"\n=== BIBITEM NEVER CITED ({len(never_cited)}) ===")
    for k in never_cited:
        print(f"  [{key_to_num[k]}] {k}")
