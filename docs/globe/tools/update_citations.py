#!/usr/bin/env python3
"""Get the works that cite the ESP paper from OpenAlex and count them by country or region.

Usage: python3 update_citations.py

Writes ../data/citations.json and the numbers in the README of the repository.
Needs Python 3.9 or later and no other packages.

A work counts once for each country or region in the affiliations of its authors.
A self-citation is a work that shares an author with the ESP paper. The counts are
compared with the group_by answer of OpenAlex, and nothing is written if they differ
or if many works have disappeared since the last time.
"""

import datetime
import json
import re
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

PAPER = "W4415198463"  # doi:10.1038/s41467-026-73232-8

HERE = Path(__file__).resolve().parent
OUTPUT = HERE.parent / "data" / "citations.json"
README = HERE.parents[2] / "README.md"


def get(path, **params):
    url = f"https://api.openalex.org/{path}?{urllib.parse.urlencode(params)}"
    request = urllib.request.Request(url, headers={"User-Agent": "esp-citation-globe"})
    for wait in (5, 20, 60, None):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return json.load(response)
        except (urllib.error.URLError, TimeoutError) as error:
            # Try again if OpenAlex is busy or out of reach, but not after a wrong request.
            code = getattr(error, "code", 429)
            if wait is None or (code != 429 and code < 500):
                raise
            time.sleep(wait)


def short_id(url):
    return url.rsplit("/", 1)[-1]


def name_key(name):
    """Name without accents, hyphens and initials: 'Alex H. Barnett' -> 'alex barnett'."""
    name = unicodedata.normalize("NFKD", name)
    name = "".join(c for c in name if not unicodedata.combining(c)).lower()
    return " ".join(w for w in re.findall(r"\w+", name) if len(w) > 1)


def plain_title(title):
    """Title without LaTeX marks: '\\(\\mathrm{log}\\) N' -> 'log N'."""
    return " ".join(re.sub(r"\\\(|\\\)|\\mathrm|[{}]", "", title).split())


def citing_works():
    cursor = "*"
    while cursor:
        page = get("works", filter=f"cites:{PAPER}", cursor=cursor, **{"per-page": 200})
        yield from page["results"]
        cursor = page["meta"]["next_cursor"] if page["results"] else None


def count_by_country():
    answer = get("works", filter=f"cites:{PAPER}", group_by="authorships.countries")
    return {short_id(g["key"]): g["count"] for g in answer["group_by"]}


def replace_once(pattern, new, text):
    text, n = re.subn(pattern, new, text)
    if n != 1:
        raise SystemExit(f"Found {n} instead of 1 matches of {pattern!r} in {README}")
    return text


def new_readme(result):
    """README with the numbers of `result` in the section about the globe."""
    day = datetime.date.fromisoformat(result["date"])
    text = README.read_text(encoding="utf-8")
    text = replace_once(r"shows the \d+ countries and regions",
                        f"shows the {len(result['regions'])} countries and regions", text)
    return replace_once(
        r"of \d+ works that cite the ESP paper \(\[OpenAlex\]\(https://openalex\.org\), [^)]*\)",
        f"of {result['citing_works']} works that cite the ESP paper "
        f"([OpenAlex](https://openalex.org), {day.day} {day:%B %Y})", text)


def main():
    regions = json.loads((HERE / "regions.json").read_text(encoding="utf-8"))
    paper = get(f"works/{PAPER}")
    # OpenAlex sometimes has several IDs for one person, so authors are matched by name.
    paper_authors = {name_key(a["author"]["display_name"]) for a in paper["authorships"]}

    works = []
    total, own = Counter(), Counter()
    for work in citing_works():
        codes = sorted({c for a in work["authorships"] for c in a["countries"]})
        authors = {name_key(a["author"]["display_name"]) for a in work["authorships"]}
        works.append({
            "id": short_id(work["id"]),
            "title": plain_title(work["title"] or "Untitled"),
            "doi": work["doi"],
            "date": work["publication_date"],
            "countries": codes,
            "self_citation": bool(authors & paper_authors),
        })
        total.update(codes)
        if works[-1]["self_citation"]:
            own.update(codes)

    expected = count_by_country()
    if dict(total) != expected:
        raise SystemExit(f"Counts {dict(total)} differ from group_by {expected}")

    unknown = sorted(set(total) - set(regions))
    if unknown:
        raise SystemExit(f"No position for {unknown} in regions.json")

    before = json.loads(OUTPUT.read_text(encoding="utf-8"))["citing_works"] if OUTPUT.exists() else 0
    if len(works) < 0.8 * before:
        raise SystemExit(f"Only {len(works)} works instead of {before}. Is the answer complete?")

    result = {
        "source": "https://openalex.org",
        "date": datetime.datetime.now(datetime.timezone.utc).date().isoformat(),
        "paper": {"id": PAPER, "title": paper["title"], "doi": paper["doi"]},
        "citing_works": len(works),
        "self_citations": sum(w["self_citation"] for w in works),
        "without_country": sum(not w["countries"] for w in works),
        "regions": [
            {"code": code, "works": n, "self_citations": own[code], **regions[code]}
            for code, n in sorted(total.items(), key=lambda x: (-x[1], regions[x[0]]["en"]))
        ],
        "works": sorted(works, key=lambda w: (w["date"], w["id"]), reverse=True),
    }
    readme = new_readme(result)
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    README.write_text(readme, encoding="utf-8")

    print(f"{result['citing_works']} citing works, {result['self_citations']} self-citations, "
          f"{result['without_country']} without a country")
    for r in result["regions"]:
        print(f"{r['works']:4d}  {r['en']} ({r['self_citations']} self-citations)")
    print(f"Wrote {OUTPUT} and {README}")


if __name__ == "__main__":
    main()
