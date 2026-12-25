# With thanks to researchers around the world

A static page with a globe that shows the author affiliations of works that cite the [ESP paper](https://doi.org/10.1038/s41467-026-73232-8). It has no build step and no server code.

Every water molecule stands for one work. A work with authors in several countries or regions has a molecule in each of them, joined by lines. In the list, every dot stands for one work. Browsers without WebGL get a flat map.

## View it locally

```bash
python3 -m http.server 8000 --directory docs
```

Then open <http://localhost:8000/globe/>. Add `?lang=zh` or `?lang=en` to choose the language.

## Update the data

The workflow [`update-globe.yml`](../../.github/workflows/update-globe.yml) does this on the first day of every month and commits the result to `main`. To start it at another time, open the Actions tab on GitHub, choose "Update the globe page" and then "Run workflow". By hand:

```bash
python3 docs/globe/tools/update_citations.py
```

```bash
node docs/globe/tools/make_preview.mjs
```

The first script gets the citing works from [OpenAlex](https://openalex.org), and writes `data/citations.json` and the number of countries and regions in the README of the repository. It stops without writing if its counts differ from the counts by country that OpenAlex reports, or if many works have disappeared since the last update. The second script needs Node.js 22 or later and Google Chrome. It takes the pictures for the README from `tools/preview.html`: the turning globe `docs/images/citation-globe.webp`, and `docs/images/citation-globe.png` for visitors who prefer less motion. The workflow runs it only if the works have changed.

A work counts once in every country or region where its authors have an affiliation, so the counts can add up to more than the number of works. Works without an affiliation in OpenAlex are not on the map. A self-citation is a work that shares an author with the ESP paper. The script compares names, because OpenAlex can have several IDs for one person.

## Files from other projects

| File | Source | License |
|:---|:---|:---|
| `vendor/three/` | [three.js](https://threejs.org) 0.185.0, unchanged files of the npm package | [MIT](vendor/three/LICENSE) |
| `data/land.json` | [Natural Earth](https://www.naturalearthdata.com), 1:110m land | Public domain |
| `tools/regions.json` | Label positions from Natural Earth, names from [Unicode CLDR](https://cldr.unicode.org) | Public domain, [Unicode License](https://www.unicode.org/license.txt) |

`tools/make_map_data.mjs` creates the last two files. The map has coastlines only and no borders.
