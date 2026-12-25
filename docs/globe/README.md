# ESP around the world

A static page with a globe that shows the author affiliations of works that cite the [ESP paper](https://doi.org/10.1038/s41467-026-73232-8). It has no build step and no server code.

Every water molecule stands for one work. A work with authors in several countries or regions has a molecule in each of them, joined by lines. In the list, every dot stands for one work, and an open circle is a self-citation. Browsers without WebGL get a flat map.

## View it locally

```bash
python3 -m http.server 8000 --directory docs
```

Then open <http://localhost:8000/globe/>. Add `?lang=zh` or `?lang=en` to choose the language.

## Update the data

```bash
python3 docs/globe/tools/update_citations.py
```

The script gets the citing works from [OpenAlex](https://openalex.org) and writes `data/citations.json` with the date. It stops without writing if its counts differ from the counts by country that OpenAlex reports.

A work counts once in every country or region where its authors have an affiliation, so the counts can add up to more than the number of works. Works without an affiliation in OpenAlex are not on the map. A self-citation is a work that shares an author with the ESP paper. The script compares names, because OpenAlex can have several IDs for one person. Check new entries by hand.

## Preview image

`docs/images/citation-globe.png` is a picture of `tools/preview.html`. To renew it after a data update, start the local server and run Chrome:

```bash
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless=new \
  --window-size=1000,430 --force-device-scale-factor=1.5 --default-background-color=00000000 \
  --virtual-time-budget=6000 --screenshot=docs/images/citation-globe.png \
  http://localhost:8000/globe/tools/preview.html
```

## Files from other projects

| File | Source | License |
|:---|:---|:---|
| `vendor/three/` | [three.js](https://threejs.org) 0.185.0, unchanged files of the npm package | [MIT](vendor/three/LICENSE) |
| `data/land.json` | [Natural Earth](https://www.naturalearthdata.com), 1:110m land | Public domain |
| `tools/regions.json` | Label positions from Natural Earth, names from [Unicode CLDR](https://cldr.unicode.org) | Public domain, [Unicode License](https://www.unicode.org/license.txt) |

`tools/make_map_data.mjs` creates the last two files. The map has coastlines only and no borders.
