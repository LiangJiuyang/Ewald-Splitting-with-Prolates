// Convert Natural Earth files to the two small files that the globe needs.
// This has to be run only when the map itself changes.
//
//   node make_map_data.mjs ne_110m_land.geojson ne_50m_admin_0_countries.geojson
//
// Input:  https://github.com/nvkelso/natural-earth-vector/tree/master/geojson
//         (public domain)
// Output: ../data/land.json   coastlines as rings of [longitude, latitude]
//         regions.json        ISO code -> label position and names. The names
//                             are from Unicode CLDR, as provided by Node.js.

import { readFileSync, writeFileSync } from 'node:fs';

const [landFile, countriesFile] = process.argv.slice(2);
const read = (file) => JSON.parse(readFileSync(file, 'utf8')).features;
const write = (file, text) => writeFileSync(new URL(file, import.meta.url), text + '\n');
const round = (x) => Math.round(x * 100) / 100;

const rings = read(landFile).flatMap((f) =>
  f.geometry.type === 'Polygon' ? f.geometry.coordinates : f.geometry.coordinates.flat());
write('../data/land.json', JSON.stringify(rings.map((ring) => ring.map((p) => p.map(round)))));

const names = (locale, style) => new Intl.DisplayNames([locale], { type: 'region', style });
const en = names('en', 'long');
const enShort = names('en', 'short');
const zh = names('zh', 'long');
const useShort = new Set(['HK', 'MO', 'PS']);

const regions = {};
for (const { properties: p } of read(countriesFile)) {
  const code = p.ISO_A2_EH;
  if (!/^[A-Z]{2}$/.test(code) || code in regions) continue;
  regions[code] = {
    lat: round(p.LABEL_Y),
    lon: round(p.LABEL_X),
    en: (useShort.has(code) ? enShort : en).of(code),
    zh: zh.of(code).replace('特别行政区', ''),
  };
}
const lines = Object.keys(regions).sort().map((c) => `  "${c}": ${JSON.stringify(regions[c])}`);
write('regions.json', `{\n${lines.join(',\n')}\n}`);
