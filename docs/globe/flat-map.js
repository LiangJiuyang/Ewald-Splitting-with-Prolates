// Flat map as SVG. It replaces the globe in browsers without WebGL and has the same interface.

const SVG = 'http://www.w3.org/2000/svg';

function element(name, attributes, parent) {
  const node = document.createElementNS(SVG, name);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  parent?.append(node);
  return node;
}

export function createFlatMap(container, { land, regions, onHover, onSelect }) {
  const svg = element('svg', { viewBox: '-180 -84 360 144', class: 'flat-map' });
  const path = land.map((ring) => `M${ring.map(([x, y]) => `${x} ${-y}`).join('L')}Z`).join('');
  element('path', { d: path, 'fill-rule': 'evenodd', class: 'land' }, svg);

  const unit = Math.min(2, 7 / Math.sqrt(Math.max(1, ...regions.map((r) => r.works))));
  let selected = null;
  const markers = new Map(regions.map((region) => [region.code, element('circle', {
    cx: region.lon, cy: -region.lat, r: unit * Math.sqrt(region.works), class: 'marker',
  }, svg)]));

  function select(region) {
    selected = region;
    for (const [code, circle] of markers) circle.classList.toggle('active', code === selected?.code);
  }

  for (const region of regions) {
    const circle = markers.get(region.code);
    circle.addEventListener('pointerenter', () => {
      const [a, b] = [circle.getBoundingClientRect(), container.getBoundingClientRect()];
      onHover({ region, work: null }, {
        x: a.x - b.x + a.width / 2, y: a.y - b.y + a.height / 2, r: a.width / 2,
      });
    });
    circle.addEventListener('pointerleave', () => onHover(null));
    circle.addEventListener('click', (event) => {
      event.stopPropagation();
      select(region);
      onSelect({ region, work: null });
    });
  }
  svg.addEventListener('click', () => { select(null); onSelect(null); });
  container.append(svg);

  return {
    setMoving() {},
    relabel() {},
    select(code) { select(regions.find((r) => r.code === code) ?? null); },
    point(code) { for (const [key, circle] of markers) circle.classList.toggle('pointed', key === code); },
  };
}
