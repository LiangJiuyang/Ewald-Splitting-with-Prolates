// Flat map as SVG. It replaces the globe in browsers without WebGL and has the same interface.

const SVG = 'http://www.w3.org/2000/svg';
const [LEFT, TOP, WIDTH, HEIGHT] = [-180, -84, 360, 144];

function element(name, attributes, parent) {
  const node = document.createElementNS(SVG, name);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  parent?.append(node);
  return node;
}

export function createFlatMap(container, { land, regions, onActive }) {
  const svg = element('svg', { viewBox: `${LEFT} ${TOP} ${WIDTH} ${HEIGHT}`, class: 'flat-map' });
  const path = land.map((ring) => `M${ring.map(([x, y]) => `${x} ${-y}`).join('L')}Z`).join('');
  element('path', { d: path, 'fill-rule': 'evenodd', class: 'land' }, svg);

  const unit = Math.min(2, 7 / Math.sqrt(Math.max(1, ...regions.map((r) => r.works))));
  let selected = null;
  let hovered = null;

  const markers = new Map(regions.map((region) => [region.code, element('circle', {
    cx: region.lon, cy: -region.lat, r: unit * Math.sqrt(region.works), class: 'marker',
  }, svg)]));

  function update() {
    const active = hovered ?? selected;
    for (const [code, circle] of markers) circle.classList.toggle('active', code === active?.code);
    // The container has the aspect ratio of the map, so one scale is enough.
    const scale = container.clientWidth / WIDTH;
    onActive(active, active && {
      x: (active.lon - LEFT) * scale,
      y: (-active.lat - TOP) * scale,
      r: unit * Math.sqrt(active.works) * scale,
    }, selected);
  }

  for (const region of regions) {
    const circle = markers.get(region.code);
    circle.addEventListener('pointerenter', () => { hovered = region; update(); });
    circle.addEventListener('pointerleave', () => { hovered = null; update(); });
    circle.addEventListener('click', (event) => { event.stopPropagation(); selected = region; update(); });
  }
  svg.addEventListener('click', () => { selected = null; update(); });
  new ResizeObserver(update).observe(container);
  container.append(svg);

  return {
    setRotating() {},
    select(code) { selected = regions.find((r) => r.code === code) ?? null; update(); },
  };
}
