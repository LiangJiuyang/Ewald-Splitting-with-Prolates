import { createFlatMap } from './flat-map.js';

const $ = (selector) => document.querySelector(selector);
const root = document.documentElement;
const stage = $('#stage');
const tip = $('#tip');
const rotate = $('#rotate');
const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');

const text = {
  en: {
    title: 'ESP around the world',
    globe: 'Globe with one marker for each country or region. The table lists the same data.',
    pause: 'Pause rotation',
    rotate: 'Rotate globe',
    works: (r) => `${r.works} ${r.works === 1 ? 'work' : 'works'}, ${r.self_citations} ${r.self_citations === 1 ? 'self-citation' : 'self-citations'}`,
  },
  zh: {
    title: 'ESP 在世界各地',
    globe: '地球，每个国家或地区有一个标记。表格列出相同的数据。',
    pause: '暂停旋转',
    rotate: '旋转地球',
    works: (r) => `${r.works} 篇文献，其中自引 ${r.self_citations} 篇`,
  },
};
const lang = () => root.lang;

async function load(file) {
  const response = await fetch(new URL(file, import.meta.url));
  if (!response.ok) throw new Error(`${file}: ${response.status}`);
  return response.json();
}

function fillNumbers(data) {
  const numbers = { ...data, regions: data.regions.length };
  for (const node of document.querySelectorAll('[data-n]')) node.textContent = numbers[node.dataset.n];
}

function fillTable(regions, onSelect) {
  const unit = Math.min(8, 30 / Math.sqrt(regions[0]?.works ?? 1));
  return new Map(regions.map((region) => {
    const row = $('#rows').insertRow();
    row.innerHTML = `<th scope="row"><button type="button"><i class="dot"></i><span class="en"></span><span class="zh"></span></button></th>
      <td>${region.works}</td><td>${region.self_citations}</td>`;
    row.querySelector('.dot').style.setProperty('--size', `${unit * Math.sqrt(region.works)}px`);
    row.querySelector('.en').textContent = region.en;
    row.querySelector('.zh').textContent = region.zh;
    row.addEventListener('click', () => onSelect(region));
    return [region.code, row];
  }));
}

const [data, land] = await Promise.all([load('data/citations.json'), load('data/land.json')])
  .catch((error) => { $('#error').hidden = false; throw error; });

let map;
let active = null;
let selected = null;
let rotating = !reducedMotion.matches;

const rows = fillTable(data.regions, (region) => {
  map.select(region === selected ? null : region.code);
  stage.scrollIntoView({ block: 'nearest', behavior: reducedMotion.matches ? 'auto' : 'smooth' });
});
fillNumbers(data);

/** Show the label of the active region next to its marker, and mark the row of the selected region. */
function onActive(region, at, nextSelected) {
  if (region !== active) {
    active = region;
    tip.hidden = !region;
    if (region) labelTip();
  }
  if (region) {
    const x = Math.min(Math.max(at.x - tip.offsetWidth / 2, 0), stage.clientWidth - tip.offsetWidth);
    const above = at.y - at.r - tip.offsetHeight - 10;
    const y = above >= 0 ? above : at.y + at.r + 10;
    tip.style.transform = `translate(${Math.round(x)}px, ${Math.round(y)}px)`;
  }
  if (nextSelected !== selected) {
    selected = nextSelected;
    for (const [code, row] of rows) {
      row.classList.toggle('selected', code === selected?.code);
      row.querySelector('button').setAttribute('aria-pressed', code === selected?.code);
    }
  }
}

function labelTip() {
  tip.children[0].textContent = active[lang()];
  tip.children[1].textContent = text[lang()].works(active);
}

function setLanguage(next) {
  root.lang = next;
  document.title = text[next].title;
  stage.setAttribute('aria-label', text[next].globe);
  rotate.textContent = rotating ? text[next].pause : text[next].rotate;
  if (active) labelTip();
}

function setRotating(value) {
  rotating = value;
  map.setRotating(value);
  rotate.textContent = value ? text[lang()].pause : text[lang()].rotate;
}

const options = { land, regions: data.regions, onActive };
try {
  const { createGlobe } = await import('./globe.js');
  map = createGlobe(stage, {
    ...options, view: { lat: 24, lon: 62 }, rotating, animate: () => !reducedMotion.matches,
  });
  rotate.hidden = false;
} catch (error) {
  console.warn('The globe is not available, so a flat map is shown.', error);
  stage.replaceChildren();
  $('#flat-note').hidden = false;
  map = createFlatMap(stage, options);
}

rotate.addEventListener('click', () => setRotating(!rotating));
reducedMotion.addEventListener('change', () => setRotating(!reducedMotion.matches));
for (const link of document.querySelectorAll('.language')) {
  link.addEventListener('click', (event) => {
    event.preventDefault();
    history.replaceState(null, '', link.href);
    setLanguage(link.hreflang);
  });
}
setLanguage(lang());
