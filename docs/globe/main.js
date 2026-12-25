import { createFlatMap } from './flat-map.js';

const $ = (selector) => document.querySelector(selector);
const root = document.documentElement;
const stage = $('#stage');
const tip = $('#tip');
const move = $('#move');
const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
const wide = matchMedia('(min-width: 900px)');

const text = {
  en: {
    title: 'ESP around the world',
    globe: 'Globe with one water molecule for each work above the countries and regions of its authors. The list has the same data.',
    pause: 'Pause',
    move: 'Play',
    works: (n) => `${n} ${n === 1 ? 'work' : 'works'}`,
    self: (n) => `${n} ${n === 1 ? 'self-citation' : 'self-citations'}`,
    selfWork: 'self-citation',
    join: ', ',
  },
  zh: {
    title: 'ESP 在世界各地',
    globe: '地球，每篇文献是一个水分子，位于其作者单位所在的国家和地区上方。列表包含相同的数据。',
    pause: '暂停',
    move: '播放',
    works: (n) => `${n} 篇文献`,
    self: (n) => `其中自引 ${n} 篇`,
    selfWork: '自引',
    join: '，',
  },
};
const t = () => text[root.lang];
const nameOf = (region) => region[root.lang];

async function load(file) {
  const response = await fetch(new URL(file, import.meta.url));
  if (!response.ok) throw new Error(`${file}: ${response.status}`);
  return response.json();
}

const globeCode = import('./globe.js'); // loads at the same time as the data
globeCode.catch(() => {}); // handled below
const [data, land] = await Promise.all([load('data/citations.json'), load('data/land.json')])
  .catch((error) => { $('#error').hidden = false; throw error; });
const { regions, works } = data;

for (const node of document.querySelectorAll('[data-n]')) {
  node.textContent = node.dataset.n === 'regions' ? regions.length : data[node.dataset.n];
}

let map = null; // until the globe is ready
let hovered = null;
let selected = null;
let moving = !reducedMotion.matches;

const summary = (region) => [
  t().works(region.works), ...(region.self_citations ? [t().self(region.self_citations)] : []),
].join(t().join);
const note = (work) => [work.date.slice(0, 7), ...(work.self_citation ? [t().selfWork] : [])].join(t().join);

function create(tag, content, parent) {
  const node = document.createElement(tag);
  if (content !== undefined) node.textContent = content;
  parent?.append(node);
  return node;
}

/** Emphasize a place or a work on the globe while the pointer or the keyboard focus is on `node`. */
function pointFrom(node, region, work = null) {
  const start = () => map?.point(region.code, work);
  const stop = () => map?.point(null);
  node.addEventListener('pointerenter', start);
  node.addEventListener('pointerleave', stop);
  node.addEventListener('focusin', (event) => { if (event.target.matches(':focus-visible')) start(); });
  node.addEventListener('focusout', stop);
}

const buttons = new Map(); // place -> its button in the list
/** Fill the list of places, or the works of the selected place, in the current language. */
function fillList() {
  const itemOf = (region) => {
    const item = create('li');
    const button = create('button', undefined, item);
    button.type = 'button';
    create('span', nameOf(region), button);
    if (region.works > 1) {
      // One dot for each work, as on the globe. Self-citations are open circles.
      const dots = create('i', undefined, button);
      for (let i = 0; i < region.works; i++) create('i', undefined, dots).className = i < region.works - region.self_citations ? '' : 'self';
      create('b', region.works, button);
    }
    button.addEventListener('click', () => { map?.select(region.code); show({ region, work: null }, true); });
    pointFrom(button, region);
    buttons.set(region, button);
    return item;
  };
  $('#list .several').replaceChildren(...regions.filter((region) => region.works > 1).map(itemOf));
  $('#list .single').replaceChildren(...regions.filter((region) => region.works === 1).map(itemOf));
}

function fillDetail() {
  const { region, work: active } = selected;
  $('#detail h2').textContent = nameOf(region);
  $('#detail .note').textContent = summary(region);
  $('#detail ol').replaceChildren(...works.filter((w) => w.countries.includes(region.code)).map((work) => {
    const item = create('li');
    item.classList.toggle('active', work === active);
    const link = create('a', work.title, item);
    link.href = work.doi ?? `https://openalex.org/${work.id}`;
    create('span', note(work), item);
    pointFrom(item, region, work);
    return item;
  }));
}

/** Show the works of a place, or the list of places if `next` is null. */
function show(next, focus = false) {
  map?.point(null);
  const before = selected;
  selected = next;
  $('#list').hidden = Boolean(next);
  $('#detail').hidden = !next;
  if (next) {
    fillDetail();
    $('#detail li.active')?.scrollIntoView({ block: 'nearest' });
    if (focus) $('#back').focus({ preventScroll: true });
    if (focus && !wide.matches) stage.scrollIntoView({ block: 'nearest', behavior: reducedMotion.matches ? 'auto' : 'smooth' });
  } else if (focus && before) {
    buttons.get(before.region).focus({ preventScroll: true });
  }
}

function onHover(next, at) {
  if (next?.region !== hovered?.region || next?.work !== hovered?.work) {
    hovered = next;
    tip.hidden = !next;
    if (next) fillTip();
  }
  if (!next) return;
  const x = Math.min(Math.max(at.x - tip.offsetWidth / 2, 8), stage.clientWidth - tip.offsetWidth - 8);
  const above = at.y - at.r - tip.offsetHeight - 10;
  tip.style.transform = `translate(${Math.round(x)}px, ${Math.round(above >= 0 ? above : at.y + at.r + 26)}px)`;
}

function fillTip() {
  const { region, work } = hovered;
  tip.children[0].textContent = work ? work.title : nameOf(region);
  tip.children[1].textContent = work ? note(work) : summary(region);
}

function setMoving(value) {
  moving = value;
  map?.setMoving(value);
  move.classList.toggle('paused', !value);
  move.title = value ? t().pause : t().move;
  move.setAttribute('aria-label', move.title);
}

function goBack() {
  map?.select(null);
  show(null, true);
}

function setLanguage(lang) {
  root.lang = lang;
  document.title = t().title;
  stage.setAttribute('aria-label', t().globe);
  setMoving(moving);
  fillList();
  if (selected) fillDetail();
  if (hovered) fillTip();
  map?.relabel();
}
setLanguage(root.lang);

const options = { land, regions, works, nameOf, onHover, onSelect: (next) => show(next) };
try {
  const { createGlobe } = await globeCode;
  map = createGlobe(stage, {
    ...options,
    moving,
    animate: () => !reducedMotion.matches,
    view: { lat: 34, lon: 72 },
    // On a wide screen the globe stands left of the text.
    place: (width, height) => (wide.matches
      ? { x: 0.325 * width, y: 0.52 * height, r: Math.min(0.4 * height, 0.265 * width) }
      : { x: width / 2, y: height / 2, r: Math.min(0.41 * width, 0.42 * height) }),
  });
  move.hidden = false;
} catch (error) {
  console.warn('The globe is not available, so a flat map is shown.', error);
  stage.replaceChildren();
  $('#flat-note').hidden = false;
  for (const node of document.querySelectorAll('.molecules')) node.hidden = true;
  map = createFlatMap(stage, options);
}

move.addEventListener('click', () => setMoving(!moving));
$('#back').addEventListener('click', goBack);
document.addEventListener('keydown', (event) => { if (event.key === 'Escape' && selected) goBack(); });
reducedMotion.addEventListener('change', () => setMoving(!reducedMotion.matches));
for (const link of document.querySelectorAll('.language')) {
  link.addEventListener('click', (event) => {
    event.preventDefault();
    history.replaceState(null, '', link.href);
    setLanguage(link.hreflang);
  });
}
if (selected) map.select(selected.region.code); // chosen in the list before the globe was ready
