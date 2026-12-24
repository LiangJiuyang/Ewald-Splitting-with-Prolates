// Interactive globe, drawn like a molecular simulation. Land consists of small atoms.
// Each work is a water molecule above every country or region of its authors, and a line
// joins two places that share a work.

import * as THREE from 'three';
import { OrbitControls } from './vendor/three/OrbitControls.js';

const DEG = Math.PI / 180;
const FOV = 30;
const ATOM_SPACING = 1.05; // degrees
const MOLECULE = 0.025; // radius of the oxygen atom, in units of the globe radius
const CLUSTER_SPACING = 0.041; // distance scale between the molecules of one place
const SUN = new THREE.Vector3(-0.62, 0.58, 0.53).normalize(); // relative to the camera
const NEAR = 0.86; // distance of the camera when a place is selected, relative to the full view

const toVector = (lat, lon, r = 1) => new THREE.Vector3(
  r * Math.cos(lat * DEG) * Math.sin(lon * DEG),
  r * Math.sin(lat * DEG),
  r * Math.cos(lat * DEG) * Math.cos(lon * DEG),
);

/** Repeatable random numbers from 0 to 1, so that every visit shows the same scene. */
function randomNumbers(seed) {
  return () => {
    seed = (seed * 16807) % 2147483647;
    return seed / 2147483647;
  };
}

/** Longitudes where the circle of latitude `lat` crosses a coastline, sorted. */
function crossings(land, lat) {
  const result = [];
  for (const ring of land) {
    for (let i = 1; i < ring.length; i++) {
      const [x1, y1] = ring[i - 1];
      const [x2, y2] = ring[i];
      if ((y1 > lat) !== (y2 > lat)) result.push(x1 + ((lat - y1) / (y2 - y1)) * (x2 - x1));
    }
  }
  return result.sort((a, b) => a - b);
}

function points(positions, colors, material) {
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geometry.setAttribute('tint', new THREE.Float32BufferAttribute(colors, 3));
  return new THREE.Points(geometry, material);
}

/** Land as atoms. Each point is shaded in the fragment shader as a sphere in sunlight. */
function landAtoms(land, pixelScale) {
  const random = randomNumbers(7);
  const positions = [];
  const colors = [];
  const top = new THREE.Color('#b9cbd8');
  const bottom = new THREE.Color('#7e9cb8');
  const color = new THREE.Color();
  for (let lat = -90 + ATOM_SPACING / 2; lat < 90; lat += ATOM_SPACING) {
    const x = crossings(land, lat);
    const n = Math.max(1, Math.round((360 * Math.cos(lat * DEG)) / ATOM_SPACING));
    for (let i = 0, k = 0; i < n; i++) {
      const lon = -180 + (360 * (i + 0.5)) / n;
      while (k < x.length && x[k] < lon) k++;
      if (k % 2 === 0) continue; // an even number of coastlines to the west: sea
      positions.push(...toVector(lat, lon, 1.002 + 0.003 * random()));
      color.lerpColors(bottom, top, (Math.sin(lat * DEG) + 1) / 2).multiplyScalar(0.72 + 0.36 * random());
      colors.push(color.r, color.g, color.b);
    }
  }
  return points(positions, colors, new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    uniforms: { sun: { value: SUN }, size: { value: 0.8 * ATOM_SPACING * DEG }, pixelScale },
    vertexShader: `
      attribute vec3 tint;
      uniform vec3 sun;
      uniform float size, pixelScale;
      varying vec3 vTint;
      varying float vDay;
      void main() {
        vec4 p = modelViewMatrix * vec4(position, 1.0);
        vTint = tint;
        vDay = smoothstep(-0.35, 0.65, dot(normalize(normalMatrix * position), sun));
        gl_PointSize = size * pixelScale / -p.z;
        gl_Position = projectionMatrix * p;
      }`,
    fragmentShader: `
      uniform vec3 sun;
      varying vec3 vTint;
      varying float vDay;
      void main() {
        vec2 c = vec2(gl_PointCoord.x, 1.0 - gl_PointCoord.y) * 2.0 - 1.0;
        float r2 = dot(c, c);
        if (r2 > 1.0) discard;
        vec3 n = vec3(c, sqrt(1.0 - r2));
        float diffuse = max(dot(n, sun), 0.0);
        float shine = pow(max(dot(n, normalize(sun + vec3(0.0, 0.0, 1.0))), 0.0), 30.0);
        vec3 color = vTint * (0.2 + 0.8 * diffuse) * mix(0.09, 0.95, vDay) + 0.12 * shine * vDay;
        gl_FragColor = vec4(color, 1.0 - smoothstep(0.75, 1.0, r2));
        #include <colorspace_fragment>
      }`,
  }));
}

function ocean() {
  return new THREE.Mesh(new THREE.SphereGeometry(0.996, 128, 80), new THREE.ShaderMaterial({
    uniforms: { sun: { value: SUN } },
    vertexShader: `
      varying vec3 vNormal, vView;
      void main() {
        vec4 p = modelViewMatrix * vec4(position, 1.0);
        vNormal = normalMatrix * normal;
        vView = -p.xyz;
        gl_Position = projectionMatrix * p;
      }`,
    fragmentShader: `
      uniform vec3 sun;
      varying vec3 vNormal, vView;
      void main() {
        vec3 n = normalize(vNormal), v = normalize(vView);
        float day = smoothstep(-0.35, 0.85, dot(n, sun));
        vec3 color = mix(vec3(0.0025, 0.0042, 0.009), vec3(0.010, 0.022, 0.046), day);
        color += vec3(0.16, 0.22, 0.30) * pow(max(dot(n, normalize(sun + v)), 0.0), 14.0) * 0.16;
        color += vec3(0.12, 0.22, 0.34) * pow(1.0 - max(dot(n, v), 0.0), 4.5) * (0.05 + day);
        gl_FragColor = vec4(color, 1.0);
        #include <colorspace_fragment>
      }`,
  }));
}

/** Light of the atmosphere around the globe: a square behind it that always faces the camera. */
function atmosphere() {
  return new THREE.Mesh(new THREE.PlaneGeometry(4, 4), new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    uniforms: { sun: { value: SUN }, edge: { value: 1 } },
    vertexShader: `
      varying vec2 vAt;
      void main() {
        vAt = position.xy;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }`,
    fragmentShader: `
      uniform vec3 sun;
      uniform float edge;
      varying vec2 vAt;
      void main() {
        float r = length(vAt);
        float side = 0.5 + 0.5 * dot(vAt / r, normalize(sun.xy));
        float d = max(r - edge, 0.0);
        float glow = (0.34 * exp(-38.0 * d) + 0.07 * exp(-6.0 * d)) * mix(0.02, 1.0, side * side * side);
        gl_FragColor = vec4(vec3(0.42, 0.62, 0.85) * glow * (1.0 - smoothstep(1.5, 2.0, r)), 1.0);
        #include <colorspace_fragment>
      }`,
  }));
}

function stars() {
  const random = randomNumbers(42);
  const positions = [];
  const colors = [];
  for (let i = 0; i < 700; i++) {
    const z = 2 * random() - 1;
    const angle = 2 * Math.PI * random();
    const r = 12 * Math.sqrt(1 - z * z);
    positions.push(r * Math.cos(angle), 12 * z, r * Math.sin(angle));
    const light = 0.08 + 0.5 * random() ** 5;
    const warm = random();
    colors.push(light * (0.75 + 0.25 * warm), light * 0.88, light * (1 - 0.2 * warm));
  }
  return points(positions, colors, new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    uniforms: { pixels: { value: Math.min(window.devicePixelRatio, 2) } },
    vertexShader: `
      attribute vec3 tint;
      uniform float pixels;
      varying vec3 vTint;
      void main() {
        vTint = tint;
        gl_PointSize = pixels * (1.4 + 1.6 * tint.g);
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }`,
    fragmentShader: `
      varying vec3 vTint;
      void main() {
        float a = 1.0 - smoothstep(0.3, 1.0, length(gl_PointCoord * 2.0 - 1.0));
        gl_FragColor = vec4(vTint, a);
        #include <colorspace_fragment>
      }`,
  }));
}

/** Line between two places, with a charge that travels along it. */
function link(from, to, width, time, offset) {
  const angle = from.angleTo(to);
  const axis = new THREE.Vector3().crossVectors(from, to).normalize();
  const path = [];
  for (let i = 0; i <= 48; i++) {
    const s = i / 48;
    path.push(from.clone().applyAxisAngle(axis, s * angle)
      .multiplyScalar(1.03 + (0.03 + 0.075 * angle) * Math.sin(Math.PI * s)));
  }
  const tube = new THREE.TubeGeometry(new THREE.CatmullRomCurve3(path), 96, width, 8);
  return new THREE.Mesh(tube, new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    uniforms: { time, offset: { value: offset }, speed: { value: 0.16 / Math.max(angle, 0.35) } },
    vertexShader: `
      varying float vAlong;
      void main() {
        vAlong = uv.x;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }`,
    fragmentShader: `
      uniform float time, offset, speed;
      varying float vAlong;
      void main() {
        float behind = fract(time * speed + offset - vAlong);
        float pulse = exp(-11.0 * behind);
        vec3 color = mix(vec3(0.42, 0.50, 0.58), vec3(1.0, 0.72, 0.52), pulse);
        gl_FragColor = vec4(color * (0.2 + 0.75 * pulse), 1.0);
        #include <colorspace_fragment>
      }`,
  }));
}

/** Soft shadows of the molecules on the ground. */
function softShadows(count) {
  const mesh = new THREE.InstancedMesh(new THREE.CircleGeometry(1, 32), new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    vertexShader: `
      varying vec2 vAt;
      void main() {
        vAt = position.xy;
        gl_Position = projectionMatrix * modelViewMatrix * instanceMatrix * vec4(position, 1.0);
      }`,
    fragmentShader: `
      varying vec2 vAt;
      void main() {
        float d = 1.0 - smoothstep(0.1, 1.0, length(vAt));
        gl_FragColor = vec4(0.002, 0.005, 0.012, 0.82 * d);
      }`,
  }), count);
  mesh.frustumCulled = false;
  return mesh;
}

/**
 * Draw the scene in `container` and return its controls. Throws if WebGL is missing.
 *
 * regions       places with code, lat, lon and works (their number)
 * works         works with the codes of their countries
 * view          { lat, lon } at the start
 * place         (width, height) => { x, y, r }: center and radius of the globe in pixels
 * nameOf        (region) => text of its label; without it there are no labels
 * onHover       ({ region, work }, { x, y, r }) or (null) for the thing below the pointer
 * onSelect      ({ region, work }) or (null) after a click
 */
export function createGlobe(container, {
  land, regions, works, view, place, nameOf,
  moving = true, animate = () => true, onHover = () => {}, onSelect = () => {},
}) {
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  const canvas = renderer.domElement;
  container.append(canvas);

  const time = { value: 0 };
  const pixelScale = { value: 1 };
  const scene = new THREE.Scene();
  scene.background = new THREE.Color('#070b13'); // the color of the page
  const camera = new THREE.PerspectiveCamera(FOV, 1, 0.1, 30);
  camera.position.copy(toVector(view.lat, view.lon, 5));
  const sunlight = new THREE.DirectionalLight('#fff1e0', 3.1);
  sunlight.position.copy(SUN);
  camera.add(sunlight);
  const air = atmosphere();
  const atoms = landAtoms(land, pixelScale);
  const sky = stars();
  // Draw these before the lights and lines, in this order.
  sky.renderOrder = -3;
  air.renderOrder = -2;
  atoms.renderOrder = -1;
  scene.add(camera, new THREE.AmbientLight('#b4c4da', 0.95), sky, air, ocean(), atoms);

  // Molecules. A place with many works gets a cluster, packed like the seeds of a sunflower.
  const most = Math.max(1, ...regions.map((r) => r.works));
  const shrink = Math.min(1, 0.17 / (CLUSTER_SPACING * Math.sqrt(most)));
  const places = [];
  const molecules = [];
  const random = randomNumbers(11);
  for (const region of regions) {
    const up = toVector(region.lat, region.lon);
    const east = new THREE.Vector3(0, 1, 0).cross(up).normalize();
    const north = up.clone().cross(east);
    const here = works.filter((work) => work.countries.includes(region.code));
    const radius = shrink * (CLUSTER_SPACING * Math.sqrt(here.length) + MOLECULE);
    const item = { region, up, radius, label: null, partners: new Set() };
    here.forEach((work, i) => {
      const r = here.length === 1 ? 0 : shrink * CLUSTER_SPACING * Math.sqrt(i + 0.5);
      const angle = i * 2.39996;
      molecules.push({
        item, region, work, size: 1,
        up: up.clone().addScaledVector(east, r * Math.cos(angle)).addScaledVector(north, r * Math.sin(angle)).normalize(),
        phase: 2 * Math.PI * random(),
        spin: new THREE.Vector3(random() - 0.5, random() - 0.5, random() - 0.5).normalize(),
        at: new THREE.Vector3(),
      });
    });
    places.push(item);
  }
  const sphere = new THREE.SphereGeometry(1, 28, 20);
  const spheres = (color, count) => {
    const mesh = new THREE.InstancedMesh(sphere, new THREE.MeshPhysicalMaterial({
      color, roughness: 0.55, clearcoat: 0.35, clearcoatRoughness: 0.4, sheen: 0.4, sheenRoughness: 0.6,
    }), count);
    mesh.frustumCulled = false;
    scene.add(mesh);
    return mesh;
  };
  const oxygen = spheres('#e2693f', molecules.length);
  const hydrogen = spheres('#ece8e1', 2 * molecules.length);
  const shadows = softShadows(molecules.length);
  scene.add(shadows);

  // Lines between the places of each work. More shared works make a thicker line.
  const shared = new Map();
  for (const { countries } of works) {
    countries.forEach((a, i) => countries.slice(i + 1).forEach((b) => {
      shared.set(`${a} ${b}`, (shared.get(`${a} ${b}`) ?? 0) + 1);
    }));
  }
  const byCode = new Map(places.map((item) => [item.region.code, item]));
  for (const [pair, count] of shared) {
    const [a, b] = pair.split(' ').map((code) => byCode.get(code).up);
    byCode.get(pair.split(' ')[0]).partners.add(pair.split(' ')[1]);
    byCode.get(pair.split(' ')[1]).partners.add(pair.split(' ')[0]);
    scene.add(link(a, b, 0.0011 * Math.sqrt(count), time, random()));
  }

  const controls = new OrbitControls(camera, canvas);
  controls.enablePan = false;
  controls.enableZoom = false; // the wheel scrolls the page
  controls.rotateSpeed = 0.55;
  controls.autoRotateSpeed = 0.5;
  controls.minPolarAngle = 25 * DEG;
  controls.maxPolarAngle = 150 * DEG;
  canvas.style.touchAction = 'pan-y'; // a vertical swipe scrolls the page

  let hovered = null; // { item, molecule }
  let selected = null;
  let dragging = false;
  let flight = null;
  let dirty = true;
  let distance = 5; // of the camera in the full view
  let zoom = 1; // actual distance, relative to the full view

  const matrix = new THREE.Matrix4();
  const turn = new THREE.Quaternion();
  const offset = new THREE.Vector3();
  const sun = new THREE.Vector3();
  const front = new THREE.Vector3(0, 0, 1);
  const flatScale = new THREE.Vector3();
  function moveMolecules() {
    const t = time.value;
    sun.copy(SUN).applyQuaternion(camera.quaternion);
    molecules.forEach((m, i) => {
      const grow = shrink * m.size;
      const height = 1.026 + 1.25 * MOLECULE * shrink + 0.007 * Math.sin(1.7 * t + m.phase);
      m.at.copy(m.up).multiplyScalar(height);
      m.at.x += 0.004 * Math.sin(2.3 * t + 3 * m.phase);
      m.at.z += 0.004 * Math.sin(1.9 * t + 5 * m.phase);
      // The shadow falls on the side away from the sun.
      offset.copy(m.up).addScaledVector(sun, -0.022).normalize();
      turn.setFromUnitVectors(front, offset);
      shadows.setMatrixAt(i, matrix.compose(offset.multiplyScalar(1.011), turn, flatScale.setScalar(2.1 * MOLECULE * grow)));
      turn.setFromAxisAngle(m.spin, m.phase + 0.55 * t);
      const o = MOLECULE * grow;
      const h = 0.62 * o;
      oxygen.setMatrixAt(i, matrix.makeScale(o, o, o).setPosition(m.at));
      for (const side of [-1, 1]) {
        offset.set(side * 0.79, 0.61, 0).multiplyScalar(1.12 * o).applyQuaternion(turn).add(m.at);
        hydrogen.setMatrixAt(2 * i + (side + 1) / 2, matrix.makeScale(h, h, h).setPosition(offset));
      }
    });
    oxygen.instanceMatrix.needsUpdate = true;
    hydrogen.instanceMatrix.needsUpdate = true;
    shadows.instanceMatrix.needsUpdate = true;
  }

  const point = new THREE.Vector3();
  /** Place of a point near the surface in pixels, with the radius `r`, or null if it is on the back. */
  function locate(position, up, r) {
    const away = point.copy(camera.position).sub(position).length();
    if (point.dot(up) / away < 0.1) return null;
    point.copy(position).project(camera);
    return {
      x: ((point.x + 1) / 2) * canvas.clientWidth,
      y: ((1 - point.y) / 2) * canvas.clientHeight,
      r: (r * pixelScale.value) / renderer.getPixelRatio() / away,
    };
  }
  const locateMolecule = (m) => locate(m.at, m.up, 1.5 * MOLECULE * shrink * m.size);
  const locateItem = (item) => locate(offset.copy(item.up).multiplyScalar(1.03), item.up, item.radius);

  /** The molecule or place at the pointer. Fingers get a larger margin than a mouse. */
  function pick(event) {
    const box = canvas.getBoundingClientRect();
    const [x, y] = [event.clientX - box.left, event.clientY - box.top];
    const margin = event.pointerType === 'touch' ? 20 : 5;
    let best = null;
    let bestGap = margin;
    for (const molecule of molecules) {
      const at = locateMolecule(molecule);
      const gap = at ? Math.hypot(x - at.x, y - at.y) - at.r : Infinity;
      if (gap < bestGap) [best, bestGap] = [{ item: molecule.item, molecule }, gap];
    }
    if (best) return best;
    const item = places.find(({ box: b }) => b && x > b.x && x < b.x + b.w && y > b.y && y < b.y + b.h);
    return item ? { item, molecule: null } : null;
  }

  function setHovered(next) {
    if (next?.item === hovered?.item && next?.molecule === hovered?.molecule) return;
    hovered = next;
    canvas.style.cursor = next ? 'pointer' : 'grab';
    dirty = true;
  }

  function flyTo(up, nextZoom, seconds = 1.1) {
    const from = new THREE.Spherical().setFromVector3(camera.position);
    const to = up ? new THREE.Spherical().setFromVector3(up) : from.clone();
    to.phi = Math.min(Math.max(to.phi, 48 * DEG), 125 * DEG);
    to.theta = from.theta + Math.atan2(Math.sin(to.theta - from.theta), Math.cos(to.theta - from.theta));
    from.radius = zoom;
    to.radius = nextZoom;
    flight = { from, to, seconds, t: animate() ? 0 : 1 };
  }

  function select(next) {
    if (next) flyTo(next.item.up, NEAR);
    else if (selected) flyTo(null, 1);
    selected = next?.item ?? null;
    dirty = true;
  }

  let pressed = null;
  canvas.addEventListener('pointermove', (event) => {
    if (event.pointerType !== 'touch' && !dragging) setHovered(pick(event));
  });
  canvas.addEventListener('pointerleave', () => setHovered(null));
  canvas.addEventListener('pointerdown', (event) => { pressed = event; });
  canvas.addEventListener('pointerup', (event) => {
    if (!pressed || Math.hypot(event.clientX - pressed.clientX, event.clientY - pressed.clientY) > 6) return;
    const next = pick(event);
    if (!next && !selected) return;
    select(next);
    onSelect(next && { region: next.item.region, work: next.molecule?.work ?? null });
  });
  controls.addEventListener('start', () => { dragging = true; flight = null; setHovered(null); });
  controls.addEventListener('end', () => { dragging = false; });

  // Labels
  const labels = document.createElement('div');
  labels.className = 'labels';
  labels.setAttribute('aria-hidden', 'true'); // the list next to the globe has the same names
  container.append(labels);
  function relabel() {
    if (!nameOf) return;
    for (const item of places) {
      item.label ??= labels.appendChild(document.createElement('span'));
      item.label.textContent = nameOf(item.region);
      item.width = item.label.offsetWidth;
      item.height = item.label.offsetHeight;
    }
    dirty = true;
  }
  relabel();
  document.fonts?.ready.then(relabel);

  /** Without a selection only places with several works have a label, and the one at the pointer. */
  const wanted = (item) => item === selected || item === hovered?.item
    || (selected ? selected.partners.has(item.region.code) : item.region.works > 1);

  /** Put the labels below their places. If two overlap, the place with fewer works has none. */
  function moveLabels() {
    const used = [];
    const first = (item) => (item === selected || item === hovered?.item ? 1 : 0);
    for (const item of [...places].sort((a, b) => first(b) - first(a) || b.region.works - a.region.works)) {
      const at = item.label && locateItem(item);
      item.box = null;
      if (at) {
        const x = Math.min(Math.max(at.x - item.width / 2, 2), canvas.clientWidth - item.width - 2);
        item.box = { x, y: at.y + at.r + 4, w: item.width, h: item.height };
        item.label.style.transform = `translate(${x.toFixed(1)}px, ${item.box.y.toFixed(1)}px)`;
      }
      if (!wanted(item)) item.box = null;
      if (item.box && used.some((b) => item.box.x < b.x + b.w + 3 && b.x < item.box.x + item.box.w + 3
        && item.box.y < b.y + b.h + 2 && b.y < item.box.y + item.box.h + 2)) item.box = null;
      if (item.label) {
        item.label.classList.toggle('shown', Boolean(item.box));
        item.label.classList.toggle('active', Boolean(first(item)));
      }
      if (item.box) used.push(item.box);
    }
  }

  function resize() {
    const { clientWidth: width, clientHeight: height } = container;
    if (!width || !height) return;
    renderer.setSize(width, height);
    const globe = place(width, height);
    const tangent = Math.tan((FOV / 2) * DEG);
    distance = 1 / Math.sin(Math.atan((globe.r * tangent) / (height / 2)));
    camera.position.setLength(zoom * distance);
    camera.aspect = width / height;
    camera.setViewOffset(width, height, width / 2 - globe.x, height / 2 - globe.y, width, height);
    pixelScale.value = (renderer.getPixelRatio() * height) / 2 / tangent;
    dirty = true;
  }
  new ResizeObserver(resize).observe(container);
  resize();
  if (moving) {
    // Entrance: come closer while the globe turns to the first view.
    zoom = 1.45;
    camera.position.copy(toVector(view.lat + 12, view.lon - 95, zoom * distance));
    flyTo(toVector(view.lat, view.lon), 1, 2.6);
  }

  const approach = (from, to, delta) => (Math.abs(to - from) < 0.002 ? to : from + (to - from) * Math.min(1, 9 * delta));
  const timer = new THREE.Timer();
  function tick(now) {
    timer.update(now);
    const delta = Math.min(timer.getDelta(), 0.25);
    if (flight) {
      flight.t = Math.min(1, flight.t + delta / flight.seconds);
      const s = flight.t * flight.t * (3 - 2 * flight.t);
      const mix = (key) => flight.from[key] + s * (flight.to[key] - flight.from[key]);
      zoom = mix('radius');
      camera.position.setFromSphericalCoords(zoom * distance, mix('phi'), mix('theta'));
      if (flight.t === 1) flight = null;
      dirty = true;
    }
    controls.enableDamping = animate();
    controls.autoRotate = moving && !hovered && !selected && !dragging && !flight;
    if (controls.update(delta)) dirty = true;
    if (moving) {
      time.value += delta;
      dirty = true;
    }
    if (!dirty) return;
    dirty = false;

    for (const molecule of molecules) {
      const target = molecule === hovered?.molecule ? 1.4 : 1;
      molecule.size = animate() ? approach(molecule.size, target, delta) : target;
      if (molecule.size !== target) dirty = true;
    }
    camera.updateMatrixWorld();
    moveMolecules();
    air.quaternion.copy(camera.quaternion);
    // Radius of the outline of the globe in the plane through its center.
    air.material.uniforms.edge.value = 1 / Math.sqrt(1 - 1 / camera.position.lengthSq());
    renderer.render(scene, camera);
    moveLabels();
    const at = hovered && (hovered.molecule ? locateMolecule(hovered.molecule) : locateItem(hovered.item));
    onHover(at ? { region: hovered.item.region, work: hovered.molecule?.work ?? null } : null, at);
  }
  // Draw only while the globe is on the screen.
  new IntersectionObserver(([entry]) => {
    renderer.setAnimationLoop(entry.isIntersecting ? tick : null);
  }).observe(container);

  return {
    setMoving(value) { moving = value; dirty = true; },
    relabel,
    /** Turn the globe to a place and select it. With null, return to the full view. */
    select(code) { select(byCode.has(code) ? { item: byCode.get(code) } : null); },
  };
}
