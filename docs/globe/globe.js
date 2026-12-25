// Interactive globe, drawn like a molecular simulation. Land consists of small atoms.
// Each work is a water molecule above every country or region of its authors, and a line
// joins the molecules of the same work.

import * as THREE from 'three';
import { OrbitControls } from './vendor/three/OrbitControls.js';

const DEG = Math.PI / 180;
const FOV = 30;
const ATOMS = 48000; // on the whole globe, if there were no sea
const GOLDEN_ANGLE = Math.PI * (3 - Math.sqrt(5));
const MOLECULE = 0.025; // radius of the oxygen atom, in units of the globe radius
const CLUSTER_SPACING = 0.041; // distance scale between the molecules of one place
const LOOP = 16; // seconds after which the motion of the molecules and lines repeats
const RATE = (2 * Math.PI) / LOOP;
const HEIGHT = 1.026 + 1.25 * MOLECULE; // of the molecules, from the center of the globe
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

/** Function that tells whether a point is on land: it counts the coastlines to its east. */
function landTest(land) {
  const rows = Array.from({ length: 180 }, () => []); // coastlines by degree of latitude
  for (const ring of land) {
    for (let i = 1; i < ring.length; i++) {
      const [x1, y1] = ring[i - 1];
      const [x2, y2] = ring[i];
      const last = Math.floor(Math.max(y1, y2)) + 90;
      for (let row = Math.floor(Math.min(y1, y2)) + 90; row <= last; row++) rows[row]?.push([x1, y1, x2, y2]);
    }
  }
  return (lat, lon) => {
    let inside = false;
    for (const [x1, y1, x2, y2] of rows[Math.min(Math.floor(lat) + 90, 179)]) {
      if ((y1 > lat) !== (y2 > lat) && x1 + ((lat - y1) / (y2 - y1)) * (x2 - x1) > lon) inside = !inside;
    }
    return inside;
  };
}

/** Even directions in space: points on a spiral from pole to pole, a golden angle apart. */
function* spiral(count) {
  for (let i = 0; i < count; i++) {
    const y = 1 - (2 * i + 1) / count;
    const r = Math.sqrt(1 - y * y);
    const angle = i * GOLDEN_ANGLE;
    yield new THREE.Vector3(r * Math.sin(angle), y, r * Math.cos(angle));
  }
}

// Noise below one step of brightness. It hides the bands in the dark gradients.
const DITHER = 'fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453) / 255.0';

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
  const isLand = landTest(land);
  for (const p of spiral(ATOMS)) {
    if (!isLand(Math.asin(p.y) / DEG, Math.atan2(p.x, p.z) / DEG)) continue;
    color.lerpColors(bottom, top, (p.y + 1) / 2).multiplyScalar(0.78 + 0.28 * random());
    colors.push(color.r, color.g, color.b);
    positions.push(...p.multiplyScalar(1.002 + 0.003 * random()));
  }
  return points(positions, colors, new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    uniforms: { sun: { value: SUN }, size: { value: 0.8 * Math.sqrt((4 * Math.PI) / ATOMS) }, pixelScale },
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
        gl_FragColor.rgb += ${DITHER};
      }`,
  }));
}

/** Light of the atmosphere around the globe: a square behind it that always faces the camera. */
function atmosphere() {
  return new THREE.Mesh(new THREE.PlaneGeometry(4, 4), new THREE.ShaderMaterial({
    depthTest: false, // drawn first, below everything else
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
        gl_FragColor.rgb += min(gl_FragColor.b * 60.0, 1.0) * ${DITHER};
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

/** Surroundings that the molecules reflect: a dark room with a few soft lamps. */
function studio(renderer) {
  const room = new THREE.Scene();
  room.background = new THREE.Color('#10161f');
  const lamp = (color, strength, size, ...at) => {
    const mesh = new THREE.Mesh(new THREE.PlaneGeometry(size, size), new THREE.MeshBasicMaterial({
      color: new THREE.Color(color).multiplyScalar(strength), side: THREE.DoubleSide,
    }));
    mesh.position.set(...at);
    mesh.lookAt(0, 0, 0);
    room.add(mesh);
  };
  lamp('#fff3e6', 7, 4, -5, 5, 3);
  lamp('#8fb4d8', 2.2, 5, 6, 1, -1);
  lamp('#5f86ad', 1.2, 7, 0, -6, 1);
  const generator = new THREE.PMREMGenerator(renderer);
  const { texture } = generator.fromScene(room, 0.03);
  generator.dispose();
  return texture;
}

/** Line between two molecules of the same work, with a charge that travels along it. */
function link(from, to, time, random) {
  const angle = from.angleTo(to);
  const axis = new THREE.Vector3().crossVectors(from, to).normalize();
  const lift = (0.03 + 0.075 * angle) * (0.88 + 0.24 * random());
  const path = [];
  for (let i = 0; i <= 48; i++) {
    const s = i / 48;
    path.push(from.clone().applyAxisAngle(axis, s * angle).multiplyScalar(HEIGHT + lift * Math.sin(Math.PI * s)));
  }
  const tube = new THREE.TubeGeometry(new THREE.CatmullRomCurve3(path), 96, 0.0011, 6);
  return new THREE.Mesh(tube, new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    uniforms: {
      time,
      offset: { value: random() },
      speed: { value: Math.ceil((0.16 * LOOP) / Math.max(angle, 0.35)) / LOOP },
      strength: { value: 1 },
      drawn: { value: 1 }, // part of the line that is visible during the entrance
    },
    vertexShader: `
      varying float vAlong;
      void main() {
        vAlong = uv.x;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }`,
    fragmentShader: `
      uniform float time, offset, speed, strength, drawn;
      varying float vAlong;
      void main() {
        if (vAlong > drawn) discard;
        float behind = fract(time * speed + offset - vAlong);
        float pulse = exp(-11.0 * behind);
        vec3 color = mix(vec3(0.42, 0.50, 0.58), vec3(1.0, 0.72, 0.52), pulse);
        gl_FragColor = vec4(color * (0.2 + 0.75 * pulse) * strength, 1.0);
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
        gl_FragColor = vec4(0.002, 0.005, 0.012, 0.7 * d);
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
  scene.environment = studio(renderer);
  const camera = new THREE.PerspectiveCamera(FOV, 1, 0.1, 30);
  camera.position.copy(toVector(view.lat, view.lon, 5));
  const sunlight = new THREE.DirectionalLight('#fff1e0', 2.4);
  sunlight.position.copy(SUN);
  camera.add(sunlight);
  const air = atmosphere();
  const atoms = landAtoms(land, pixelScale);
  const sky = stars();
  // Draw the air first of all, and the stars and atoms before the lines.
  air.renderOrder = -3;
  sky.renderOrder = -2;
  atoms.renderOrder = -1;
  scene.add(camera, sky, air, ocean(), atoms);

  // Molecules. A place with many works gets a cluster, packed like the seeds of a sunflower.
  const most = Math.max(1, ...regions.map((r) => r.works));
  const shrink = Math.min(1, 0.17 / (CLUSTER_SPACING * Math.sqrt(most)));
  const places = [];
  const molecules = [];
  // The works appear one after another at the start, the oldest first.
  const order = [...works].sort((a, b) => a.date.localeCompare(b.date));
  const birth = (work) => 1 + (1.8 * order.indexOf(work)) / works.length;
  const random = randomNumbers(11);
  for (const region of regions) {
    const up = toVector(region.lat, region.lon);
    const east = new THREE.Vector3(0, 1, 0).cross(up).normalize();
    const north = up.clone().cross(east);
    const here = works.filter((work) => work.countries.includes(region.code));
    const radius = shrink * (CLUSTER_SPACING * Math.sqrt(here.length) + MOLECULE);
    const item = { region, up, radius, label: null, side: [0, 1], opacity: 0, partners: new Set() };
    here.forEach((work, i) => {
      const r = here.length === 1 ? 0 : shrink * CLUSTER_SPACING * Math.sqrt(i + 0.5);
      const angle = i * GOLDEN_ANGLE;
      molecules.push({
        item, region, work, size: 1, grown: 1, born: birth(work),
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
      color, roughness: 0.42, clearcoat: 0.5, clearcoatRoughness: 0.28,
    }), count);
    mesh.frustumCulled = false;
    scene.add(mesh);
    return mesh;
  };
  const oxygen = spheres('#e2693f', molecules.length);
  const hydrogen = spheres('#ece8e1', 2 * molecules.length);
  const shadows = softShadows(molecules.length);
  scene.add(shadows);

  const byCode = new Map(places.map((item) => [item.region.code, item]));
  const lines = [];
  for (const work of works) {
    const same = molecules.filter((m) => m.work === work);
    same.forEach((a, i) => same.slice(i + 1).forEach((b) => {
      a.item.partners.add(b.region.code);
      b.item.partners.add(a.region.code);
      const mesh = link(a.up, b.up, time, random);
      scene.add(mesh);
      lines.push({ work, ends: [a.item, b.item], born: birth(work) + 0.3, strength: 1, uniforms: mesh.material.uniforms });
    }));
  }

  const controls = new OrbitControls(camera, canvas);
  controls.enablePan = false;
  controls.enableZoom = false; // the wheel scrolls the page
  controls.rotateSpeed = 0.55;
  controls.dampingFactor = 0.08;
  controls.autoRotateSpeed = 0.5;
  controls.minPolarAngle = 25 * DEG;
  controls.maxPolarAngle = 150 * DEG;
  canvas.style.touchAction = 'pan-y'; // a vertical swipe scrolls the page

  let hovered = null; // { item, work } at the pointer
  let pointed = null; // { item, work } at the pointer in the text next to the globe
  let selected = null; // { item, work }
  let age = moving ? 0 : Infinity; // seconds since the entrance began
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
      const grow = shrink * m.size * m.grown;
      m.at.copy(m.up).multiplyScalar(HEIGHT + 0.007 * Math.sin(4 * RATE * t + m.phase));
      m.at.x += 0.004 * Math.sin(6 * RATE * t + 3 * m.phase);
      m.at.z += 0.004 * Math.sin(5 * RATE * t + 5 * m.phase);
      // The shadow falls on the side away from the sun.
      offset.copy(m.up).addScaledVector(sun, -0.022).normalize();
      turn.setFromUnitVectors(front, offset);
      shadows.setMatrixAt(i, matrix.compose(offset.multiplyScalar(1.011), turn, flatScale.setScalar(2.1 * MOLECULE * grow)));
      turn.setFromAxisAngle(m.spin, m.phase + RATE * t);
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

  /** The work or place at the pointer. Fingers get a larger margin than a mouse. */
  function pick(event) {
    const box = canvas.getBoundingClientRect();
    const [x, y] = [event.clientX - box.left, event.clientY - box.top];
    const margin = event.pointerType === 'touch' ? 20 : 5;
    let best = null;
    let bestGap = margin;
    for (const molecule of molecules) {
      const at = locateMolecule(molecule);
      const gap = at ? Math.hypot(x - at.x, y - at.y) - at.r : Infinity;
      if (gap < bestGap) [best, bestGap] = [molecule, gap];
    }
    if (best) return { item: best.item, work: best.work };
    const item = places.find(({ box: b }) => b && x > b.x && x < b.x + b.w && y > b.y && y < b.y + b.h);
    return item ? { item, work: null } : null;
  }

  function setHovered(next) {
    if (next?.item === hovered?.item && next?.work === hovered?.work) return;
    hovered = next;
    canvas.style.cursor = next ? 'pointer' : 'grab';
    dirty = true;
  }

  /** What the scene emphasizes: the thing at the pointer, or else the selection. */
  const focus = () => hovered ?? pointed ?? selected;

  function strengthOf({ work, ends }) {
    const now = focus();
    if (!now) return 1;
    if (now.work) return work === now.work ? 2 : 0.3;
    return ends.includes(now.item) ? 1.5 : 0.3;
  }

  function sizeOf({ item, work }) {
    const now = hovered ?? pointed ?? (selected?.work && selected);
    if (!now) return 1;
    if (now.work) return work === now.work ? 1.4 : 1;
    return item === now.item ? 1.15 : 1;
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
    selected = next;
    dirty = true;
  }

  function approach(from, to, delta, tolerance = 0.002) {
    return Math.abs(to - from) < tolerance ? to : from + (to - from) * Math.min(1, 9 * delta);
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
    setHovered(null);
    select(next);
    onSelect(next && { region: next.item.region, work: next.work });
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

  /**
   * Labels to show: the place at the pointer, the places of its work, and the selected place with
   * its partners. Without any of these, only places with several works have a label.
   */
  function wanted(item) {
    const now = focus();
    if (item === now?.item || item === selected?.item) return true;
    if (now?.work) return now.work.countries.includes(item.region.code);
    return now ? now.item.partners.has(item.region.code) : item.region.works > 1;
  }

  const sides = [[0, 1], [1, 0], [-1, 0], [0, -1]]; // below, right, left, above
  /** Put each label next to its place, where it covers no other label and no molecule. */
  function moveLabels(delta) {
    const { clientWidth: width, clientHeight: height } = canvas;
    const dots = molecules.map((m) => ({ item: m.item, at: locateMolecule(m) })).filter((dot) => dot.at);
    const used = [];
    const first = (item) => (item === selected?.item || item === focus()?.item ? 1 : 0);
    const isFree = (item, { x, y, w, h }) => x > 2 && x + w < width - 2 && y > 2 && y + h < height - 2
      && !used.some((b) => x < b.x + b.w + 3 && b.x < x + w + 3 && y < b.y + b.h + 2 && b.y < y + h + 2)
      && !dots.some((dot) => dot.item !== item && Math.hypot(
        dot.at.x - Math.min(Math.max(dot.at.x, x), x + w), dot.at.y - Math.min(Math.max(dot.at.y, y), y + h),
      ) < 0.9 * dot.at.r);
    for (const item of [...places].sort((a, b) => first(b) - first(a) || b.region.works - a.region.works)) {
      if (!item.label) continue;
      const at = locateItem(item);
      const isShown = Boolean(item.box);
      item.box = null;
      if (at) {
        const { width: w, height: h } = item;
        // Near the edge of the globe a cluster is seen from the side, so it is narrower.
        const thick = Math.min(1, (1.6 * MOLECULE * shrink) / item.radius);
        const [rx, ry] = [0, 1].map((axis) => at.r * (thick + (1 - thick)
          * Math.sqrt(1 - Math.min(1, item.up.dot(point.setFromMatrixColumn(camera.matrixWorld, axis)) ** 2))));
        const boxAt = ([x, y]) => ({
          x: at.x + x * (rx + w / 2 + 4) - w / 2, y: at.y + y * (ry + h / 2 + 5) - h / 2, w, h,
        });
        // Stay on the same side as long as possible.
        const side = [item.side, ...sides].find((candidate) => isFree(item, boxAt(candidate)));
        if (wanted(item) && (side || first(item))) {
          if (side) item.side = side;
          item.box = boxAt(item.side);
          item.box.x = Math.min(Math.max(item.box.x, 2), width - w - 2);
          used.push(item.box);
        }
        // Slide to a new side, but follow the globe without delay.
        const target = item.box ?? boxAt(item.side);
        const jump = !isShown || !animate();
        item.shiftX = jump ? target.x - at.x : approach(item.shiftX, target.x - at.x, delta, 0.5);
        item.shiftY = jump ? target.y - at.y : approach(item.shiftY, target.y - at.y, delta, 0.5);
        if (item.shiftX !== target.x - at.x || item.shiftY !== target.y - at.y) dirty = true;
        item.label.style.transform = `translate(${(at.x + item.shiftX).toFixed(1)}px, ${(at.y + item.shiftY).toFixed(1)}px)`;
      }
      const target = item.box && age > 3.4 ? 1 : 0;
      item.opacity = animate() ? approach(item.opacity, target, delta, 0.01) : target;
      if (item.opacity !== target) dirty = true;
      item.label.style.opacity = item.opacity.toFixed(2);
      item.label.classList.toggle('shown', target === 1);
      item.label.classList.toggle('active', Boolean(first(item)));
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

  /** Overshoot a little at the end, like a molecule that finds its place. */
  const settle = (x) => 1 + 2.2 * (x - 1) ** 3 + 1.2 * (x - 1) ** 2;
  const clamp = (x) => Math.min(Math.max(x, 0), 1);
  const timer = new THREE.Timer();
  function tick(now) {
    timer.update(now);
    step(Math.min(timer.getDelta(), 0.25));
  }

  /** Move everything by `delta` seconds and draw it if something has changed. */
  function step(delta) {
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
      time.value = (time.value + delta) % LOOP;
      dirty = true;
    }
    if (age < 6) {
      age = animate() ? age + delta : Infinity;
      dirty = true;
    }
    if (!dirty) return;
    dirty = false;

    for (const molecule of molecules) {
      const target = sizeOf(molecule);
      molecule.size = animate() ? approach(molecule.size, target, delta) : target;
      molecule.grown = Math.max(1e-3, settle(clamp((age - molecule.born) / 0.6)));
      if (molecule.size !== target) dirty = true;
    }
    for (const line of lines) {
      const target = strengthOf(line);
      line.strength = animate() ? approach(line.strength, target, delta) : target;
      line.uniforms.strength.value = line.strength;
      line.uniforms.drawn.value = clamp((age - line.born) / 0.9);
      if (line.strength !== target) dirty = true;
    }
    camera.updateMatrixWorld();
    moveMolecules();
    air.quaternion.copy(camera.quaternion);
    scene.environmentRotation.setFromQuaternion(camera.quaternion); // the lamps move with the sun
    // Radius of the outline of the globe in the plane through its center.
    air.material.uniforms.edge.value = 1 / Math.sqrt(1 - 1 / camera.position.lengthSq());
    renderer.render(scene, camera);
    moveLabels(delta);
    const at = hovered && (hovered.work
      ? locateMolecule(molecules.find((m) => m.item === hovered.item && m.work === hovered.work))
      : locateItem(hovered.item));
    onHover(at ? { region: hovered.item.region, work: hovered.work } : null, at);
  }
  canvas.addEventListener('webglcontextrestored', () => {
    scene.environment = studio(renderer);
    dirty = true;
  });
  // Draw only while the globe is on the screen.
  new IntersectionObserver(([entry]) => {
    renderer.setAnimationLoop(entry.isIntersecting ? tick : null);
  }).observe(container);

  return {
    loop: LOOP,
    /** Draw one picture of a film: the time in seconds, and the place below the camera. */
    draw(seconds, lat, lon, delta) {
      time.value = seconds;
      camera.position.copy(toVector(lat, lon, zoom * distance));
      camera.updateMatrixWorld();
      sky.quaternion.copy(camera.quaternion); // the stars stand still in the picture
      dirty = true;
      step(delta);
    },
    setMoving(value) { moving = value; dirty = true; },
    relabel,
    /** Turn the globe to a place and select it. With null, return to the full view. */
    select(code) { select(byCode.has(code) ? { item: byCode.get(code), work: null } : null); },
    /** Emphasize a place, or one of its works, while the pointer is on it in the text. */
    point(code, work = null) {
      pointed = byCode.has(code) ? { item: byCode.get(code), work } : null;
      dirty = true;
    },
  };
}
