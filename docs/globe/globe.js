// Interactive globe. Land is drawn as small spheres, like the atoms in the
// figure of the benchmark systems. Each country or region has one prolate
// spheroid whose cross-section is proportional to the number of works.

import * as THREE from 'three';
import { OrbitControls } from './vendor/three/OrbitControls.js';

const DEG = Math.PI / 180;
const FOV = 30;
const ATOM_SPACING = 1.45; // degrees
const MAX_RADIUS = 0.085; // largest marker, in units of the globe radius
const UNIT_RADIUS = 0.027; // marker of a single work, if the largest one allows it
const PICK_DISTANCE = 22; // pixels around a marker that still select it

const toVector = (lat, lon, r = 1) => new THREE.Vector3(
  r * Math.cos(lat * DEG) * Math.sin(lon * DEG),
  r * Math.sin(lat * DEG),
  r * Math.cos(lat * DEG) * Math.cos(lon * DEG),
);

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

function landAtoms(land) {
  const positions = [];
  const colors = [];
  const top = new THREE.Color('#3fdcea');
  const bottom = new THREE.Color('#2470f0');
  const color = new THREE.Color();
  for (let lat = -90 + ATOM_SPACING / 2; lat < 90; lat += ATOM_SPACING) {
    const x = crossings(land, lat);
    const n = Math.max(1, Math.round((360 * Math.cos(lat * DEG)) / ATOM_SPACING));
    color.lerpColors(bottom, top, (Math.sin(lat * DEG) + 1) / 2);
    for (let i = 0, k = 0; i < n; i++) {
      const lon = -180 + (360 * (i + 0.5)) / n;
      while (k < x.length && x[k] < lon) k++;
      if (k % 2 === 0) continue; // an even number of coastlines to the west: sea
      positions.push(...toVector(lat, lon, 1.006));
      colors.push(color.r, color.g, color.b);
    }
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geometry.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
  return new THREE.Points(geometry, new THREE.PointsMaterial({
    map: sphereTexture(),
    vertexColors: true,
    transparent: true,
    depthWrite: false,
    // three.js leaves the field of view out of the point size.
    size: (0.98 * ATOM_SPACING * DEG) / Math.tan((FOV / 2) * DEG),
  }));
}

/** Picture of a shaded grey sphere. It is multiplied with the color of the atom. */
function sphereTexture() {
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = 64;
  const context = canvas.getContext('2d');
  const shade = context.createRadialGradient(24, 21, 2, 32, 32, 31);
  shade.addColorStop(0, '#ffffff');
  shade.addColorStop(0.5, '#e4e4e4');
  shade.addColorStop(1, '#757575');
  context.fillStyle = shade;
  context.beginPath();
  context.arc(32, 32, 30, 0, 2 * Math.PI);
  context.fill();
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  return texture;
}

function lines(points, color, opacity) {
  return new THREE.LineSegments(
    new THREE.BufferGeometry().setFromPoints(points),
    new THREE.LineBasicMaterial({ color, opacity, transparent: true }),
  );
}

function coastlines(land) {
  const points = [];
  for (const ring of land) {
    for (let i = 1; i < ring.length; i++) {
      const [a, b] = [ring[i - 1], ring[i]];
      // Edges along the border of the flat map are not coastlines.
      if (Math.abs(a[0]) > 179.9 && Math.abs(b[0]) > 179.9) continue;
      if (a[1] < -89.9 || b[1] < -89.9) continue;
      points.push(toVector(a[1], a[0], 1.002), toVector(b[1], b[0], 1.002));
    }
  }
  return lines(points, '#5fb4dc', 0.4);
}

function mesh() {
  const points = [];
  const step = 3;
  for (let lon = -180; lon < 180; lon += 15) {
    for (let lat = -75; lat < 75; lat += step) {
      points.push(toVector(lat, lon), toVector(lat + step, lon));
    }
  }
  for (let lat = -75; lat <= 75; lat += 15) {
    for (let lon = -180; lon < 180; lon += step) {
      points.push(toVector(lat, lon), toVector(lat, lon + step));
    }
  }
  return lines(points, '#8fb6e6', 0.13);
}

function ocean() {
  return new THREE.Mesh(
    new THREE.SphereGeometry(0.996, 96, 64),
    new THREE.ShaderMaterial({
      uniforms: {
        center: { value: new THREE.Color('#12336f') },
        edge: { value: new THREE.Color('#0a1a3d') },
      },
      vertexShader: `
        varying vec3 vNormal;
        varying vec3 vView;
        void main() {
          vec4 p = modelViewMatrix * vec4(position, 1.0);
          vNormal = normalize(normalMatrix * normal);
          vView = normalize(-p.xyz);
          gl_Position = projectionMatrix * p;
        }`,
      fragmentShader: `
        uniform vec3 center;
        uniform vec3 edge;
        varying vec3 vNormal;
        varying vec3 vView;
        void main() {
          float facing = max(dot(normalize(vNormal), normalize(vView)), 0.0);
          float rim = pow(1.0 - facing, 5.0);
          gl_FragColor = vec4(mix(edge, center, facing) + rim * vec3(0.10, 0.28, 0.48), 1.0);
          #include <colorspace_fragment>
        }`,
    }),
  );
}

/**
 * Draw the globe in `container` and return its controls. Throws if WebGL is missing.
 *
 * onActive(region, position, selected) is called after each change of the picture. `region`
 * is the hovered region, else the selected one, or null if there is none or it is on the
 * back. `position` is its place in the container in pixels.
 */
export function createGlobe(container, { land, regions, view, rotating = true, animate = () => true, onActive = () => {} }) {
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  const canvas = renderer.domElement;
  container.append(canvas);

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(FOV, 1, 0.1, 20);
  camera.position.copy(toVector(view.lat, view.lon, 4.5));
  const sun = new THREE.DirectionalLight('#ffffff', 2.6);
  sun.position.set(-1.2, 1.6, 1);
  camera.add(sun);
  scene.add(camera, new THREE.AmbientLight('#ffffff', 1.3));
  scene.add(ocean(), mesh(), coastlines(land), landAtoms(land));

  const unit = Math.min(UNIT_RADIUS, MAX_RADIUS / Math.sqrt(Math.max(1, ...regions.map((r) => r.works))));
  const sphere = new THREE.SphereGeometry(1, 40, 28);
  const markers = regions.map((region) => {
    const radius = unit * Math.sqrt(region.works);
    const up = toVector(region.lat, region.lon);
    const marker = new THREE.Mesh(sphere, new THREE.MeshPhongMaterial({
      color: '#f2683c', specular: '#8a5a48', shininess: 45, emissive: '#000000',
    }));
    marker.scale.set(radius, 1.55 * radius, radius);
    marker.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), up);
    marker.position.copy(up).multiplyScalar(1 + 0.6 * radius);
    scene.add(marker);
    return { region, radius, up, marker };
  });

  const controls = new OrbitControls(camera, canvas);
  controls.enablePan = false;
  controls.enableZoom = false; // the wheel scrolls the page
  controls.rotateSpeed = 0.55;
  controls.autoRotateSpeed = 0.55;
  controls.minPolarAngle = 25 * DEG;
  controls.maxPolarAngle = 150 * DEG;
  canvas.style.touchAction = 'pan-y'; // a vertical swipe scrolls the page

  let hovered = null;
  let selected = null;
  let dragging = false;
  let flight = null;
  let dirty = true;

  const point = new THREE.Vector3();
  /** Position and radius of a marker in the container in pixels, or null if it is behind the globe. */
  function locate({ marker, radius, up }) {
    point.copy(camera.position).sub(marker.position);
    if (point.normalize().dot(up) < 0.12) return null;
    const distance = camera.position.distanceTo(marker.position);
    point.copy(marker.position).project(camera);
    return {
      x: ((point.x + 1) / 2) * canvas.clientWidth,
      y: ((1 - point.y) / 2) * canvas.clientHeight,
      r: (radius / (distance * Math.tan((FOV / 2) * DEG))) * (canvas.clientHeight / 2),
    };
  }

  function pick(event) {
    const box = canvas.getBoundingClientRect();
    let best = null;
    let bestGap = PICK_DISTANCE;
    for (const item of markers) {
      const at = locate(item);
      if (!at) continue;
      const gap = Math.hypot(event.clientX - box.left - at.x, event.clientY - box.top - at.y) - at.r;
      if (gap < bestGap) [best, bestGap] = [item, gap];
    }
    return best;
  }

  function setActive(nextHovered, nextSelected) {
    [hovered, selected] = [nextHovered, nextSelected];
    for (const item of markers) {
      item.marker.material.emissive.set(item === (hovered ?? selected) ? '#7a3410' : '#000000');
    }
    canvas.style.cursor = hovered ? 'pointer' : 'grab';
    dirty = true;
  }

  let pressed = null;
  canvas.addEventListener('pointermove', (event) => {
    if (event.pointerType === 'touch' || dragging) return;
    const item = pick(event);
    if (item !== hovered) setActive(item, selected);
  });
  canvas.addEventListener('pointerleave', () => setActive(null, selected));
  canvas.addEventListener('pointerdown', (event) => { pressed = event; });
  canvas.addEventListener('pointerup', (event) => {
    if (!pressed || Math.hypot(event.clientX - pressed.clientX, event.clientY - pressed.clientY) > 6) return;
    const item = pick(event);
    setActive(event.pointerType === 'touch' ? null : item, item);
  });
  controls.addEventListener('start', () => { dragging = true; flight = null; });
  controls.addEventListener('end', () => { dragging = false; });

  function resize() {
    const { clientWidth: width, clientHeight: height } = container;
    if (!width || !height) return;
    renderer.setSize(width, height);
    camera.aspect = width / height;
    const half = Math.atan(Math.tan((FOV / 2) * DEG) * Math.min(1, camera.aspect));
    camera.position.setLength(1.1 / Math.sin(half));
    camera.updateProjectionMatrix();
    dirty = true;
  }
  new ResizeObserver(resize).observe(container);
  resize();

  const timer = new THREE.Timer();
  function tick(time) {
    timer.update(time);
    const delta = Math.min(timer.getDelta(), 0.1);
    if (flight) {
      flight.t = Math.min(1, flight.t + delta / 0.9);
      const s = flight.t * flight.t * (3 - 2 * flight.t);
      const { from, to } = flight;
      camera.position.setFromSphericalCoords(
        from.radius, from.phi + s * (to.phi - from.phi), from.theta + s * (to.theta - from.theta));
      if (flight.t === 1) flight = null;
      dirty = true;
    }
    controls.enableDamping = animate();
    controls.autoRotate = rotating && !hovered && !selected && !dragging && !flight;
    if (controls.update(delta)) dirty = true;
    if (!dirty) return;
    dirty = false;
    renderer.render(scene, camera);
    const active = hovered ?? selected;
    const at = active && locate(active);
    onActive(at ? active.region : null, at, selected?.region ?? null);
  }
  // Draw only while the globe is on the screen.
  new IntersectionObserver(([entry]) => {
    renderer.setAnimationLoop(entry.isIntersecting ? tick : null);
  }).observe(container);

  return {
    setRotating(value) { rotating = value; },
    /** Turn the globe to a region and select it. With null, clear the selection. */
    select(code) {
      const item = markers.find((m) => m.region.code === code) ?? null;
      setActive(null, item);
      if (!item) return;
      const from = new THREE.Spherical().setFromVector3(camera.position);
      const to = new THREE.Spherical().setFromVector3(item.up);
      to.phi = Math.min(Math.max(to.phi, 50 * DEG), 125 * DEG);
      to.theta = from.theta + Math.atan2(Math.sin(to.theta - from.theta), Math.cos(to.theta - from.theta));
      flight = { from, to, t: animate() ? 0 : 1 };
    },
  };
}
