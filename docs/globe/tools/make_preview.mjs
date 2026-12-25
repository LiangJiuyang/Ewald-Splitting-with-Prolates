// Take the pictures of the globe for the README from preview.html:
//
//   docs/images/citation-globe.webp   the turning globe, in an endless loop
//   docs/images/citation-globe.png    a still picture, for visitors who prefer less motion
//
//   node docs/globe/tools/make_preview.mjs
//
// Needs Node.js 22 or later and Google Chrome. Set CHROME to its path if it is not found.

import { spawn } from 'node:child_process';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { createServer } from 'node:http';
import { tmpdir } from 'node:os';
import { extname, join, normalize } from 'node:path';
import { fileURLToPath } from 'node:url';

const DOCS = fileURLToPath(new URL('../..', import.meta.url));
const CHROME = process.env.CHROME ?? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const SIZE = { width: 1000, height: 430 }; // as in preview.html
const GLOBE = { x: 0, y: 0, width: 620, height: 430 }; // the part that changes (#stage), with even x and y
const FRAMES = 200;
const QUALITY = Number(process.env.QUALITY ?? 60);

const sleep = (ms) => new Promise((resolve) => { setTimeout(resolve, ms); });

/** Static server for the folder docs. */
async function serve() {
  const types = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.json': 'application/json' };
  const server = createServer(async (request, response) => {
    try {
      const path = normalize(new URL(request.url, 'http://localhost').pathname);
      const body = await readFile(join(DOCS, path));
      response.writeHead(200, { 'Content-Type': types[extname(path)] ?? 'application/octet-stream' }).end(body);
    } catch {
      response.writeHead(404).end();
    }
  });
  await new Promise((resolve) => { server.listen(0, '127.0.0.1', resolve); });
  return server;
}

/** Start Chrome with a new profile and connect to its page. */
async function openChrome(profile) {
  const chrome = spawn(CHROME, ['--headless=new', '--remote-debugging-port=0', `--user-data-dir=${profile}`,
    '--no-first-run', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', 'about:blank'], { stdio: 'ignore' });
  let port;
  for (let i = 0; i < 100 && !port; i++) {
    await sleep(200);
    port = await readFile(join(profile, 'DevToolsActivePort'), 'utf8').then((text) => text.split('\n')[0], () => null);
  }
  if (!port) throw new Error(`Chrome did not start: ${CHROME}`);
  const pages = await (await fetch(`http://127.0.0.1:${port}/json`)).json();
  const socket = new WebSocket(pages.find((page) => page.type === 'page').webSocketDebuggerUrl);
  await new Promise((resolve, reject) => { socket.onopen = resolve; socket.onerror = reject; });
  const waiting = new Map();
  socket.onmessage = ({ data }) => {
    const { id, result, error } = JSON.parse(data);
    if (!waiting.has(id)) return;
    const [resolve, reject] = waiting.get(id);
    waiting.delete(id);
    if (error) reject(new Error(error.message)); else resolve(result);
  };
  let last = 0;
  const send = (method, params = {}) => new Promise((resolve, reject) => {
    const id = ++last;
    waiting.set(id, [resolve, reject]);
    socket.send(JSON.stringify({ id, method, params }));
    setTimeout(() => reject(new Error(`No answer from Chrome to ${method}`)), 30000).unref();
  });
  const run = async (expression) => {
    const { result, exceptionDetails } = await send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true });
    if (exceptionDetails) throw new Error(exceptionDetails.exception?.description ?? exceptionDetails.text);
    return result.value;
  };
  return { chrome, socket, send, run };
}

const uint = (value, bytes) => Buffer.from(Array.from({ length: bytes }, (_, i) => (value >>> (8 * i)) & 255));
function chunk(name, ...parts) {
  const body = Buffer.concat(parts);
  return Buffer.concat([Buffer.from(name), uint(body.length, 4), body, Buffer.alloc(body.length % 2)]);
}

/** Join WebP pictures { file, x, y, width, height, ms } to one animated WebP file. */
function animate(pictures) {
  const [{ width, height }] = pictures;
  const frames = pictures.map((picture) => {
    const data = []; // the chunks with the picture itself
    for (let at = 12; at < picture.file.length;) {
      const size = 8 + picture.file.readUInt32LE(at + 4);
      const end = at + size + (size % 2);
      if (['ALPH', 'VP8 ', 'VP8L'].includes(picture.file.toString('latin1', at, at + 4))) data.push(picture.file.subarray(at, end));
      at = end;
    }
    const noBlending = 2;
    return chunk('ANMF', uint(picture.x / 2, 3), uint(picture.y / 2, 3), uint(picture.width - 1, 3),
      uint(picture.height - 1, 3), uint(picture.ms, 3), uint(noBlending, 1), ...data);
  });
  const hasAnimationAndAlpha = 0x02 | 0x10;
  return chunk('RIFF', Buffer.from('WEBP'),
    chunk('VP8X', uint(hasAnimationAndAlpha, 4), uint(width - 1, 3), uint(height - 1, 3)),
    chunk('ANIM', uint(0, 4), uint(0, 2)), // no background, endless
    ...frames);
}

const server = await serve();
const profile = await mkdtemp(join(tmpdir(), 'globe-'));
let browser;
try {
  browser = await openChrome(profile);
  const { send, run } = browser;
  const setScale = (deviceScaleFactor) => send('Emulation.setDeviceMetricsOverride', { ...SIZE, deviceScaleFactor, mobile: false });
  const take = async (options, clip = { x: 0, y: 0, ...SIZE }) => Buffer.from(
    (await send('Page.captureScreenshot', { ...options, clip: { ...clip, scale: 1 } })).data, 'base64');
  const draw = (...position) => run(`globe.draw(${position})`); // seconds, lat, lon, delta

  await send('Emulation.setDefaultBackgroundColorOverride', { color: { r: 0, g: 0, b: 0, a: 0 } });
  await setScale(1.5);
  await send('Page.navigate', { url: `http://127.0.0.1:${server.address().port}/globe/tools/preview.html` });
  for (let i = 0; !(await run('Boolean(window.globe)').catch(() => false)); i++) {
    if (i > 100) throw new Error('The globe did not appear in preview.html.');
    await sleep(200);
  }

  // Still picture, with North America, Europe and Asia in view.
  await draw(0, 60, 10, 9);
  await sleep(300);
  const still = await take({ format: 'png' });

  // One turn to the east. The first round only brings the labels to their places in the loop.
  await setScale(1);
  await sleep(500);
  const loop = await run('globe.loop');
  const pictures = [];
  for (const isTaken of [false, true]) {
    for (let i = 0; i < FRAMES; i++) {
      const part = i / FRAMES;
      const position = [part * loop, 28, 72 - 360 * part, loop / FRAMES];
      await draw(...position);
      if (isTaken) {
        const isFirst = i === 0;
        const area = isFirst ? { x: 0, y: 0, ...SIZE } : GLOBE;
        const file = await take({ format: 'webp', quality: isFirst ? 90 : QUALITY }, area);
        pictures.push({ file, ...area, ms: Math.round((i + 1) * 1000 * loop / FRAMES) - Math.round(i * 1000 * loop / FRAMES) });
      }
    }
  }
  const film = animate(pictures);
  await writeFile(join(DOCS, 'images/citation-globe.png'), still);
  await writeFile(join(DOCS, 'images/citation-globe.webp'), film);
  console.log(`citation-globe.png ${Math.round(still.length / 1000)} kB, citation-globe.webp ${Math.round(film.length / 1000)} kB, ${FRAMES} frames`);
} finally {
  browser?.socket.close();
  if (browser) {
    const closed = new Promise((resolve) => { browser.chrome.once('exit', resolve); });
    browser.chrome.kill();
    await closed;
  }
  server.close();
  await rm(profile, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 });
}
