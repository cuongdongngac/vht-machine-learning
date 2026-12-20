/* Offline-first Service Worker for Machine Learning Cơ Bản (VitePress PWA).
 * - Precache core shell + offline fallback page.
 * - Skip Vite dev/HMR endpoints so dev mode is never cached or broken.
 * - Cache-first for static assets (images, JS, CSS, fonts, icons).
 * - Network-first for HTML / page navigations with fallback to cache & /offline.html.
 * Bump CACHE_NAME when releasing breaking asset changes.
 */
const CACHE_NAME = 'ml-co-ban-v3';
const OFFLINE_URL = '/offline.html';
const PRECACHE = [
  '/',
  OFFLINE_URL,
  '/manifest.webmanifest',
  '/icons/icon-32.png',
  '/icons/icon-192.png',
  '/icons/icon-512.png',
  '/icons/maskable-512.png',
  '/icons/apple-touch-icon.png',
  '/icons/icon.svg',
];

function isDevOrHmrRequest(url) {
  const p = url.pathname;
  if (
    p.startsWith('/@vite') ||
    p.startsWith('/@fs') ||
    p.startsWith('/@id') ||
    p.startsWith('/__vite') ||
    p.includes('/node_modules/') ||
    p.endsWith('.ts') ||
    p.endsWith('.mts') ||
    p.endsWith('.vue')
  ) {
    return true;
  }
  const q = url.search;
  if (q.includes('import') || q.includes('t=') || q.includes('vue&type=')) {
    return true;
  }
  return false;
}

function isStaticAsset(url, request) {
  const dest = request.destination;
  if (dest === 'image' || dest === 'style' || dest === 'script' || dest === 'font') {
    return true;
  }
  return /\.(?:png|jpe?g|webp|svg|ico|gif|css|js|mjs|woff2?|ttf|eot|json)$/i.test(url.pathname);
}

self.addEventListener('install', (event) => {
  event.waitUntil(
    caches
      .open(CACHE_NAME)
      .then((cache) => cache.addAll(PRECACHE))
      .catch(() => undefined)
  );
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches
      .keys()
      .then((keys) =>
        Promise.all(keys.filter((k) => k !== CACHE_NAME).map((k) => caches.delete(k)))
      )
      .then(() => self.clients.claim())
  );
});

self.addEventListener('message', (event) => {
  if (event.data && event.data.type === 'SKIP_WAITING') {
    self.skipWaiting();
  }
});

self.addEventListener('fetch', (event) => {
  const { request } = event;
  if (request.method !== 'GET') return;

  const url = new URL(request.url);
  if (url.origin !== self.location.origin) return;
  if (isDevOrHmrRequest(url)) return;

  // Navigation / HTML pages: network-first, fallback to cache -> offline.html
  if (request.mode === 'navigate' || (request.headers.get('accept') || '').includes('text/html')) {
    event.respondWith(
      fetch(request)
        .then((res) => {
          if (res && res.ok) {
            const copy = res.clone();
            caches.open(CACHE_NAME).then((cache) => cache.put(request, copy));
          }
          return res;
        })
        .catch(async () => {
          const cached = await caches.match(request);
          if (cached) return cached;
          return (await caches.match(OFFLINE_URL)) || Response.error();
        })
    );
    return;
  }

  // Static assets (images, JS, CSS, fonts): cache-first with background fill
  if (isStaticAsset(url, request)) {
    event.respondWith(
      caches.match(request).then((cached) => {
        if (cached) return cached;
        return fetch(request).then((res) => {
          if (res && res.ok) {
            const copy = res.clone();
            caches.open(CACHE_NAME).then((cache) => cache.put(request, copy));
          }
          return res;
        });
      })
    );
  }
});
