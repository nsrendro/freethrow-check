// オフラインで使えるよう、アプリとモデルのファイルを端末に保存する。
// ファイルを更新したら VERSION を上げる（古い保存分は自動で消える）。
const VERSION = 'ftc-v4';
const FILES = [
  './', './index.html', './app.js', './manifest.webmanifest',
  './icons/apple-touch-icon.png', './icons/icon-192.png', './icons/icon-512.png',
  './mp/pose.js', './mp/pose_solution_packed_assets_loader.js', './mp/pose_solution_packed_assets.data',
  './mp/pose_solution_simd_wasm_bin.js', './mp/pose_solution_simd_wasm_bin.wasm', './mp/pose_solution_simd_wasm_bin.data',
  './mp/pose_solution_wasm_bin.js', './mp/pose_solution_wasm_bin.wasm',
  './mp/pose_landmark_full.tflite', './mp/pose_web.binarypb'
];
self.addEventListener('install', e => {
  e.waitUntil(caches.open(VERSION).then(c => c.addAll(FILES)).then(() => self.skipWaiting()));
});
self.addEventListener('activate', e => {
  e.waitUntil(caches.keys().then(ks => Promise.all(ks.filter(k => k !== VERSION).map(k => caches.delete(k)))).then(() => self.clients.claim()));
});
self.addEventListener('fetch', e => {
  const req = e.request;
  if (req.method !== 'GET') return;
  const url = new URL(req.url);
  if (url.origin === location.origin) {
    // 自分のファイル：保存分を先に使い、なければ取りに行く
    e.respondWith(caches.match(req, { ignoreSearch: true }).then(r => r || fetch(req)));
  } else if (/fonts\.(googleapis|gstatic)\.com$/.test(url.hostname)) {
    // 文字のフォント：取れたら保存、オフラインなら保存分（なければ端末の標準フォント）
    e.respondWith(caches.open(VERSION + '-fonts').then(c => c.match(req).then(hit => {
      const net = fetch(req).then(r => { c.put(req, r.clone()); return r; }).catch(() => hit);
      return hit || net;
    })));
  }
});
