// フリースロー・フォームチェック
// 処理の流れ：①動画を速送りしながらボール（オレンジ色）を追い、上に速く動き出した所を候補にする
//            ②候補の前後 1.5 秒を 1 フレームずつ骨格推定し、ボールが指先から離れた瞬間（リリース）を決める
//            ③リリースに揃えてフォームの指標を計算し、「入った」シュートの平均と比べる
// 規則と閾値は、手元の動画 83 本で検証した Python 版（segment.py / extract.py / features.py）と同じ。
{
  const $ = s => document.querySelector(s);
  const LM = { NOSE: 0, LS: 11, RS: 12, LE: 13, RE: 14, LW: 15, RW: 16, LI: 19, RI: 20, LH: 23, RH: 24, LK: 25, RK: 26, LA: 27, RA: 28 };
  const SCAN_W = 320, WORK_W = 960, PRE_S = 1.5, POST_S = 1.5, GAP_S = 2.0;
  const state = { file: null, key: '', fps: 30, shots: [], cur: -1, labels: {}, view: 'front', busy: false, secPerShot: null };
  const video = document.createElement('video');
  video.muted = true; video.playsInline = true; video.preload = 'auto';
  video.setAttribute('playsinline', ''); video.setAttribute('muted', '');
  // iPhone の Safari は画面に置かれていない動画のフレームを描かないことがあるため、見えない形で画面に置く
  video.style.cssText = 'position:fixed;left:0;top:0;width:2px;height:2px;opacity:0.01;pointer-events:none;z-index:-1';
  document.body.appendChild(video);
  const work = document.createElement('canvas'), wctx = work.getContext('2d', { willReadFrequently: true });
  const small = document.createElement('canvas'), sctx = small.getContext('2d', { willReadFrequently: true });
  const cv = $('#cv'), cctx = cv.getContext('2d');

  // ---------------------------------------------------------------- 表示まわり
  const setStatus = (t, p) => { $('#status').textContent = t; if (p != null) $('#bar i').style.width = Math.round(p * 100) + '%'; };
  const fx = (v, d) => { const t = v.toFixed(d); return /^-0(\.0*)?$/.test(t) ? t.slice(1) : t; };   // -0.00 を 0.00 と表示
  const fmtT = t => { const m = Math.floor(t / 60), s = (t - m * 60).toFixed(1).padStart(4, '0'); return `${m}:${s}`; };
  const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

  // ---------------------------------------------------------------- ボール検出（オレンジ色の一番大きいかたまり）
  function detectBall(ctx, w, h) {
    const d = ctx.getImageData(0, 0, w, h).data, n = w * h;
    const lab = new Int32Array(n).fill(-1), par = [], area = [], sx = [], sy = [], x0 = [], x1 = [], y0 = [], y1 = [];
    const find = a => { while (par[a] !== a) { par[a] = par[par[a]]; a = par[a]; } return a; };
    for (let i = 0; i < n; i++) {
      const r = d[i * 4], g = d[i * 4 + 1], b = d[i * 4 + 2];
      const mx = Math.max(r, g, b), mn = Math.min(r, g, b);
      if (mx < 70 || mx === 0 || (mx - mn) / mx < 0.55 || mx !== r) continue;     // 明るさ・鮮やかさ・赤系
      const hue = 60 * (g - b) / (mx - mn);                                           // 赤が最大のときの色相（度）
      if (hue < 6 || hue > 44) continue;                                              // オレンジ（6〜44°）
      const x = i % w, up = i >= w ? lab[i - w] : -1, lf = x > 0 ? lab[i - 1] : -1;
      let L;
      if (up < 0 && lf < 0) { L = par.length; par.push(L); area.push(0); sx.push(0); sy.push(0); x0.push(x); x1.push(x); y0.push(1e9); y1.push(0); }
      else if (up >= 0 && lf >= 0) { const a = find(up), c = find(lf); L = a; if (a !== c) par[c] = a; }
      else L = find(up >= 0 ? up : lf);
      lab[i] = L;
    }
    const acc = new Map();
    for (let i = 0; i < n; i++) {
      if (lab[i] < 0) continue;
      const R = find(lab[i]), x = i % w, y = (i / w) | 0;
      let o = acc.get(R); if (!o) { o = { a: 0, sx: 0, sy: 0, x0: x, x1: x, y0: y, y1: y }; acc.set(R, o); }
      o.a++; o.sx += x; o.sy += y; if (x < o.x0) o.x0 = x; if (x > o.x1) o.x1 = x; if (y < o.y0) o.y0 = y; if (y > o.y1) o.y1 = y;
    }
    const minA = 0.00135 * n;     // Python 版：1920×1080 で 2800 画素
    let best = null;
    for (const o of acc.values()) {
      const bw = o.x1 - o.x0 + 1, bh = o.y1 - o.y0 + 1;
      if (o.a < minA || bw / bh < 0.5 || bw / bh > 2) continue;
      if (!best || o.a > best.a) best = o;
    }
    if (!best) return null;
    return { x: best.sx / best.a / w, y: best.sy / best.a / h, r: ((best.x1 - best.x0 + 1) + (best.y1 - best.y0 + 1)) / 4 / h };   // 位置は 0〜1、半径は高さに対する割合
  }

  // ---------------------------------------------------------------- 骨格推定（MediaPipe Pose）
  let pose = null, lastRes = null;
  async function initPose() {
    if (pose) return;
    setStatus('骨格推定のモデルを読み込み中…（初回のみ 20 MB 程度）', 0.02);
    pose = new Pose({ locateFile: f => 'mp/' + f });
    pose.setOptions({ modelComplexity: 1, smoothLandmarks: true, enableSegmentation: false, minDetectionConfidence: 0.5, minTrackingConfidence: 0.5 });
    pose.onResults(r => { lastRes = r; });
    await pose.initialize();
  }
  async function runPose(canvas) { lastRes = null; await pose.send({ image: canvas }); return lastRes && lastRes.poseLandmarks ? lastRes.poseLandmarks.map(p => ({ x: p.x, y: p.y, v: p.visibility })) : null; }

  // ---------------------------------------------------------------- 動画の読み込み
  function seek(t) {
    return new Promise(res => {
      const done = () => { video.removeEventListener('seeked', done); res(); };
      video.addEventListener('seeked', done);
      video.currentTime = Math.max(0, Math.min(t, video.duration - 0.001));
    });
  }
  function loadFile(f) {
    if (!f || !/^video\//.test(f.type || 'video/')) return;
    state.file = f; state.key = 'ftc:' + f.name + ':' + f.size;
    try { state.labels = JSON.parse(localStorage.getItem(state.key) || '{}'); } catch (e) { state.labels = {}; }
    video.src = URL.createObjectURL(f);
    video.onloadedmetadata = async () => {
      const ar = video.videoWidth / video.videoHeight;
      work.width = Math.min(WORK_W, video.videoWidth); work.height = Math.round(work.width / ar);
      small.width = SCAN_W; small.height = Math.round(SCAN_W / ar);
      cv.width = work.width; cv.height = work.height;
      await seek(Math.min(0.5, video.duration / 2));
      cctx.drawImage(video, 0, 0, cv.width, cv.height);
      $('#drop').hidden = true;
      $('#run').disabled = false;
      setStatus(`「${f.name}」（${fmtT(video.duration)}）を読み込みました。カメラの位置を選んで「解析を始める」を押してください。`, 0);
    };
  }
  $('#file').addEventListener('change', e => loadFile(e.target.files[0]));
  const drop = $('#drop');
  ['dragenter', 'dragover'].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.add('over'); }));
  ['dragleave', 'drop'].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.remove('over'); }));
  drop.addEventListener('drop', e => loadFile(e.dataTransfer.files[0]));

  // フレームレート：等速で 0.6 秒再生し、フレームの間隔を測る（速送り中の間隔は端末の速さで変わるため使わない）
  async function measureFps() {
    if (!('requestVideoFrameCallback' in HTMLVideoElement.prototype)) return;
    await seek(0);
    video.playbackRate = 1;
    const gaps = [];
    await new Promise(res => {
      let last = -1, fin = false;
      const stop = () => { if (!fin) { fin = true; video.pause(); res(); } };
      const cb = (now, meta) => {
        if (fin) return;
        if (last >= 0 && meta.mediaTime > last) gaps.push(meta.mediaTime - last);
        last = meta.mediaTime;
        if (meta.mediaTime > 0.6 || video.ended) stop(); else video.requestVideoFrameCallback(cb);
      };
      video.requestVideoFrameCallback(cb);
      video.play().catch(stop);
      setTimeout(stop, 4000);
    });
    if (gaps.length) { const g = Math.min(...gaps); if (g > 0.003 && g < 0.2) state.fps = Math.round(1 / g); }
  }

  // ---------------------------------------------------------------- ① 候補探し（速送りでボールを追う）
  async function scanBall() {
    const samples = [];
    const useRVFC = 'requestVideoFrameCallback' in HTMLVideoElement.prototype;
    if (useRVFC) {
      await measureFps();
      await playScan(4);
    }
    const poor = () => {
      const lastT = samples.length ? samples[samples.length - 1].t : 0;
      let maxGap = 0; for (let i = 1; i < samples.length; i++) maxGap = Math.max(maxGap, samples[i].t - samples[i - 1].t);
      return samples.length < video.duration * 6 || lastT < video.duration - 1 || maxGap > 0.35;
    };
    if (useRVFC && poor()) { samples.length = 0; await playScan(2); }   // 端末が 4 倍速に追いつかない：2 倍速で見直す
    async function playScan(rate) {
      await seek(0);
      video.playbackRate = rate;
      await new Promise(res => {
        let last = -1, fin = false;
        const end = () => { if (!fin) { fin = true; video.pause(); res(); } };
        const cb = (now, meta) => {
          if (fin) return;
          const t = meta.mediaTime;
          last = t;
          sctx.drawImage(video, 0, 0, small.width, small.height);
          samples.push({ t, b: detectBall(sctx, small.width, small.height) });
          setStatus(`シュートを探しています… ${fmtT(t)} / ${fmtT(video.duration)}`, 0.05 + 0.25 * t / video.duration);
          if (video.ended) end(); else video.requestVideoFrameCallback(cb);
        };
        video.onended = end;
        video.requestVideoFrameCallback(cb);
        video.play().catch(end);
      });
      video.playbackRate = 1;
    }
    // それでも足りない（再生が止まる・端末が遅い）ときは、1/10 秒ずつ止めて見る方法でやり直す（遅いが確実）
    if (useRVFC && poor()) {
      samples.length = 0;
      for (let t = 0; t < video.duration; t += 1 / 10) {
        await seek(t); sctx.drawImage(video, 0, 0, small.width, small.height);
        samples.push({ t, b: detectBall(sctx, small.width, small.height) });
        setStatus(`シュートを探しています（ゆっくり確認中）… ${fmtT(t)} / ${fmtT(video.duration)}`, 0.05 + 0.25 * t / video.duration);
      }
    } else if (!useRVFC) {
      for (let t = 0; t < video.duration; t += 1 / 15) {
        await seek(t); sctx.drawImage(video, 0, 0, small.width, small.height);
        samples.push({ t, b: detectBall(sctx, small.width, small.height) });
        setStatus(`シュートを探しています… ${fmtT(t)} / ${fmtT(video.duration)}`, 0.05 + 0.25 * t / video.duration);
      }
    }
    window.__ftcSamples = samples;   // 確認用
    return samples;
  }
  function candidates(samples) {
    // 候補は「詳しく調べる場所」の一覧。シュートでないものは後の段階（手首が頭より上・ボールが上がり続ける）で除く。
    // 規則 1（基本）：画面の上 45% で、次に見た時までに毎秒 0.4 画面高さ以上で上がった、または上がる途中で見失った。2 秒以内の重なりは 1 つにまとめる。
    const dedupe = ts => { const out = []; ts.sort((x, y) => x - y).forEach(t => { if (!out.length || t - out[out.length - 1] > GAP_S) out.push(t); }); return out; };
    const r1 = [], r2 = [];
    for (let i = 0; i + 1 < samples.length; i++) {
      const a = samples[i], n = samples[i + 1];
      if (a.b && n.b && a.b.y < 0.45 && (n.b.y - a.b.y) / (n.t - a.t) < -0.4) r1.push(a.t);
      // 上 45% で上がっている途中に、次に見た時にはボールを見失った（リリース直後は速くてぶれ、検出できないことが多い）
      const p = samples[i - 1];
      if (p && p.b && a.b && !n.b && a.b.y < 0.45 && a.b.y < p.b.y) r1.push(a.t);
    }
    // 規則 2（補い）：見る間隔が端末の速さで変わっても拾えるよう、画面の上 55% から 0.4 秒の間に
    // 毎秒 0.15 画面高さ以上の割合で上がった所。時刻は規則 1 にそろえるため、いちばん高い所の 0.4 秒前とする。
    for (let i = 0; i < samples.length; i++) {
      const a = samples[i];
      if (!a.b || a.b.y >= 0.55) continue;
      let best = null;
      for (let j = i + 1; j < samples.length && samples[j].t - a.t <= 0.4; j++) if (samples[j].b && (!best || samples[j].b.y < best.b.y)) best = samples[j];
      if (best && (a.b.y - best.b.y) / 0.4 >= 0.15) r2.push(best.t - 0.4);
    }
    const A = dedupe(r1);
    const B = dedupe(r2).filter(t => A.every(a => Math.abs(t - a) > 1.0));   // 規則 1 で見つかっていない所だけ足す
    return A.concat(B).sort((x, y) => x - y);
  }

  // ---------------------------------------------------------------- ② 候補の前後を 1 フレームずつ解析
  async function analyzeWindow(t0, t1, onStep) {
    const fr = [], dt = 1 / state.fps;
    pose.reset();
    for (let t = Math.max(0, t0); t <= Math.min(t1, video.duration - dt); t += dt) {
      await seek(t + dt * 0.25);
      wctx.drawImage(video, 0, 0, work.width, work.height);
      const lm = await runPose(work);
      const b = detectBall(wctx, work.width, work.height);
      fr.push({ t, lm, b });
      if (onStep) onStep();
    }
    return fr;
  }
  const P = (lm, j, W, H) => ({ x: lm[j].x * W, y: lm[j].y * H });
  function findRelease(fr, idxJ) {
    const W = work.width, H = work.height;
    const up = fr.map(f => f.lm && f.b ? (f.lm[idxJ].y * H - f.b.y * H) / Math.max(f.b.r * H, 1) : NaN);
    const near = fr.map(f => f.lm && f.b ? Math.hypot(f.b.x * W - f.lm[idxJ].x * W, f.b.y * H - f.lm[idxJ].y * H) / Math.max(f.b.r * H, 1) : NaN);
    for (let t = 5; t < fr.length; t++) {
      if (!(up[t] >= 0.9)) continue;
      const prevOk = [t - 3, t - 2, t - 1].every(k => !(up[k] >= 0.9));
      const held = near.slice(t - 5, t).filter(x => isFinite(x));
      if (prevOk && held.length && Math.min(...held) < 2.5) return t;
    }
    return -1;
  }
  function checkShot(fr, k) {
    const f = fr[k]; if (!f.lm) return false;
    const wristY = Math.min(f.lm[LM.RW].y, f.lm[LM.LW].y);
    if (!(wristY < f.lm[LM.NOSE].y)) return false;                // 手首が頭より上（パス・ドリブル・跳ね返りを除く）
    let rising = 0;
    for (let i = k; i < k + 4 && i + 1 < fr.length; i++) {
      const a = fr[i].b, b = fr[i + 1].b;
      if (!b || (a && b.y < a.y)) rising++;                       // 見失った（画面外へ出た）フレームは上昇とみなす
    }
    return rising >= 3;
  }

  // ---------------------------------------------------------------- ③ 指標
  const ang = (a, b, c) => { const v1x = a.x - b.x, v1y = a.y - b.y, v2x = c.x - b.x, v2y = c.y - b.y; return Math.acos(Math.max(-1, Math.min(1, (v1x * v2x + v1y * v2y) / (Math.hypot(v1x, v1y) * Math.hypot(v2x, v2y) + 1e-9)))) * 180 / Math.PI; };
  const smooth = a => a.map((v, i) => { const w = [a[i - 1], v, a[i + 1]].filter(x => isFinite(x)); return w.reduce((s, x) => s + x, 0) / w.length; });
  const METRICS = [
    { k: 'sink', name: '沈み込みの深さ', unit: '体幹比', d: 2, views: ['front', 'side'], hi: '沈み込みがいつもより深い', lo: '沈み込みがいつもより浅い' },
    { k: 'jump', name: '跳びの高さ', unit: '体幹比', d: 2, views: ['front', 'side'], hi: 'いつもより高く跳んでいる', lo: '跳びがいつもより低い' },
    { k: 'kneeMin', name: '膝の最小角度', unit: '°', d: 0, views: ['front', 'side'], hi: '膝の曲げがいつもより浅い', lo: '膝の曲げがいつもより深い' },
    { k: 'relH', name: 'リリースの高さ', unit: '体幹比', d: 2, views: ['front', 'side'], hi: 'リリースがいつもより高い', lo: 'リリースがいつもより低い' },
    { k: 'elbowRel', name: 'リリース時の肘角度', unit: '°', d: 0, views: ['side', 'front'], hi: '肘がいつもより伸びている', lo: '肘が伸びきっていない' },
    { k: 'flare', name: '肘の開き（セット時）', unit: '体幹比', d: 2, views: ['front'], hi: '肘がいつもより外に開いている', lo: '肘がいつもより内に入っている' },
    { k: 'tilt', name: '体の横の傾き', unit: '°', d: 1, views: ['front'], hi: '体が投げ手側に傾いている', lo: '体が反対側に傾いている' },
    { k: 'gap', name: '膝→肘の間隔', unit: '秒', d: 2, views: ['side'], hi: '腕の振りが膝より遅れている', lo: '腕の振りが膝より早い' },
  ];
  function metrics(fr, k, side) {
    const W = work.width, H = work.height, S = side === 'R' ? { sh: LM.RS, el: LM.RE, wr: LM.RW } : { sh: LM.LS, el: LM.LE, wr: LM.LW };
    const ok = fr.map(f => !!f.lm);
    const g = (i, j) => P(fr[i].lm, j, W, H);
    const base = fr.slice(0, Math.min(10, k)).filter(f => f.lm);
    if (!base.length || !fr[k].lm) return null;
    const mid = (lm, a, b) => ({ x: (lm[a].x + lm[b].x) / 2 * W, y: (lm[a].y + lm[b].y) / 2 * H });
    const trunk = base.reduce((s, f) => { const a = mid(f.lm, LM.LS, LM.RS), b = mid(f.lm, LM.LH, LM.RH); return s + Math.hypot(a.x - b.x, a.y - b.y); }, 0) / base.length;
    const hip0 = base.reduce((s, f) => s + mid(f.lm, LM.LH, LM.RH).y, 0) / base.length;
    const hipY = smooth(fr.map(f => f.lm ? mid(f.lm, LM.LH, LM.RH).y : NaN));
    const knee = smooth(fr.map((f, i) => f.lm ? (ang(g(i, LM.RH), g(i, LM.RK), g(i, LM.RA)) + ang(g(i, LM.LH), g(i, LM.LK), g(i, LM.LA))) / 2 : NaN));
    const elbow = smooth(fr.map((f, i) => f.lm ? ang(g(i, S.sh), g(i, S.el), g(i, S.wr)) : NaN));
    const pre = [...Array(k + 1).keys()].filter(i => ok[i]);
    const post = fr.map((f, i) => i).filter(i => i >= k && ok[i]);
    const outSign = g(k, LM.RS).x < g(k, LM.LS).x ? (side === 'R' ? -1 : 1) : (side === 'R' ? 1 : -1);
    const set = pre.reduce((m, i) => elbow[i] < elbow[m] ? i : m, pre[0]);      // セット：肘が最も曲がった時点
    const vel = a => a.map((v, i) => (a[Math.min(i + 1, a.length - 1)] - a[Math.max(i - 1, 0)]) / 2 * state.fps);
    const kv = vel(knee), ev = vel(elbow);
    const winI = pre.filter(i => (k - i) / state.fps <= 0.5);
    const pk = a => winI.length ? winI.reduce((m, i) => a[i] > a[m] ? i : m, winI[0]) : NaN;
    const ms = mid(fr[k].lm, LM.LS, LM.RS), mh = mid(fr[k].lm, LM.LH, LM.RH);
    return {
      sink: Math.max(...pre.map(i => (hipY[i] - hip0) / trunk)),
      jump: post.length ? Math.max(...post.map(i => (hip0 - hipY[i]) / trunk)) : NaN,
      kneeMin: Math.min(...pre.map(i => knee[i])),
      relH: (g(k, S.sh).y - g(k, S.wr).y) / trunk,
      elbowRel: elbow[k],
      flare: outSign * (g(set, S.el).x - g(set, S.sh).x) / trunk,
      tilt: outSign * Math.atan2(ms.x - mh.x, mh.y - ms.y) * 180 / Math.PI,
      gap: (pk(ev) - pk(kv)) / state.fps,
    };
  }

  // ---------------------------------------------------------------- 全体の流れ
  async function run() {
    if (state.busy || !state.file) return;
    state.busy = true; $('#run').disabled = true; state.view = $('#viewsel').value;
    state.shots = []; state.cur = -1; render();
    try {
      await initPose();
      let cands;
      if (video.duration <= 5) { await measureFps(); cands = [video.duration * 0.4]; }   // 短い動画は 1 本とみなす
      else cands = candidates(await scanBall());
      setStatus(`候補 ${cands.length} か所。1 か所ずつ骨格を推定しています…`, 0.3);
      const t0 = performance.now();
      const per = Math.round((PRE_S + POST_S) * state.fps);
      let step = 0;
      for (const [ci, c] of cands.entries()) {
        const a = video.duration <= 5 ? 0 : c - PRE_S, b = video.duration <= 5 ? video.duration : c + POST_S;
        const fr = await analyzeWindow(a, b, () => { step++; setStatus(`候補 ${ci + 1} / ${cands.length} を解析中…`, 0.3 + 0.7 * step / (per * cands.length)); });
        let side = 'R', k = findRelease(fr, LM.RI);
        if (k < 0) { k = findRelease(fr, LM.LI); side = 'L'; }
        (window.__ftcDebug = window.__ftcDebug || []).push({ c, k, t: k >= 0 ? fr[k].t : null, ok: k >= 0 && checkShot(fr, k), n: fr.length, balls: fr.filter(f => f.b).length, poses: fr.filter(f => f.lm).length });
        if (k < 0 || !checkShot(fr, k)) continue;
        const m = metrics(fr, k, side);
        if (!m) continue;
        await seek(fr[k].t + 0.25 / state.fps);                       // サムネイルはリリースの瞬間のフレームで作る
        wctx.drawImage(video, 0, 0, work.width, work.height);
        const thumb = drawFrame(fr, k, true);
        const id = fr[k].t.toFixed(2);
        state.shots.push({ id, t: fr[k].t, side, m, thumb, fr, k });
        render();
      }
      const n = state.shots.length;
      state.secPerShot = n ? (performance.now() - t0) / 1000 / Math.max(cands.length, 1) : null;
      setStatus(n ? `${n} 本のシュートを見つけました（候補 ${cands.length} か所）。カードを選び、「入った」「外れた」を記録してください。` : 'シュートを見つけられませんでした。ボールがオレンジ色で、シューター全体が映っているか確かめてください。', 1);
      if (n) select(0);
    } catch (e) {
      console.error(e);
      setStatus('解析中にエラーが起きました：' + (e && e.message ? e.message : e), null);
    }
    state.busy = false; $('#run').disabled = false; render();
  }
  $('#run').addEventListener('click', run);

  // ---------------------------------------------------------------- 描画
  const BONES = [[11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [11, 23], [12, 24], [23, 24], [23, 25], [25, 27], [24, 26], [26, 28], [16, 20], [15, 19]];
  function drawFrame(fr, k, asThumb) {
    // リリース時のフレームを出し直して骨格を重ねる（サムネイルは人の周りを切り出す）
    const f = fr[k];
    const c = asThumb ? document.createElement('canvas') : cv, x = c.getContext('2d');
    const W = work.width, H = work.height;
    let sx = 0, sy = 0, sw = W, sh = H;
    if (asThumb && f.lm) {
      const xs = f.lm.map(p => p.x * W), ys = f.lm.map(p => p.y * H);
      const cx = (Math.min(...xs) + Math.max(...xs)) / 2, top = Math.min(...ys), bot = Math.max(...ys);
      sh = Math.min(H, (bot - top) * 1.35); sw = sh * 0.75; sx = Math.max(0, Math.min(W - sw, cx - sw / 2)); sy = Math.max(0, Math.min(H - sh, top - (bot - top) * 0.2));
      c.width = 240; c.height = 320;
    } else { c.width = W; c.height = H; }
    x.drawImage(f.img || work, sx, sy, sw, sh, 0, 0, c.width, c.height);
    if (f.lm) {
      const tx = p => (p.x * W - sx) / sw * c.width, ty = p => (p.y * H - sy) / sh * c.height;
      x.lineWidth = asThumb ? 3 : 4; x.strokeStyle = '#ffd23f'; x.lineCap = 'round';
      for (const [a, b] of BONES) { x.beginPath(); x.moveTo(tx(f.lm[a]), ty(f.lm[a])); x.lineTo(tx(f.lm[b]), ty(f.lm[b])); x.stroke(); }
      x.fillStyle = '#e2582a';
      for (const p of f.lm.slice(11, 29)) { x.beginPath(); x.arc(tx(p), ty(p), asThumb ? 3 : 5, 0, 7); x.fill(); }
    }
    if (f.b) { x.strokeStyle = '#46d1ff'; x.lineWidth = 3; x.beginPath(); x.arc((f.b.x * W - sx) / sw * c.width, (f.b.y * H - sy) / sh * c.height, f.b.r * H / sh * c.height, 0, 7); x.stroke(); }
    return asThumb ? c.toDataURL('image/jpeg', 0.8) : null;
  }
  async function showShot(s) {
    await seek(s.fr[s.k].t + 0.25 / state.fps);
    wctx.drawImage(video, 0, 0, work.width, work.height);
    drawFrame(s.fr, s.k, false);
  }

  function stats() {
    // 「入った」と記録したシュートの平均と SD（3 本以上）
    const made = state.shots.filter(s => state.labels[s.id] === 'ok');
    const out = {};
    if (made.length < 3) return { n: made.length, ref: null };
    for (const M of METRICS) {
      const v = made.map(s => s.m[M.k]).filter(isFinite);
      const mu = v.reduce((a, b) => a + b, 0) / v.length;
      const sd = Math.sqrt(v.reduce((a, b) => a + (b - mu) ** 2, 0) / Math.max(v.length - 1, 1));
      out[M.k] = { mu, sd };
    }
    return { n: made.length, ref: out };
  }
  const zOf = (s, M, ref) => ref && ref[M.k] && ref[M.k].sd > 0 && isFinite(s.m[M.k]) ? (s.m[M.k] - ref[M.k].mu) / ref[M.k].sd : NaN;

  function render() {
    const has = state.shots.length > 0;
    $('#shots').hidden = !has; $('#detail').hidden = !has || state.cur < 0;
    $('#kShots').textContent = state.shots.length;
    const lab = state.shots.map(s => state.labels[s.id]).filter(Boolean);
    $('#kRate').textContent = lab.length ? Math.round(100 * lab.filter(l => l === 'ok').length / lab.length) + '%' : '–';
    $('#kTime').textContent = state.secPerShot ? state.secPerShot.toFixed(1) : '–';
    const { ref } = stats();
    const views = METRICS.filter(M => M.views.includes(state.view));
    $('#list').innerHTML = state.shots.map((s, i) => {
      const l = state.labels[s.id];
      const far = views.filter(M => Math.abs(zOf(s, M, ref)) >= 1.5).length;
      return `<button class="shot" data-i="${i}" aria-current="${i === state.cur}"><img src="${s.thumb}" alt="シュート ${i + 1} のリリース時の骨格"><div><span class="num">#${i + 1}　${fmtT(s.t)}</span>${l === 'ok' ? '<span class="tag ok">入った</span>' : l === 'ng' ? '<span class="tag ng">外れた</span>' : ''}${far ? `<span class="tag warn">違い ${far}</span>` : ''}</div></button>`;
    }).join('');
    if (state.cur >= 0 && state.shots[state.cur]) {
      const s = state.shots[state.cur], l = state.labels[s.id];
      $('#dTitle').textContent = `シュート #${state.cur + 1}（${fmtT(s.t)}）`;
      $('#bOk').className = l === 'ok' ? 'pri' : ''; $('#bNg').className = l === 'ng' ? 'pri' : '';
      const msgs = ref ? views.map(M => ({ M, z: zOf(s, M, ref) })).filter(o => Math.abs(o.z) >= 1.5).sort((a, b) => Math.abs(b.z) - Math.abs(a.z)) : [];
      $('#msgs').innerHTML = !ref ? `<p class="msg calm">入ったシュートをあと ${3 - stats().n} 本記録すると、いつものフォームと比べられます。</p>`
        : msgs.length ? msgs.map(o => `<p class="msg">${esc(o.z > 0 ? o.M.hi : o.M.lo)}（${o.z > 0 ? '+' : ''}${o.z.toFixed(1)} SD）</p>`).join('')
          : '<p class="msg calm">入ったシュートとほぼ同じフォームです。</p>';
      $('#zs').innerHTML = views.map(M => {
        const z = zOf(s, M, ref), v = s.m[M.k];
        const zc = Math.max(-3, Math.min(3, isFinite(z) ? z : 0)), left = 50 + Math.min(0, zc) / 3 * 50, width = Math.abs(zc) / 3 * 50;
        return `<div class="zrow"><span>${esc(M.name)}<br><small style="color:var(--mute)">${isFinite(v) ? fx(v, M.d) : '–'} ${esc(M.unit)}</small></span><div class="zbar"><i class="${Math.abs(z) >= 1.5 ? 'far' : ''}" style="left:${left}%;width:${width}%"></i></div><span class="num">${isFinite(z) ? (z > 0 ? '+' : '') + z.toFixed(1) : '–'}</span></div>`;
      }).join('');
    }
  }
  function select(i) { state.cur = i; render(); showShot(state.shots[i]); }
  $('#list').addEventListener('click', e => { const b = e.target.closest('.shot'); if (b) select(+b.dataset.i); });
  const label = v => { const s = state.shots[state.cur]; if (!s) return; state.labels[s.id] = state.labels[s.id] === v ? undefined : v; try { localStorage.setItem(state.key, JSON.stringify(state.labels)); } catch (e) { } render(); };
  $('#bOk').addEventListener('click', () => label('ok'));
  $('#bNg').addEventListener('click', () => label('ng'));
  $('#bPrev').addEventListener('click', () => state.cur > 0 && select(state.cur - 1));
  $('#bNext').addEventListener('click', () => state.cur < state.shots.length - 1 && select(state.cur + 1));
  addEventListener('keydown', e => {
    if (!state.shots.length || /INPUT|SELECT|TEXTAREA/.test(e.target.tagName)) return;
    if (e.key === 'ArrowRight') $('#bNext').click(); else if (e.key === 'ArrowLeft') $('#bPrev').click();
  });
  $('#viewsel').addEventListener('change', e => { state.view = e.target.value; render(); });

  // ---------------------------------------------------------------- CSV
  function csv() {
    const head = ['番号', '時刻_秒', '投げ手', '結果', ...METRICS.map(M => `${M.name}[${M.unit}]`)];
    const rows = state.shots.map((s, i) => [i + 1, s.t.toFixed(2), s.side === 'R' ? '右' : '左', state.labels[s.id] === 'ok' ? '入った' : state.labels[s.id] === 'ng' ? '外れた' : '', ...METRICS.map(M => isFinite(s.m[M.k]) ? s.m[M.k].toFixed(3) : '')]);
    return [head, ...rows].map(r => r.join(',')).join('\n');
  }
  $('#bCopy').addEventListener('click', async () => {
    const t = csv(), ta = $('#csv');
    ta.value = t; ta.hidden = false;
    try { await navigator.clipboard.writeText(t); $('#bCopy').textContent = 'コピーしました'; }
    catch (e) { ta.select(); $('#bCopy').textContent = '下の欄を選んでコピーしてください'; }
    setTimeout(() => { $('#bCopy').textContent = '結果を CSV でコピー'; }, 2500);
  });
  addEventListener('claude:export', e => e.detail.setRows('#list', state.shots.map((s, i) => ({ '番号': i + 1, '時刻': fmtT(s.t), '結果': state.labels[s.id] === 'ok' ? '入った' : state.labels[s.id] === 'ng' ? '外れた' : '', ...Object.fromEntries(METRICS.map(M => [M.name, isFinite(s.m[M.k]) ? s.m[M.k].toFixed(M.d) : ''])) }))));
}
