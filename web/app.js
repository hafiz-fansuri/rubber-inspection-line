// Browser inspection line. The AI runs in Python (app.py); this file draws, decides and reports.
"use strict";
const $ = (id) => document.getElementById(id);
const REDUCED = matchMedia("(prefers-reduced-motion: reduce)").matches;
const pct = (p) => (p * 100).toFixed(0) + "%";
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const icon = (name) => `<svg class="ic"><use href="#i-${name}"/></svg>`;

// ---------- shared state ----------
let INFO = null;           // /api/info
let threshold = 0.5;       // tile/line: reject when P(fault) >= threshold
let partThreshold = 0.9;   // photo: reject the whole part when any tile >= this
const faultProb = (probs) => 1 - probs[INFO.good];

// ---------- server calls with an offline banner ----------
let online = null;
function setOnline(on) {
  if (on === online) return;
  online = on;
  $("offline").hidden = on;
  $("conn-pill").className = "pill " + (on ? "on" : "off");
  $("conn-text").textContent = on ? "AI server connected" : "AI server offline";
}
async function api(path, opts) {
  let r;
  try { r = await fetch(path, opts); } catch (e) { setOnline(false); throw new Error("The AI server is not reachable."); }
  setOnline(true);
  const body = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(body.error || `Server error ${r.status}`);
  return body;
}
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// ---------- line geometry (logical px, scaled to the canvas) ----------
const W = 960, H = 380;
const BELT_Y = 120, BELT_H = 120, BELT_END = 905;
const SENSOR_X = 250, ARM_X = 590, ITEM = 92, SPACING = 165, ARM_SPEED = 900, MAX_SPEED = 320;
const STROKE = BELT_H + 28;
// The arm must finish a push before the next part can reach it, or a rejected part would slip past.
console.assert((2 * STROKE) / ARM_SPEED < SPACING / MAX_SPEED, "pusher arm too slow for the fastest belt speed");
const BIN = { x: ARM_X - 80, y: BELT_Y + BELT_H + 38, w: 160, h: 86 };
const C = { belt: "#2B3446", stripe: "#3A4559", text: "#94A3B8", ok: "#22C55E", bad: "#EF4444",
            info: "#38BDF8", arm: "#F59E0B", rod: "#CBD5E1", fg: "#F8FAFC" };

const canvas = $("line"), ctx = canvas.getContext("2d");
let S;                                  // simulation state, see reset()
let running = false, stepping = false, speed = 150, lastT = 0;
const queue = [];                       // prefetched tiles waiting to enter the belt
let fetching = 0;

function reset() {
  S = { items: [], armExt: 0, armDir: 0, armItem: null, flash: 0, t: 0, stripe: 0,
        n: 0, correct: 0, passed: 0, rejected: 0, caught: 0, escaped: 0, falseRej: 0, goodPass: 0,
        ms: [], hist: [], log: [] };
  $("log").tBodies[0].innerHTML = '<tr class="empty"><td colspan="7">Press <b>Start</b> (or Space) to run the line.</td></tr>';
  $("last-img").removeAttribute("src");
  ["last-dec", "last-p", "last-true"].forEach((id) => ($(id).textContent = "–"));
  updateStats();
}

async function prefetch() {
  while (queue.length + fetching < 3) {
    fetching++;
    try {
      const d = await api("/api/next");
      const img = new Image();
      img.src = d.image;
      await img.decode();
      queue.push({ ...d, img });
    } catch (e) {
      fetching--;
      setTimeout(prefetch, 2000);  // server down: keep trying, the belt resumes by itself
      return;
    }
    fetching--;
  }
}

function inspect(it) {
  // Sensor trigger: the AI result is turned into a decision with the threshold set right now.
  it.p = faultProb(it.probs);
  it.reject = it.p >= threshold;
  it.faulty = it.true !== INFO.good;
  it.ok = it.reject === it.faulty;
  S.n++; S.correct += it.ok; S.ms.push(it.ms); S.hist.push(it.ok ? 1 : 0); S.flash = 0.25;
  addLog(it);
  showLast(it);
  if (stepping) {
    stepping = false; setRunning(false);
    say(`Part ${S.n}: ${it.reject ? "rejected" : "passed"}, fault probability ${pct(it.p)}, true label ${it.true}, ${it.ok ? "correct" : "AI wrong"}.`);
  }
}

function finish(it, rejected) {
  it.done = true;
  if (rejected) { S.rejected++; it.faulty ? S.caught++ : S.falseRej++; }
  else { S.passed++; it.faulty ? S.escaped++ : S.goodPass++; }
  updateStats();
}

function update(dt) {
  S.t += dt;
  const dx = speed * dt;
  if (!REDUCED) S.stripe = (S.stripe + dx) % 40;
  S.flash = Math.max(0, S.flash - dt);
  const last = S.items[S.items.length - 1];
  if ((!last || last.x + ITEM / 2 >= SPACING) && queue.length) {
    const it = queue.shift();
    Object.assign(it, { x: -ITEM / 2, y: BELT_Y + BELT_H / 2, state: "belt" });
    S.items.push(it);
    prefetch();
  }
  for (const it of S.items) {
    if (it.state === "belt") {
      const old = it.x; it.x += dx;
      if (old < SENSOR_X && it.x >= SENSOR_X) inspect(it);
      if (it.reject && old < ARM_X && it.x >= ARM_X && !S.armItem) {
        it.x = ARM_X; it.state = "pushed"; S.armItem = it; S.armDir = 1;
      } else if (it.x - ITEM / 2 > BELT_END) finish(it, false);
    } else if (it.state === "falling") {
      it.y += 480 * dt;
      if (it.y > BIN.y + BIN.h / 2) finish(it, true);
    }
  }
  if (S.armDir) {  // pusher arm: extend across the belt, drop the part in the bin, retract
    S.armExt += S.armDir * ARM_SPEED * dt;
    if (S.armDir === 1) {
      S.armItem.y = Math.max(S.armItem.y, BELT_Y + S.armExt + ITEM / 2 - 8);
      if (S.armExt >= STROKE) { S.armExt = STROKE; S.armDir = -1; S.armItem.state = "falling"; }
    } else if (S.armExt <= 0) { S.armExt = 0; S.armDir = 0; S.armItem = null; }
  }
  S.items = S.items.filter((i) => !i.done);
}

function roundRect(x, y, w, h, r, fill, stroke, lw = 2) {
  ctx.beginPath(); ctx.roundRect(x, y, w, h, r);
  if (fill) { ctx.fillStyle = fill; ctx.fill(); }
  if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = lw; ctx.stroke(); }
}
function label(text, x, y, color = C.text, size = 12, weight = 600, align = "left") {
  ctx.font = `${weight} ${size}px "Fira Sans","Segoe UI",sans-serif`;
  ctx.fillStyle = color; ctx.textAlign = align; ctx.fillText(text, x, y);
}

function draw() {
  ctx.clearRect(0, 0, W, H);
  roundRect(0, BELT_Y, BELT_END, BELT_H, 6, C.belt);
  ctx.strokeStyle = C.stripe; ctx.lineWidth = 2;
  for (let x = -40 + S.stripe; x < BELT_END; x += 40) { ctx.beginPath(); ctx.moveTo(x, BELT_Y + 4); ctx.lineTo(x, BELT_Y + BELT_H - 4); ctx.stroke(); }
  label("CONVEYOR  →", 12, BELT_Y - 10);
  label("PASS →", BELT_END - 4, BELT_Y + BELT_H + 20, C.ok, 13, 700, "right");
  roundRect(BIN.x, BIN.y, BIN.w, BIN.h, 8, "#3B1D24", C.bad);
  label("REJECT BIN", BIN.x + BIN.w / 2, BIN.y + BIN.h + 18, "#F87171", 12, 700, "center");
  ctx.strokeStyle = S.flash > 0 ? C.bad : "#7F3B3B"; ctx.lineWidth = S.flash > 0 ? 4 : 1.5;
  ctx.beginPath(); ctx.moveTo(SENSOR_X, BELT_Y - 30); ctx.lineTo(SENSOR_X, BELT_Y + BELT_H + 8); ctx.stroke();
  roundRect(SENSOR_X - 24, BELT_Y - 72, 48, 36, 6, C.info);
  ctx.beginPath(); ctx.arc(SENSOR_X, BELT_Y - 54, 9, 0, Math.PI * 2); ctx.fillStyle = "#0F172A"; ctx.fill();
  label("SENSOR + CAMERA + AI", SENSOR_X, BELT_Y - 84, C.text, 12, 600, "center");
  for (const it of S.items) {
    const x = it.x - ITEM / 2, y = it.y - ITEM / 2;
    ctx.drawImage(it.img, x, y, ITEM, ITEM);
    if (it.p === undefined) { roundRect(x, y, ITEM, ITEM, 3, null, "#64748B", 1.5); continue; }
    const col = it.reject ? C.bad : C.ok;
    roundRect(x, y, ITEM, ITEM, 3, null, col, 3);
    label(`${it.reject ? "✕ REJECT" : "✓ PASS"} ${pct(it.p)}`, x, it.state === "belt" ? y - 7 : y + ITEM + 15, col, 12, 700);
  }
  roundRect(ARM_X - 32, BELT_Y - 72, 64, 28, 5, C.arm);
  ctx.fillStyle = C.rod; ctx.fillRect(ARM_X - 5, BELT_Y - 44, 10, 18 + S.armExt);
  roundRect(ARM_X - 56, BELT_Y - 26 + S.armExt, 112, 12, 3, C.arm);
  label("PUSHER ARM", ARM_X, BELT_Y - 84, C.text, 12, 600, "center");
  if (!running && S.n === 0) {
    roundRect(W / 2 - 180, 18, 360, 40, 8, "#0F172ACC", "#475569", 1);
    label(INFO ? "Paused — press Start or Space" : "Waiting for the AI server…", W / 2, 44, C.fg, 15, 600, "center");
  }
}

function frame(t) {
  const dt = Math.min((t - lastT) / 1000, 0.05); lastT = t;
  if (running && INFO) update(dt);
  draw();
  requestAnimationFrame(frame);
}

function fitCanvas(cv, w, h) {
  const dpr = window.devicePixelRatio || 1;
  if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) {
    cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr);
    cv.style.width = w + "px"; cv.style.height = h + "px";
  }
  const g = cv.getContext("2d");
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  return g;
}

// ---------- dashboard ----------
function updateStats() {
  $("k-n").textContent = S.n;
  $("k-acc").textContent = S.n ? pct(S.correct / S.n) : "–";
  const recent = S.ms.slice(-50);
  $("k-ms").textContent = recent.length ? (recent.reduce((a, b) => a + b, 0) / recent.length).toFixed(1) + " ms" : "–";
  $("k-tp").textContent = S.t > 2 ? Math.round((S.n / S.t) * 60) + "/min" : "–";
  $("o-caught").textContent = S.caught; $("o-escaped").textContent = S.escaped;
  $("o-false").textContent = S.falseRej; $("o-goodpass").textContent = S.goodPass;
  drawSpark();
}

function drawSpark() {
  const cv = $("spark"), w = cv.parentElement.clientWidth - 32, h = 90;
  if (w <= 0) return;
  const g = fitCanvas(cv, w, h);
  g.clearRect(0, 0, w, h);
  g.font = "11px Consolas, monospace";
  for (const v of [0.5, 0.75, 1]) {
    const y = h - 6 - v * (h - 16);
    g.strokeStyle = "#334155"; g.setLineDash([3, 4]); g.beginPath(); g.moveTo(30, y); g.lineTo(w, y); g.stroke();
    g.setLineDash([]); g.fillStyle = "#94A3B8"; g.fillText(v * 100 + "%", 0, y + 4);
  }
  if (S.hist.length < 2) return;
  let sum = 0;
  const pts = S.hist.map((v, i) => (sum += v) / (i + 1)).slice(-150), n = pts.length;
  g.strokeStyle = C.ok; g.lineWidth = 2; g.beginPath();
  pts.forEach((v, i) => { const x = 30 + (i / (n - 1)) * (w - 32), y = h - 6 - v * (h - 16); i ? g.lineTo(x, y) : g.moveTo(x, y); });
  g.stroke();
  $("spark-note").textContent = `Running accuracy: ${pct(S.correct / S.n)} after ${S.n} parts.`;
}

const badge = (reject) => reject ? `<span class="badge reject">${icon("x")}Reject</span>` : `<span class="badge pass">${icon("check")}Pass</span>`;
function outcome(it) {
  if (it.reject && it.faulty) return `<span class="badge pass">${icon("check")}Caught</span>`;
  if (!it.reject && !it.faulty) return `<span class="badge pass">${icon("check")}Correct pass</span>`;
  if (!it.reject && it.faulty) return `<span class="badge reject">${icon("x")}Escaped</span>`;
  return `<span class="badge warn">${icon("alert")}False reject</span>`;
}

function addLog(it) {
  S.log.push({ n: S.n, tile: it.name, decision: it.reject ? "reject" : "pass", fault_prob: it.p.toFixed(4),
               threshold, true_label: it.true, correct: it.ok, ms: it.ms });
  const body = $("log").tBodies[0];
  if (body.querySelector(".empty")) body.innerHTML = "";
  const tr = document.createElement("tr");
  tr.dataset.ok = it.ok;
  tr.innerHTML = `<td class="mono">${S.n}</td><td><img alt="tile ${S.n}" src="${it.image}"></td><td>${badge(it.reject)}</td>
    <td class="mono">${pct(it.p)}</td><td>${esc(it.true)}</td><td>${outcome(it)}</td><td class="mono">${it.ms.toFixed(1)} ms</td>`;
  body.prepend(tr);
  while (body.rows.length > 100) body.deleteRow(-1);  // keep the page light; the CSV has everything
}

function showLast(it) {
  $("last-img").src = it.image;
  $("last-img").style.borderColor = it.reject ? C.bad : C.ok;
  $("last-dec").innerHTML = badge(it.reject);
  $("last-p").textContent = pct(it.p);
  $("last-true").innerHTML = `${esc(it.true)} ${it.ok ? "" : '<span class="badge warn">AI wrong</span>'}`;
}

function exportCsv() {
  if (!S.log.length) return say("Nothing to export yet.");
  const cols = Object.keys(S.log[0]);
  const csv = [cols.join(","), ...S.log.map((r) => cols.map((c) => r[c]).join(","))].join("\n");
  const a = Object.assign(document.createElement("a"), {
    href: URL.createObjectURL(new Blob([csv], { type: "text/csv" })),
    download: `inspection-log-${new Date().toISOString().slice(0, 19).replace(/:/g, "")}.csv` });
  a.click(); URL.revokeObjectURL(a.href);
}

function setRunning(on) {
  running = on;
  const b = $("btn-run");
  b.classList.toggle("pause", on);
  b.innerHTML = on ? `${icon("pause")}<span>Pause</span>` : `${icon("play")}<span>Start</span>`;
  $("run-pill").className = "pill " + (on ? "on" : "");
  $("run-text").textContent = on ? "Line running" : "Line paused";
}

function setThreshold(v) {
  threshold = v / 100;
  for (const id of ["thr", "thr2"]) { $(id).value = v; $(id + "-out").textContent = v + "%"; }
  document.querySelectorAll(".presets .chip").forEach((c) => c.setAttribute("aria-pressed", +c.dataset.t === v));
  const row = INFO?.curve?.[String(v)];
  $("thr-expect").innerHTML = row
    ? `At ${v}%: catches <b>≈${row[0]}%</b> of defects, rejects <b>≈${row[1]}%</b> of good parts <span class="help">(measured on the test set)</span>`
    : "Run <code>python make_charts.py</code> to show the expected catch and scrap rates here.";
  drawPhoto();
}

function say(text) { $("announce").textContent = text; }

// ---------- tabs ----------
function selectTab(name) {
  for (const t of ["line", "photo"]) {
    const on = t === name;
    $("tab-" + t).setAttribute("aria-selected", on);
    $("tab-" + t).tabIndex = on ? 0 : -1;
    $("view-" + t).hidden = !on;
  }
  if (name === "photo") { setRunning(false); drawPhoto(); } else drawSpark();
}

// ---------- photo inspection ----------
let PHOTO = null;  // { img, res, name, selected }
const photoCv = $("photo");

async function inspectFile(blob, name) {
  const err = $("photo-error");
  err.hidden = true;
  if (blob.size > 15 * 1024 * 1024) { err.textContent = "That photo is larger than 15 MB."; err.hidden = false; return; }
  $("verdict").innerHTML = '<span class="help">Inspecting…</span>';
  try {
    const res = await api("/api/inspect", { method: "POST", body: blob, headers: { "X-Filename": name } });
    const img = new Image();
    img.src = URL.createObjectURL(blob);
    await img.decode();
    if (PHOTO) URL.revokeObjectURL(PHOTO.img.src);  // free the previous photo
    PHOTO = { img, res, name, selected: null };
    $("photo-card").hidden = false;
    $("drop").classList.add("compact");
    document.querySelectorAll("#demo-list button").forEach((b) => b.setAttribute("aria-pressed", b.dataset.n === name));
    drawPhoto();
    say(`${name}: ${$("verdict").innerText.replace(/\s+/g, " ")}`);
  } catch (e) {
    err.textContent = e.message; err.hidden = false;
    $("verdict").innerHTML = '<span class="help">No photo inspected yet.</span>';
  }
}

function heat(p) {  // green -> amber -> red
  const s = [[34, 197, 94], [245, 158, 11], [239, 68, 68]];
  const [a, b, t] = p < 0.5 ? [s[0], s[1], p * 2] : [s[1], s[2], (p - 0.5) * 2];
  return a.map((v, i) => Math.round(v + (b[i] - v) * t));
}

function drawPhoto() {
  if (!PHOTO || $("view-photo").hidden) return;
  const { img, res } = PHOTO;
  // Fit the whole photo on screen: limited by the card width and by the window height.
  const maxW = photoCv.parentElement.clientWidth - 20, maxH = Math.max(320, innerHeight - 300);  // leaves room for the top bar and upload box
  const s = Math.min(maxW / res.width, maxH / res.height);
  const w = res.width * s, h = res.height * s, t = res.tile * s;
  const g = fitCanvas(photoCv, w, h);
  g.drawImage(img, 0, 0, w, h);
  for (const tile of res.tiles) {
    const x = tile.x * s, y = tile.y * s, p = tile.p;
    if (p === null) {  // background tile: hatched, not judged
      g.save(); g.beginPath(); g.rect(x, y, t, t); g.clip();
      g.strokeStyle = "#47556999"; g.lineWidth = 1;
      for (let k = -t; k < t; k += 8) { g.beginPath(); g.moveTo(x + k, y); g.lineTo(x + k + t, y + t); g.stroke(); }
      g.restore();
      continue;
    }
    const [R, G, B] = heat(p);
    g.fillStyle = `rgba(${R},${G},${B},${0.1 + 0.4 * p})`; g.fillRect(x, y, t, t);
    g.strokeStyle = p >= threshold ? "#fff" : "#0F172A55"; g.lineWidth = p >= threshold ? 2 : 1;
    g.strokeRect(x + 1, y + 1, t - 2, t - 2);
    if (t >= 40) { g.font = `600 ${Math.min(16, Math.max(10, t / 7))}px Consolas, monospace`; g.fillStyle = "#fff"; g.fillText(pct(p), x + 5, y + Math.max(13, t / 6)); }
  }
  if ($("show-boxes").checked) {
    g.strokeStyle = C.info; g.lineWidth = 2; g.setLineDash([5, 3]);
    for (const [bx, by, bw, bh] of res.boxes) g.strokeRect(bx * w - 3, by * h - 3, bw * w + 6, bh * h + 6);
    g.setLineDash([]);
  }
  if (PHOTO.selected) { g.strokeStyle = C.info; g.lineWidth = 4; g.strokeRect(PHOTO.selected.x * s, PHOTO.selected.y * s, t, t); }
  renderVerdict();
}

function renderVerdict() {
  const { res } = PHOTO;
  const judged = res.tiles.filter((x) => x.p !== null).sort((a, b) => b.p - a.p);
  const suspicious = judged.filter((x) => x.p >= threshold);
  const maxP = judged.length ? judged[0].p : 0;
  const state = maxP >= partThreshold ? "reject" : suspicious.length ? "check" : "pass";
  const title = { reject: [icon("x"), "REJECT"], check: [icon("eye"), "CHECK"], pass: [icon("check"), "PASS"] }[state];
  const why = {
    reject: `One or more tiles reached the part reject threshold (highest ${pct(maxP)} ≥ ${pct(partThreshold)}).`,
    check: `No tile reached ${pct(partThreshold)}, but ${suspicious.length} area${suspicious.length > 1 ? "s are" : " is"} suspicious: have a person look.`,
    pass: `No tile reached the ${pct(threshold)} suspicious-area threshold.`,
  }[state];
  $("verdict").className = "verdict " + state;
  $("verdict").innerHTML = `<span class="big">${title.join("")}</span><span>${why}</span>
    <span class="help">${res.judged} rubber tiles judged · ${res.boxes.length ? res.boxes.length + " defects annotated by humans · " : ""}${res.ms} ms per tile</span>`;
  $("top-tiles").innerHTML = suspicious.length
    ? suspicious.slice(0, 8).map((x) => {
        const sel = PHOTO.selected === x;
        return `<li><button data-x="${x.x}" data-y="${x.y}" aria-pressed="${sel}"><span class="mono">x ${x.x}, y ${x.y}</span><span>${pct(x.p)} ${x.p >= partThreshold ? '<span class="badge reject">reject</span>' : '<span class="badge warn">check</span>'}</span></button></li>`;
      }).join("") + (suspicious.length > 8 ? `<li class="help">…and ${suspicious.length - 8} more</li>` : "")
    : '<li class="help">None at this threshold.</li>';
}

$("top-tiles").addEventListener("click", (e) => {
  const b = e.target.closest("button"); if (!b) return;
  const tile = PHOTO.res.tiles.find((x) => x.x === +b.dataset.x && x.y === +b.dataset.y);
  PHOTO.selected = PHOTO.selected === tile ? null : tile;
  drawPhoto();
  $("top-tiles").querySelector(`button[data-x="${b.dataset.x}"][data-y="${b.dataset.y}"]`)?.focus();
});

photoCv.addEventListener("mousemove", (e) => {
  if (!PHOTO) return;
  const r = photoCv.getBoundingClientRect(), s = r.width / PHOTO.res.width, t = PHOTO.res.tile;
  const px = (e.clientX - r.left) / s, py = (e.clientY - r.top) / s;
  // last match wins: edge tiles overlap their neighbours and are drawn on top
  const tile = PHOTO.res.tiles.filter((x) => px >= x.x && px < x.x + t && py >= x.y && py < x.y + t).pop();
  $("photo-hover").textContent = !tile ? "" : tile.p === null ? `Tile at x ${tile.x}, y ${tile.y}: background, not judged`
    : `Tile at x ${tile.x}, y ${tile.y}: fault probability ${pct(tile.p)} → ${tile.p >= partThreshold ? "reject" : tile.p >= threshold ? "suspicious" : "ok"}`;
});

// ---------- wiring ----------
function wire() {
  $("btn-run").onclick = () => setRunning(!running);
  $("btn-step").onclick = () => { stepping = true; setRunning(true); };
  $("btn-reset").onclick = () => { setRunning(false); reset(); };
  $("btn-csv").onclick = exportCsv;
  $("only-mistakes").onchange = (e) => $("log").classList.toggle("only-mistakes", e.target.checked);
  $("speed").oninput = (e) => { speed = +e.target.value; $("speed-out").textContent = speed + " px/s"; };
  $("thr").oninput = $("thr2").oninput = (e) => setThreshold(+e.target.value);
  document.querySelector(".presets").onclick = (e) => { const c = e.target.closest(".chip"); if (c) setThreshold(+c.dataset.t); };
  $("pthr").oninput = (e) => { partThreshold = e.target.value / 100; $("pthr-out").textContent = e.target.value + "%"; drawPhoto(); };
  $("show-boxes").onchange = drawPhoto;
  $("tab-line").onclick = () => selectTab("line");
  $("tab-photo").onclick = () => selectTab("photo");
  document.querySelector(".tabs").addEventListener("keydown", (e) => {
    if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
    const next = $("tab-line").getAttribute("aria-selected") === "true" ? "photo" : "line";
    selectTab(next); $("tab-" + next).focus();
  });
  document.addEventListener("keydown", (e) => {
    if ($("view-line").hidden || e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.target.matches("input, textarea, select")) return;
    if (e.key === " " && !e.target.matches("button, [role=button]")) { e.preventDefault(); if (INFO) setRunning(!running); }
    else if (e.key.toLowerCase() === "s" && INFO) $("btn-step").click();
    else if (e.key.toLowerCase() === "r") $("btn-reset").click();
  });
  const drop = $("drop"), file = $("file");
  drop.onclick = () => file.click();
  drop.onkeydown = (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); file.click(); } };
  file.onchange = () => { if (file.files[0]) inspectFile(file.files[0], file.files[0].name); file.value = ""; };
  drop.ondragover = (e) => { e.preventDefault(); drop.classList.add("over"); };
  drop.ondragleave = () => drop.classList.remove("over");
  drop.ondrop = (e) => { e.preventDefault(); drop.classList.remove("over"); const f = e.dataTransfer.files[0]; if (f) inspectFile(f, f.name); };
  $("demo-list").onclick = async (e) => {
    const n = e.target.closest("button")?.dataset.n; if (!n) return;
    try { inspectFile(await (await fetch("/demo/photos/" + encodeURIComponent(n))).blob(), n); }
    catch { setOnline(false); }
  };
  let raf = 0;
  window.addEventListener("resize", () => { cancelAnimationFrame(raf); raf = requestAnimationFrame(() => { drawPhoto(); drawSpark(); }); });
}

async function init() {
  fitCanvas(canvas, W, H);
  canvas.style.width = canvas.style.height = "";  // the line canvas is sized by CSS (aspect-ratio)
  reset();
  wire();
  requestAnimationFrame((t) => { lastT = t; frame(t); });
  while (!INFO) {  // wait for the server, however long it takes to start
    try { INFO = await api("/api/info"); } catch { await sleep(2000); }
  }
  $("device-pill").textContent = `ResNet18 · ${INFO.device}`;
  if (INFO.test) $("device-pill").title = INFO.test;
  $("btn-run").disabled = $("btn-step").disabled = false;
  setThreshold(50);
  prefetch();
  const demos = await api("/api/demo-photos").catch(() => []);
  if (demos.length) {
    $("demo-row").hidden = false;
    $("demo-list").innerHTML = demos.map((n) => `<button data-n="${esc(n)}" aria-pressed="false">${esc(n)}</button>`).join("");
  }
}
init();
