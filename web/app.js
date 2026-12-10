// Browser inspection line. The AI runs in Python (app.py); this file draws and decides.
"use strict";
const $ = (id) => document.getElementById(id);
const REDUCED = matchMedia("(prefers-reduced-motion: reduce)").matches;

// ---------- shared state ----------
let INFO = null;                 // from /api/info
let threshold = 0.5;             // reject when P(fault) >= threshold
const pct = (p) => (p * 100).toFixed(0) + "%";
const faultProb = (probs) => 1 - probs[INFO.good];

// ---------- line geometry (logical px, scaled to the canvas) ----------
const W = 960, H = 380;
const BELT_Y = 120, BELT_H = 120, BELT_END = 905;
const SENSOR_X = 250, ARM_X = 590, ITEM = 92, SPACING = 165, ARM_SPEED = 900;
const BIN = { x: ARM_X - 80, y: BELT_Y + BELT_H + 38, w: 160, h: 86 };
const C = { belt: "#2B3446", stripe: "#3A4559", text: "#94A3B8", ok: "#22C55E", bad: "#EF4444",
            warn: "#F59E0B", info: "#38BDF8", arm: "#F59E0B", rod: "#CBD5E1", fg: "#F8FAFC" };

const canvas = $("line"), ctx = canvas.getContext("2d");
let S;              // simulation state, see reset()
let running = false, stepping = false, speed = 150, lastT = 0;
const queue = [];   // prefetched tiles waiting to enter the belt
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
      const d = await (await fetch("/api/next")).json();
      const img = new Image();
      img.src = d.image;
      await img.decode();
      queue.push({ ...d, img });
    } catch (e) { console.error(e); break; } finally { fetching--; }
  }
}

function inspect(it) {
  // Sensor trigger: the AI result is applied with the threshold set right now.
  it.p = faultProb(it.probs);
  it.reject = it.p >= threshold;
  it.faulty = it.true !== INFO.good;
  it.ok = it.reject === it.faulty;
  S.n++; S.correct += it.ok; S.ms.push(it.ms); S.hist.push(it.ok ? 1 : 0); S.flash = 0.25;
  addLog(it);
  showLast(it);
  if (stepping) { stepping = false; setRunning(false); }
}

function finish(it, rejected) {
  it.done = true;
  if (rejected) { S.rejected++; it.faulty ? S.caught++ : S.falseRej++; }
  else { S.passed++; it.faulty ? S.escaped++ : S.goodPass++; }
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
  if (S.armDir) {  // pusher arm: extend across the belt, drop the item in the bin, retract
    const stroke = BELT_H + 28;
    S.armExt += S.armDir * ARM_SPEED * dt;
    if (S.armDir === 1) {
      S.armItem.y = Math.max(S.armItem.y, BELT_Y + S.armExt + ITEM / 2 - 8);
      if (S.armExt >= stroke) { S.armExt = stroke; S.armDir = -1; S.armItem.state = "falling"; }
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
  // belt
  roundRect(0, BELT_Y, BELT_END, BELT_H, 6, C.belt);
  ctx.strokeStyle = C.stripe; ctx.lineWidth = 2;
  for (let x = -40 + S.stripe; x < BELT_END; x += 40) { ctx.beginPath(); ctx.moveTo(x, BELT_Y + 4); ctx.lineTo(x, BELT_Y + BELT_H - 4); ctx.stroke(); }
  label("CONVEYOR  →", 12, BELT_Y - 10);
  label("PASS →", BELT_END - 4, BELT_Y + BELT_H + 20, C.ok, 13, 700, "right");
  // reject bin
  roundRect(BIN.x, BIN.y, BIN.w, BIN.h, 8, "#3B1D24", C.bad);
  label("REJECT BIN", BIN.x + BIN.w / 2, BIN.y + BIN.h + 18, "#F87171", 12, 700, "center");
  // sensor beam + camera
  ctx.strokeStyle = S.flash > 0 ? C.bad : "#7F3B3B"; ctx.lineWidth = S.flash > 0 ? 4 : 1.5;
  ctx.beginPath(); ctx.moveTo(SENSOR_X, BELT_Y - 30); ctx.lineTo(SENSOR_X, BELT_Y + BELT_H + 8); ctx.stroke();
  roundRect(SENSOR_X - 24, BELT_Y - 72, 48, 36, 6, C.info);
  ctx.beginPath(); ctx.arc(SENSOR_X, BELT_Y - 54, 9, 0, Math.PI * 2); ctx.fillStyle = "#0F172A"; ctx.fill();
  label("SENSOR + CAMERA + AI", SENSOR_X, BELT_Y - 84, C.text, 12, 600, "center");
  // items
  for (const it of S.items) {
    const x = it.x - ITEM / 2, y = it.y - ITEM / 2;
    ctx.drawImage(it.img, x, y, ITEM, ITEM);
    if (it.p === undefined) { roundRect(x, y, ITEM, ITEM, 3, null, "#64748B", 1.5); continue; }
    const col = it.reject ? C.bad : C.ok;
    roundRect(x, y, ITEM, ITEM, 3, null, col, 3);
    const tag = `${it.reject ? "✕ REJECT" : "✓ PASS"} ${pct(it.p)}`;
    label(tag, x, it.state === "belt" ? y - 7 : y + ITEM + 15, col, 12, 700);
  }
  // pusher arm
  roundRect(ARM_X - 32, BELT_Y - 72, 64, 28, 5, C.arm);
  ctx.fillStyle = C.rod; ctx.fillRect(ARM_X - 5, BELT_Y - 44, 10, 18 + S.armExt);
  roundRect(ARM_X - 56, BELT_Y - 26 + S.armExt, 112, 12, 3, C.arm);
  label("PUSHER ARM", ARM_X, BELT_Y - 84, C.text, 12, 600, "center");
  if (!running && S.n === 0) {
    roundRect(W / 2 - 170, 18, 340, 40, 8, "#0F172ACC", "#475569", 1);
    label("Paused — press Start or Space", W / 2, 44, C.fg, 15, 600, "center");
  }
}

function frame(t) {
  const dt = Math.min((t - lastT) / 1000, 0.05); lastT = t;
  if (running && INFO) update(dt);
  if (S) draw();
  requestAnimationFrame(frame);
}

function fitCanvas(cv, w, h) {
  const dpr = window.devicePixelRatio || 1;
  cv.width = w * dpr; cv.height = h * dpr;
  cv.getContext("2d").setTransform(dpr, 0, 0, dpr, 0, 0);
}

// ---------- dashboard ----------
function updateStats() {
  $("k-n").textContent = S.n;
  $("k-acc").textContent = S.n ? pct(S.correct / S.n) : "–";
  $("k-pass").textContent = S.passed;
  $("k-rej").textContent = S.rejected;
  const recent = S.ms.slice(-50);
  $("k-ms").textContent = recent.length ? (recent.reduce((a, b) => a + b, 0) / recent.length).toFixed(1) + " ms" : "–";
  $("k-tp").textContent = S.t > 2 ? Math.round((S.n / S.t) * 60) + "/min" : "–";
  $("o-caught").textContent = S.caught; $("o-escaped").textContent = S.escaped;
  $("o-false").textContent = S.falseRej; $("o-goodpass").textContent = S.goodPass;
  drawSpark();
}

function drawSpark() {
  const cv = $("spark"), w = cv.clientWidth, h = 90;
  fitCanvas(cv, w, h);
  const g = cv.getContext("2d");
  g.clearRect(0, 0, w, h);
  g.strokeStyle = "#334155"; g.lineWidth = 1; g.setLineDash([3, 4]);
  for (const v of [0.5, 0.75, 1]) { const y = h - 6 - v * (h - 16); g.beginPath(); g.moveTo(28, y); g.lineTo(w, y); g.stroke();
    g.fillStyle = "#94A3B8"; g.font = "11px Consolas, monospace"; g.fillText(v * 100 + "%", 0, y + 4); }
  g.setLineDash([]);
  if (S.hist.length < 2) return;
  // running accuracy: correct so far / inspected so far
  let sum = 0; const pts = S.hist.map((v, i) => (sum += v) / (i + 1));
  const shown = pts.slice(-150), n = shown.length;
  g.strokeStyle = "#22C55E"; g.lineWidth = 2; g.beginPath();
  shown.forEach((v, i) => { const x = 28 + (i / Math.max(n - 1, 1)) * (w - 30), y = h - 6 - v * (h - 16);
    i ? g.lineTo(x, y) : g.moveTo(x, y); });
  g.stroke();
  $("spark-note").textContent = `Running accuracy: ${pct(pts[pts.length - 1])} after ${S.n} items.`;
}

function badge(reject) {
  return reject
    ? '<span class="badge reject"><svg class="ic"><use href="#i-x"/></svg>Reject</span>'
    : '<span class="badge pass"><svg class="ic"><use href="#i-check"/></svg>Pass</span>';
}
function outcome(it) {
  if (it.reject && it.faulty) return '<span class="badge pass"><svg class="ic"><use href="#i-check"/></svg>Caught</span>';
  if (!it.reject && !it.faulty) return '<span class="badge pass"><svg class="ic"><use href="#i-check"/></svg>Correct pass</span>';
  if (!it.reject && it.faulty) return '<span class="badge reject"><svg class="ic"><use href="#i-x"/></svg>Escaped</span>';
  return '<span class="badge warn"><svg class="ic"><use href="#i-alert"/></svg>False reject</span>';
}

function addLog(it) {
  S.log.push({ n: S.n, tile: it.name, decision: it.reject ? "reject" : "pass", fault_prob: it.p.toFixed(4),
               threshold: threshold, true_label: it.true, correct: it.ok, ms: it.ms });
  const body = $("log").tBodies[0];
  if (body.querySelector(".empty")) body.innerHTML = "";
  const tr = document.createElement("tr");
  tr.innerHTML = `<td class="mono">${S.n}</td><td><img alt="tile ${S.n}" src="${it.image}"></td><td>${badge(it.reject)}</td>
    <td class="mono">${pct(it.p)}</td><td>${it.true}</td><td>${outcome(it)}</td><td class="mono">${it.ms.toFixed(1)} ms</td>`;
  body.prepend(tr);
  while (body.rows.length > 100) body.deleteRow(-1);  // keep the page light; CSV has everything
}

function showLast(it) {
  $("last-img").src = it.image;
  $("last-img").style.borderColor = it.reject ? "#EF4444" : "#22C55E";
  $("last-dec").innerHTML = badge(it.reject);
  $("last-p").textContent = pct(it.p);
  $("last-true").innerHTML = `${it.true} ${it.ok ? "" : '<span class="badge warn">AI wrong</span>'}`;
  updateStats();
}

function exportCsv() {
  if (!S.log.length) return;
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
  b.innerHTML = on ? '<svg class="ic"><use href="#i-pause"/></svg><span>Pause</span>' : '<svg class="ic"><use href="#i-play"/></svg><span>Start</span>';
  $("run-pill").classList.toggle("running", on);
  $("run-text").textContent = on ? "Running" : "Paused";
}

function setThreshold(v) {
  threshold = v / 100;
  for (const id of ["thr", "thr2"]) { $(id).value = v; $(id + "-out").textContent = v + "%"; }
  drawPhoto();
}

// ---------- tabs ----------
function selectTab(name) {
  for (const t of ["line", "photo"]) {
    const on = t === name;
    $("tab-" + t).setAttribute("aria-selected", on);
    $("tab-" + t).tabIndex = on ? 0 : -1;
    $("view-" + t).hidden = !on;
  }
  if (name === "photo") { setRunning(false); drawPhoto(); }
}

// ---------- photo inspection ----------
let PHOTO = null;  // { img, res }
const photoCv = $("photo");

async function inspectFile(blob, name) {
  const err = $("photo-error");
  err.hidden = true;
  if (blob.size > 15 * 1024 * 1024) { err.textContent = "That photo is larger than 15 MB."; err.hidden = false; return; }
  $("verdict").innerHTML = '<span class="help">Inspecting…</span>';
  try {
    const r = await fetch("/api/inspect", { method: "POST", body: blob, headers: { "X-Filename": name } });
    const res = await r.json();
    if (!r.ok) throw new Error(res.error || "Inspection failed.");
    const img = new Image();
    img.src = URL.createObjectURL(blob);
    await img.decode();
    PHOTO = { img, res, name };
    $("photo-card").hidden = false;
    drawPhoto();
  } catch (e) {
    err.textContent = e.message; err.hidden = false;
    $("verdict").innerHTML = '<span class="help">No photo inspected yet.</span>';
  }
}

function heat(p) {  // green -> amber -> red
  const stops = [[34, 197, 94], [245, 158, 11], [239, 68, 68]];
  const t = p < 0.5 ? p * 2 : (p - 0.5) * 2, [a, b] = p < 0.5 ? [stops[0], stops[1]] : [stops[1], stops[2]];
  return a.map((v, i) => Math.round(v + (b[i] - v) * t));
}

function drawPhoto() {
  if (!PHOTO || $("view-photo").hidden) return;
  const { img, res } = PHOTO;
  const w = photoCv.clientWidth, h = (w * res.height) / res.width;
  fitCanvas(photoCv, w, h);
  const g = photoCv.getContext("2d"), s = w / res.width, t = res.tile * s;
  g.drawImage(img, 0, 0, w, h);
  const tiles = [];
  res.grid.forEach((row, r) => row.forEach((p, c) => {
    const x = c * t, y = r * t;
    if (p === null) {  // background tile: hatch, not judged
      g.strokeStyle = "#47556999"; g.lineWidth = 1;
      for (let k = -t; k < t; k += 8) { g.beginPath(); g.moveTo(x + Math.max(k, 0), y + Math.max(-k, 0)); g.lineTo(x + Math.min(t, t + k), y + Math.min(t, t - k)); g.stroke(); }
      return;
    }
    tiles.push({ r, c, p });
    const [R, G, B] = heat(p);
    g.fillStyle = `rgba(${R},${G},${B},${0.12 + 0.4 * p})`; g.fillRect(x, y, t, t);
    if (p >= threshold) { g.strokeStyle = "#fff"; g.lineWidth = 2; g.strokeRect(x + 1, y + 1, t - 2, t - 2); }
    else { g.strokeStyle = "#0F172A55"; g.lineWidth = 1; g.strokeRect(x, y, t, t); }
    g.font = `600 ${Math.max(10, t / 7)}px Consolas, monospace`; g.fillStyle = "#fff";
    g.fillText(pct(p), x + 5, y + Math.max(12, t / 6));
  }));
  if ($("show-boxes").checked) {
    g.strokeStyle = "#38BDF8"; g.lineWidth = 2;
    for (const [bx, by, bw, bh] of res.boxes) g.strokeRect(bx * w - 3, by * h - 3, bw * w + 6, bh * h + 6);
  }
  // verdict + list
  const flagged = tiles.filter((x) => x.p >= threshold);
  const reject = flagged.length > 0;
  $("verdict").className = "verdict " + (reject ? "reject" : "pass");
  $("verdict").innerHTML = `<span class="big"><svg class="ic"><use href="#i-${reject ? "x" : "check"}"/></svg>${reject ? "REJECT" : "PASS"}</span>
    <span>${flagged.length} of ${res.judged} tiles flagged at ${pct(threshold)}</span>
    <span class="help">${res.boxes.length ? res.boxes.length + " defects annotated by humans · " : ""}${res.ms} ms per tile</span>`;
  const top = tiles.sort((a, b) => b.p - a.p).slice(0, 5);
  $("top-tiles").innerHTML = top.length ? top.map((x) => `<li><span class="mono">row ${x.r + 1}, col ${x.c + 1}</span> — ${pct(x.p)} ${x.p >= threshold ? '<span class="badge reject">flagged</span>' : ""}</li>`).join("")
    : '<li class="help">No rubber tiles found.</li>';
}

photoCv.addEventListener("mousemove", (e) => {
  if (!PHOTO) return;
  const rect = photoCv.getBoundingClientRect(), t = (PHOTO.res.tile * rect.width) / PHOTO.res.width;
  const c = Math.floor((e.clientX - rect.left) / t), r = Math.floor((e.clientY - rect.top) / t);
  const p = PHOTO.res.grid[r]?.[c];
  $("photo-hover").textContent = p === undefined ? "" : p === null ? `Row ${r + 1}, col ${c + 1}: background, not judged`
    : `Row ${r + 1}, col ${c + 1}: fault probability ${pct(p)} → ${p >= threshold ? "flagged" : "ok"}`;
});

// ---------- wiring ----------
function wire() {
  $("btn-run").onclick = () => setRunning(!running);
  $("btn-step").onclick = () => { stepping = true; setRunning(true); };
  $("btn-reset").onclick = () => { setRunning(false); reset(); };
  $("btn-csv").onclick = exportCsv;
  $("speed").oninput = (e) => { speed = +e.target.value; $("speed-out").textContent = speed + " px/s"; };
  $("thr").oninput = $("thr2").oninput = (e) => setThreshold(+e.target.value);
  $("show-boxes").onchange = drawPhoto;
  $("tab-line").onclick = () => selectTab("line");
  $("tab-photo").onclick = () => selectTab("photo");
  $("view-line").closest("main").previousElementSibling.querySelector(".tabs").addEventListener("keydown", (e) => {
    if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
      const next = $("tab-line").getAttribute("aria-selected") === "true" ? "photo" : "line";
      selectTab(next); $("tab-" + next).focus();
    }
  });
  document.addEventListener("keydown", (e) => {
    if (e.target.matches("input, textarea, button, [role=button]") && e.key === " ") return;
    if ($("view-line").hidden) return;
    if (e.key === " ") { e.preventDefault(); setRunning(!running); }
    else if (e.key.toLowerCase() === "s") $("btn-step").click();
    else if (e.key.toLowerCase() === "r") $("btn-reset").click();
  });
  const drop = $("drop"), file = $("file");
  drop.onclick = () => file.click();
  drop.onkeydown = (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); file.click(); } };
  file.onchange = () => file.files[0] && inspectFile(file.files[0], file.files[0].name);
  drop.ondragover = (e) => { e.preventDefault(); drop.classList.add("over"); };
  drop.ondragleave = () => drop.classList.remove("over");
  drop.ondrop = (e) => { e.preventDefault(); drop.classList.remove("over"); const f = e.dataTransfer.files[0]; if (f) inspectFile(f, f.name); };
  window.addEventListener("resize", () => { drawPhoto(); if (S) drawSpark(); });
}

async function init() {
  fitCanvas(canvas, W, H);
  reset();
  wire();
  requestAnimationFrame((t) => { lastT = t; frame(t); });
  INFO = await (await fetch("/api/info")).json();
  $("device-pill").textContent = `ResNet18 · ${INFO.device}`;
  if (INFO.test) $("device-pill").title = INFO.test;
  prefetch();
  const demos = await (await fetch("/api/demo-photos")).json();
  if (demos.length) {
    $("demo-row").hidden = false;
    $("demo-list").innerHTML = demos.map((n) => `<button data-n="${n}">${n}</button>`).join("");
    $("demo-list").onclick = async (e) => {
      const n = e.target.dataset?.n; if (!n) return;
      inspectFile(await (await fetch("/demo/photos/" + encodeURIComponent(n))).blob(), n);
    };
  }
}
init();
