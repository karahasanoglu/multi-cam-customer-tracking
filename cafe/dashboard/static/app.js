"use strict";
const $ = id => document.getElementById(id), $$ = (q, r = document) => [...r.querySelectorAll(q)];
const PATHS = {cup:'<path d="M4 9h13v5a5 5 0 0 1-5 5H9a5 5 0 0 1-5-5V9z"/><path d="M17 11h1.5a2.5 2.5 0 0 1 0 5H17M8 3c0 1.5 1 1.5 1 3M12 3c0 1.5 1 1.5 1 3"/>',
 live:'<circle cx="12" cy="12" r="2"/><path d="M8 8a5.7 5.7 0 0 0 0 8M16 8a5.7 5.7 0 0 1 0 8M5 5a10 10 0 0 0 0 14M19 5a10 10 0 0 1 0 14"/>', home:'<path d="M4 11l8-7 8 7v9h-5v-6H9v6H4z"/>',
 play:'<rect x="3" y="5" width="18" height="14" rx="2"/><path d="M10 9l5 3-5 3z"/>', users:'<circle cx="9" cy="8" r="3.2"/><path d="M3 20c0-3.3 2.7-6 6-6s6 2.7 6 6M16 5.2a3 3 0 0 1 0 5.6M17.5 14.3A6 6 0 0 1 21 20"/>',
 bars:'<path d="M5 20v-8M10 20V7M15 20v-6M20 20V4"/>', gear:'<circle cx="12" cy="12" r="3"/><path d="M12 3v3M12 18v3M5.6 5.6l2.1 2.1M16.3 16.3l2.1 2.1M3 12h3M18 12h3M5.6 18.4l2.1-2.1M16.3 7.7l2.1-2.1"/>',
 bell:'<path d="M6 10a6 6 0 0 1 12 0c0 5 2 6 2 7H4c0-1 2-2 2-7zM10 20a2 2 0 0 0 4 0"/>', sun:'<circle cx="12" cy="12" r="4"/><path d="M12 3v2M12 19v2M3 12h2M19 12h2M5.6 5.6L7 7M17 17l1.4 1.4M5.6 18.4L7 17M17 7l1.4-1.4"/>', moon:'<path d="M20 14.5A8.5 8.5 0 0 1 9.5 4 8.5 8.5 0 1 0 20 14.5z"/>',
 stop:'<rect x="6" y="6" width="12" height="12" rx="2"/>', tri:'<path d="M7 4.5l12 7.5-12 7.5z"/>', pause:'<path d="M8 5v14M16 5v14" stroke-width="3.4"/>', redo:'<path d="M20 5v5h-5M19.5 10A8 8 0 1 0 20 14"/>', full:'<path d="M4 9V4h5M15 4h5v5M20 15v5h-5M9 20H4v-5"/>',
 cam:'<rect x="3" y="7" width="12" height="10" rx="2"/><path d="M15 11l6-3v8l-6-3z"/>', layers:'<path d="M12 4l9 5-9 5-9-5zM4 14l8 4.5 8-4.5"/>', spark:'<circle cx="6" cy="6" r="2"/><circle cx="18" cy="6" r="2"/><circle cx="6" cy="18" r="2"/><circle cx="18" cy="18" r="2"/><path d="M8 8l8 8M16 8l-8 8"/>',
 star:'<path d="M12 4l2 6 6 2-6 2-2 6-2-6-6-2 6-2z"/>', search:'<circle cx="11" cy="11" r="6"/><path d="M16 16l4 4"/>', table:'<path d="M3 8h18M6 8v11M18 8v11M6 12h12"/>', seat:'<path d="M7 4v9h10V4M7 13l-1 7M17 13l1 7M7 9h10"/>', clock:'<circle cx="12" cy="12" r="8.5"/><path d="M12 7.5V12l3 2"/>', next:'<path d="M9 5l7 7-7 7"/>', prev:'<path d="M15 5l-7 7 7 7"/>', check:'<path d="M5 12.5l4.5 4.5L19 7.5"/>'};
const svg = (n, s = 20) => `<svg viewBox="0 0 24 24" width="${s}" height="${s}" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${PATHS[n]}</svg>`;
const ic = (n, s) => `<i class="ic">${svg(n, s)}</i>`;
$$("i[data-i]").forEach(i => i.innerHTML = svg(i.dataset.i, i.dataset.i === "cup" ? 30 : 20));
const pad = n => String(n).padStart(2, "0");
const fmt = s => { s = Math.max(0, s || 0); return pad(Math.floor(s / 60)) + ":" + pad(Math.floor(s % 60)); };
const dur = s => { s = Math.round(s); return s >= 60 ? `${Math.floor(s / 60)} min ${s % 60} s` : `${s} s`; };
const cam = c => `CAM ${pad(c)}`, tab = t => `T${pad(t)}`, count = (n, w) => `${n} ${n === 1 ? (w === "people" ? "person" : w.replace(/s$/, "")) : w}`;
const json = async u => { const r = await fetch(u); if (!r.ok) throw new Error((await r.json().catch(() => ({}))).error || r.statusText); return r.json(); };
const when = t => { const d = new Date(t * 1000), day = d.toDateString() === new Date().toDateString() ? "Today" : d.toLocaleDateString("en-GB", {day: "numeric", month: "short"}); return `${day}, ${pad(d.getHours())}:${pad(d.getMinutes())}`; };
const kpi = (icon, label, val, note = "", cls = "") => `<div class="card kpi ${cls}">${ic(icon, 22)}<div><span>${label}</span><strong>${val}</strong>${note ? `<small>${note}</small>` : ""}</div></div>`;
const tip = $("tip");
function tips(box, extra = "") { $$("[data-tip]", box).forEach(e => { e.onmousemove = v => showTip(v, e.dataset.tip + extra); e.onmouseleave = hideTip; }); }
function showTip(v, h) { tip.innerHTML = h; tip.style.display = "block"; tip.style.left = Math.min(v.clientX + 14, innerWidth - tip.offsetWidth - 8) + "px"; tip.style.top = v.clientY + 14 + "px"; }
const hideTip = () => { tip.style.display = "none"; };
function toast(title, text) { const t = document.createElement("div"); t.className = "toast"; t.innerHTML = `<b>${title}</b><span class="muted">${text}</span>`; $("toasts").append(t); setTimeout(() => t.remove(), 6000); }
function tabs(id, show) { const b = $$("button", $(id)); b.forEach(x => x.onclick = () => { b.forEach(y => y.classList.toggle("on", y === x)); show(x.dataset.t || x.dataset.m); }); return v => b.find(x => (x.dataset.t || x.dataset.m) === v).click(); }
const views = root => t => $$(":scope > [data-v]", root).forEach(v => v.hidden = v.dataset.v !== t);

const PAGES = {live: ["Live", "Four cameras analysed together: tables, queue and people."], overview: ["Overview", "Summary of the selected analysis session."],
  recordings: ["Recording Analysis", "Watch the processed footage of a session."], people: ["Person Tracking", "Global IDs, cameras and visible time of every detected person."],
  analytics: ["Analytics", "Table occupancy, queue and group statistics of the session."], settings: ["Settings", "Model and tracking parameters."]};
let clips = [], sessions = [], page = "live", venue, session = null, D = null, boxes = null, loading = 0;
const L = {clip: null, phase: "idle", run: 0, state: null, bitmap: null, spots: null, alerts: [], cam: "all"};
function setTheme(t) { document.documentElement.dataset.theme = t; localStorage.setItem("theme", t); $("theme").innerHTML = svg(t === "dark" ? "sun" : "moon"); $("theme").title = t === "dark" ? "Light mode" : "Dark mode"; $$("#st-theme button").forEach(b => b.classList.toggle("on", b.dataset.m === t)); }
$("theme").onclick = () => setTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark");
$$("#st-theme button").forEach(b => b.onclick = () => setTheme(b.dataset.m));
function route() {
  const p = location.hash.slice(1); page = PAGES[p] ? p : "live";
  $$("nav a").forEach(a => { const on = a.hash === "#" + page; a.classList.toggle("on", on); on ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current"); });
  [$("title").textContent, $("subtitle").textContent] = PAGES[page]; document.title = PAGES[page][0] + " · CafeVision";
  $("tb-live").hidden = page !== "live"; $("tb-result").hidden = page === "live" || page === "settings";
  if (page !== "recordings") video.pause();
  render();
}
addEventListener("hashchange", route);
const NEEDS = ["overview", "recordings", "people", "analytics"];
function render() {
  const empty = NEEDS.includes(page) && !D;
  $$("section").forEach(s => s.classList.toggle("on", s.id === (empty ? "p-empty" : "p-" + page)));
  $("rs-again").hidden = page !== "people" || !D; showStatus(); hideTip(); $("modal").hidden = L.phase !== "starting" || page !== "live";
  if (page === "live") return drawLive();
  if (page === "settings") return renderSettings();
  if (D) ({overview: renderOverview, recordings: renderRecordings, people: renderPeople, analytics: renderAnalytics})[page]();
}
let resizing; addEventListener("resize", () => { clearTimeout(resizing); resizing = setTimeout(render, 150); });
function showStatus() {
  const s = $("status"), set = (t, c = "") => { s.textContent = t; s.className = "status " + c; };
  if (page === "live" || page === "settings") return set(...({idle: ["System ready"], starting: ["Starting analysis"], running: [`Analysis running ${fmt(L.state?.t)}`], paused: [`Paused ${fmt(L.state?.t)}`, "warn"], saving: ["Saving results", "warn"], done: ["Analysis completed"], error: ["Analysis failed", "bad"]})[L.phase]);
  if (!D) return set("No analysis", "off");
  const info = `${fmt(D.duration)} · ${D.cams.length} cameras`;
  D.complete ? set(`Analysis completed · ${info}`) : set(`Stopped early · ${info}`, "warn");
}

const options = (list, sel) => list.map(([v, t]) => `<option value="${v}" ${v === sel ? "selected" : ""}>${t}</option>`).join("");
const venues = () => [...new Map(clips.map(c => [c.venue, c.venue_name]))];
const sessionName = s => `${s.clip_name} · ${when(s.started)}`;
function fillLive() { $("lv-venue").innerHTML = options(venues(), L.clip.venue); $("lv-clip").innerHTML = options(clips.filter(c => c.venue === L.clip.venue).map(c => [c.id, `${c.name} · ${fmt(c.duration)}`]), L.clip.id); }
async function loadPlan() { const id = L.clip.id, p = await json("api/plan?id=" + id).catch(() => null); if (id === L.clip.id) { L.plan = p; drawLive(); } }
function pickClip(id) { L.clip = clips.find(c => c.id === id); fillLive(); L.state = null; L.spots = null; L.plan = null; setPhase("idle"); idleTiles(); loadPlan(); const s = sessions.find(s => s.clip_id === id); pickSession(s ? s.id : "clip:" + id, L.clip.venue); }
$("lv-venue").onchange = e => pickClip(clips.find(c => c.venue === e.target.value).id);
$("lv-clip").onchange = e => pickClip(e.target.value);
async function pickSession(id, v) {
  venue = v; session = sessions.find(s => s.id === id && s.venue === v) || null;
  const own = sessions.filter(s => s.venue === v), none = clips.filter(c => c.venue === v && !own.some(s => s.clip_id === c.id));
  $("rs-venue").innerHTML = options(venues(), v);
  $("rs-session").innerHTML = options([...own.map(s => [s.id, sessionName(s)]), ...none.map(c => ["clip:" + c.id, `${c.name} · Not analysed yet`])], id);
  const n = ++loading; D = null; boxes = null; person = null; video.pause(); video.removeAttribute("src");
  if (session) { const s = session, d = await json(s.base + "data.json"); if (n !== loading) return; d.base = s.base; d.times = d.timeline.map(x => x.t); D = d; mountRecordings(); }
  render();
}
$("rs-venue").onchange = e => { const v = e.target.value, s = sessions.find(s => s.venue === v); pickSession(s ? s.id : "clip:" + clips.find(c => c.venue === v).id, v); };
$("rs-session").onchange = e => pickSession(e.target.value, venue);
$("go-live").onclick = () => { const v = $("rs-session").value; if (v.startsWith("clip:") && ["idle", "done", "error"].includes(L.phase)) pickClip(v.slice(5)); location.hash = "live"; };
$("rs-again").onclick = () => { location.hash = "live"; if (["idle", "done", "error"].includes(L.phase)) { if (D) { const c = D.clip_id; pickClip(c); } startLive(); } };

const STATE = ["--else", "--seat", "--queue", "--staff"], PERSON = ["#17804f", "#8b57c9", "#b97a00", "#d03a82", "#2a6fc9", "#0b8080"];
const cssv = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
function drawTile(cv, src, sw, sh, i, list, spots, occ, byPerson) {
  const k = devicePixelRatio || 1, W = cv.clientWidth, H = cv.clientHeight; if (!W || !sw) return;
  if (cv.width !== Math.round(W * k) || cv.height !== Math.round(H * k)) { cv.width = Math.round(W * k); cv.height = Math.round(H * k); }
  const g = cv.getContext("2d"), pw = sw / 2, ph = sh / 2, z = Math.min(W / pw, H / ph), w = pw * z, h = ph * z, ox = (W - w) / 2, oy = (H - h) / 2;
  g.setTransform(k, 0, 0, k, 0, 0); g.fillStyle = "#000"; g.fillRect(0, 0, W, H);
  g.drawImage(src, (i % 2) * pw, (i >> 1) * ph, pw, ph, ox, oy, w, h);
  if (!list) return;
  const fs = Math.max(11, Math.min(17, w / 42)); g.font = `700 ${fs}px "Segoe UI",sans-serif`; g.textBaseline = "middle"; g.lineJoin = "round";
  for (const [t, [x, y]] of Object.entries(spots?.[i] || {})) { const X = ox + x * w / 1e4, Y = oy + y * h / 1e4; g.textAlign = "center"; g.lineWidth = 3.5; g.strokeStyle = "rgba(0,0,0,.75)"; g.strokeText(tab(t), X, Y); g.fillStyle = occ.has(+t) ? "#6ee7a8" : "#fff"; g.fillText(tab(t), X, Y); }
  g.textAlign = "left"; const colors = STATE.map(cssv);
  for (const [c, id, a, b, x2, y2, st] of list) {
    if (c !== i) continue;
    const X = ox + a * w / 1e4, Y = oy + b * h / 1e4, bw = (x2 - a) * w / 1e4, bh = (y2 - b) * h / 1e4, col = st !== 3 && byPerson ? PERSON[id % PERSON.length] : colors[st];
    const text = st === 3 ? "Staff" : "G" + id, tw = g.measureText(text).width + 10, th = fs + 6, ty = Y - th < oy ? Y : Y - th;
    g.lineWidth = 2; g.strokeStyle = col; g.strokeRect(X, Y, bw, bh); g.fillStyle = col; g.fillRect(X - 1, ty, tw, th); g.fillStyle = "#fff"; g.fillText(text, X + 4, ty + th / 2 + .5);
  }
}

function layout(geo) {
  const [x0, y0, x1, y1] = geo.bounds, turn = y1 - y0 > x1 - x0, R = ([x, y]) => turn ? [y, -x] : [x, y];
  const cams = Object.entries(geo.cameras).map(([c, m]) => { const [x, y] = R(m.pos); return {c, x, y, dir: m.dir - (turn ? 90 : 0), w: 0, h: 0, fixed: true}; });
  const size = v => Math.min(1.75, Math.max(1, v)), CH = .24, GAP = .12;
  const tables = Object.entries(geo.tables).map(([t, p]) => { const q = p.map(R), xs = q.map(v => v[0]), ys = q.map(v => v[1]), a = Math.min(...xs), b = Math.max(...xs), c = Math.min(...ys), d = Math.max(...ys); return {t, x: (a + b) / 2, y: (c + d) / 2, w: size(b - a), h: size(d - c), from: {x: (a + b) / 2, y: (c + d) / 2, w: b - a, h: d - c}}; });
  for (let n = 0; n < 200; n++) { let moved = false;
    for (let i = 0; i < tables.length; i++) for (const b of [...tables.slice(i + 1), ...cams]) { const a = tables[i], pad = b.fixed ? .4 : CH;
      const ox = (a.w + b.w) / 2 + CH + pad + GAP - Math.abs(a.x - b.x), oy = (a.h + b.h) / 2 + CH + pad + GAP - Math.abs(a.y - b.y); if (ox <= .001 || oy <= .001) continue;
      const k = ox < oy ? "x" : "y", d = Math.min(ox, oy) * (a[k] < b[k] ? -1 : 1); a[k] += b.fixed ? d : d / 2; if (!b.fixed) b[k] -= d / 2; moved = true; }
    if (!moved) break; }
  const X = [...tables.flatMap(t => [t.x - t.w / 2 - CH, t.x + t.w / 2 + CH]), ...cams.map(c => c.x)], Y = [...tables.flatMap(t => [t.y - t.h / 2 - CH, t.y + t.h / 2 + CH]), ...cams.map(c => c.y)], M = .5;
  return {tables, cams, CH, R, box: [Math.min(...X) - M, Math.min(...Y) - M, Math.max(...X) + M, Math.max(...Y) + M]};
}
function toPlan(lay, pos) {
  const [x, y] = lay.R(pos); let sw = 0, dx = 0, dy = 0;
  for (const t of lay.tables) { const f = t.from, d = Math.hypot(Math.max(0, Math.abs(x - f.x) - f.w / 2), Math.max(0, Math.abs(y - f.y) - f.h / 2)), w = 1 / (d + .1) ** 2; sw += w; dx += w * (t.x - f.x); dy += w * (t.y - f.y); }
  for (const c of lay.cams) sw += 1 / (Math.hypot(x - c.x, y - c.y) + .1) ** 2;
  return [x + dx / sw, y + dy / sw];
}
function planTracks(lay, timeline) {
  const side = {}, M = .12;
  return timeline.map(fr => new Map(fr.pos.map(([id, x, y]) => {
    let p = toPlan(lay, [x, y]);
    for (const b of lay.tables) {
      const w = b.w / 2 + M, h = b.h / 2 + M, dx = p[0] - b.x, dy = p[1] - b.y, key = id + ":" + b.t; if (Math.abs(dx) >= w || Math.abs(dy) >= h) { delete side[key]; continue; }
      const gap = [w + dx, w - dx, h + dy, h - dy], near = gap.indexOf(Math.min(...gap)), k = side[key] ??= near;
      p = [[b.x - w, p[1]], [b.x + w, p[1]], [p[0], b.y - h], [p[0], b.y + h]][k];
    }
    return [id, p];
  })));
}
function counterBox(geo, lay) {
  if (!geo.counter?.length) return null;
  const q = geo.counter.flat().map(lay.R), xs = q.map(v => v[0]), ys = q.map(v => v[1]), a = Math.min(...xs), b = Math.max(...xs), c = Math.min(...ys), d = Math.max(...ys), G = lay.CH + .1;
  const [x0, y0, x1, y1] = lay.box, inn = (v, lo, hi) => Math.min(hi, Math.max(lo, v)), mid = toPlan({...lay, R: p => p}, [(a + b) / 2, (c + d) / 2]);
  let best = null;
  for (let k = 1; k > .3; k -= .1) {
    const w = Math.max(1.1, Math.min(2.2, b - a) * k), h = Math.max(.6, Math.min(2.2, d - c) * k);
    for (let i = -15; i <= 15; i++) for (let j = -15; j <= 15; j++) {
      const x = inn(mid[0] + i * .1, x0 + w / 2 + .12, x1 - w / 2 - .12), y = inn(mid[1] + j * .1, y0 + h / 2 + .12, y1 - h / 2 - .12), cost = Math.hypot(x - mid[0], y - mid[1]) + .8 * (1 - k);
      if (best && cost >= best.cost) continue;
      if (lay.tables.some(t => Math.abs(t.x - x) < (t.w + w) / 2 + G && Math.abs(t.y - y) < (t.h + h) / 2 + G) || lay.cams.some(m => Math.abs(m.x - x) < w / 2 + .6 && Math.abs(m.y - y) < h / 2 + .45)) continue;
      best = {x, y, w, h, cost};
    }
  }
  return best;
}
function staffTwins(d) {
  const pos = {}, out = {}, staff = d.people.filter(p => p.staff).sort((a, b) => b.visible - a.visible);
  d.timeline.forEach((fr, k) => fr.pos.forEach(([id, x, y]) => { (pos[id] ||= new Map()).set(k, [x, y]); }));
  const seenTogether = (a, b) => Object.entries(a.cams).some(([c, s]) => s.some(([p, q]) => (b.cams[c] || []).some(([u, v]) => p < v && u < q)));
  staff.forEach((b, i) => staff.slice(0, i).forEach(a => {
    const far = [...pos[b.id] || []].filter(([k]) => pos[a.id]?.has(k)).map(([k, q]) => Math.hypot(q[0] - pos[a.id].get(k)[0], q[1] - pos[a.id].get(k)[1])).sort((x, y) => x - y);
    if (far.length && far[far.length >> 1] < 1.5 && !seenTogether(a, b)) (out[b.id] ||= []).push(a.id);
  }));
  return out;
}
function planPoints() {
  const lay = D.plan.layout, [x0, y0, x1] = lay.box, s = 440 / (x1 - x0);
  return D.tracks ||= planTracks(lay, D.timeline).map(m => new Map([...m].map(([id, p]) => [id, [(p[0] - x0) * s, (p[1] - y0) * s]])));
}
function drawPeople(g, t, i) {
  const T = D.times, tracks = planPoints(), at = k => tracks[k];
  const next = i + 1 < T.length ? at(i + 1) : null, f = next ? Math.min(1, Math.max(0, (t - T[i]) / (T[i + 1] - T[i]))) : 0; let from = i, lines = "", dots = "";
  while (from > 0 && T[i] - T[from - 1] <= 3) from--;
  for (const [id, p] of at(i)) {
    if (D.twins[id]?.some(a => at(i).has(a))) continue;
    const n = next?.get(id) || p, x = p[0] + (n[0] - p[0]) * f, y = p[1] + (n[1] - p[1]) * f, staff = D.staffIds.has(id), col = staff ? cssv(STATE[3]) : PERSON[id % PERSON.length], trail = [];
    for (let k = from; k <= i; k++) { const v = at(k).get(id); if (v) trail.push(v[0].toFixed(1) + "," + v[1].toFixed(1)); }
    lines += `<polyline points="${trail.join(" ")} ${x.toFixed(1)},${y.toFixed(1)}" fill="none" stroke="${col}" stroke-width="3" stroke-linecap="round" stroke-linejoin="round" opacity=".4"/>`;
    dots += `<g transform="translate(${x.toFixed(1)},${y.toFixed(1)})"><circle r="10" fill="${col}" stroke="var(--panel)" stroke-width="1.5"/><text y="3.6" text-anchor="middle" font-size="${id > 99 ? 8 : 10}" font-weight="700" fill="#fff">${staff ? "S" : id}</text></g>`;
  }
  g.innerHTML = lines + dots;
}
function drawPlan(box, geo, occ, share, people) {
  if (!geo) { box.innerHTML = '<p class="muted">No floor plan for this venue.</p>'; return; }
  const {tables, cams, CH, box: [x0, y0, x1, y1]} = geo.layout ||= layout(geo), W = 440, s = W / (x1 - x0), H = (y1 - y0) * s, X = x => (x - x0) * s, Y = y => (y - y0) * s;
  let g = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Floor plan"><rect x="2" y="2" width="${W - 4}" height="${H - 4}" rx="4" fill="var(--panel)" stroke="var(--text)" stroke-opacity=".75" stroke-width="2.5"/>`;
  for (const c of cams) { const x = X(c.x), y = Y(c.y); g += `<g transform="translate(${x},${y}) rotate(${c.dir})" fill="var(--muted)"><path d="M0 0L40-18A44 44 0 0 1 40 18Z" opacity=".13"/><rect x="-8" y="-6" width="13" height="12" rx="2.5"/><path d="M5-2.5l6-3.5v12l-6-3.5z"/></g><text x="${Math.min(W - 28, Math.max(28, x))}" y="${y > H - 30 ? y - 13 : y + 21}" text-anchor="middle" font-size="11" fill="var(--muted)">${cam(c.c)}</text>`; }
  const till = people && (geo.till ??= counterBox(geo, geo.layout) || false);
  if (till) g += `<rect x="${X(till.x - till.w / 2)}" y="${Y(till.y - till.h / 2)}" width="${till.w * s}" height="${till.h * s}" rx="4" fill="var(--grid)" stroke="var(--muted)" stroke-width="1.6"/><text x="${X(till.x)}" y="${Y(till.y) + 4}" text-anchor="middle" font-size="12" font-weight="600" fill="var(--text)">Counter</text>`;
  for (const t of tables) {
    const on = occ.has(+t.t), w = t.w * s, h = t.h * s, x = X(t.x) - w / 2, y = Y(t.y) - h / 2, c = CH * s, line = on ? "var(--accent)" : "var(--muted)", chair = (a, b, cw, ch) => `<rect x="${a}" y="${b}" width="${cw}" height="${ch}" rx="4" fill="var(--panel)" stroke="var(--muted)" stroke-width="1.6"/>`;
    const nx = Math.max(1, Math.round(t.w / .8)), ny = Math.max(1, Math.round(t.h / .8)), L = Math.min(.5 * s, .8 * Math.min(w / nx, h / ny));
    for (let i = 0; i < nx; i++) { const a = x + w * (i + .5) / nx - L / 2; g += chair(a, y - c, L, c + 4) + chair(a, y + h - 4, L, c + 4); }
    for (let i = 0; i < ny; i++) { const b = y + h * (i + .5) / ny - L / 2; g += chair(x - c, b, c + 4, L) + chair(x + w - 4, b, c + 4, L); }
    g += `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="8" fill="var(--panel)" stroke="${line}" stroke-width="2"/>${on ? `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="8" fill="var(--${share ? "g3" : "g1"})" opacity="${share ? .15 + .75 * share[t.t] : 1}"/>` : ""}<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="8" fill="none" stroke="${line}" stroke-width="2"/><text x="${x + w / 2}" y="${y + h / 2 + (share ? -1 : 5)}" text-anchor="middle" font-size="14" font-weight="700" fill="var(--text)">${tab(t.t)}</text>${share ? `<text x="${x + w / 2}" y="${y + h / 2 + 14}" text-anchor="middle" font-size="12" fill="var(--text)">${Math.round(100 * share[t.t])}%</text>` : ""}`;
  }
  box.innerHTML = g + (people ? '<g class="who"></g>' : "") + "</svg>";
}
const planLegend = (occ, n) => `<span><i style="background:var(--g1);border:1.5px solid var(--accent)"></i>Occupied (${occ})</span><span><i style="background:var(--panel);border:1.5px solid var(--muted)"></i>Empty (${n - occ})</span><b class="end" style="color:var(--text)">${occ} / ${n} tables</b>`;

tabs("lv-tabs", views($("lv-tabs").parentElement))("plan");
const camSel = v => { L.cam = v; $("stage").classList.toggle("single", v !== "all"); $$("#lv-tiles .tile").forEach((t, i) => t.classList.toggle("sel", String(i) === v)); $$("#lv-cams button").forEach(b => b.classList.toggle("on", b.dataset.c === v)); drawLive(); };
function idleTiles() {
  const c = L.clip; L.bitmap?.close?.(); L.bitmap = null;
  $("lv-tiles").innerHTML = c.cams.map((n, i) => `<div class="tile" data-i="${i}"><canvas></canvas><img src="api/preview?id=${c.id}&cam=${n}" alt=""><span class="tag">${cam(n)}<em hidden>● LIVE</em></span><button class="icon" aria-label="${cam(n)} full screen">${svg("full", 17)}</button></div>`).join("");
  $("lv-cams").innerHTML = `<button data-c="all">All</button>` + c.cams.map((n, i) => `<button data-c="${i}">${cam(n)}</button>`).join("");
  $$("#lv-cams button").forEach(b => b.onclick = () => camSel(b.dataset.c));
  $$("#lv-tiles .tile").forEach(t => { const flip = () => { const one = L.cam === t.dataset.i && isFull(); camSel(one ? "all" : t.dataset.i); if (!one) setFull(true); }; t.querySelector("button").onclick = flip; t.ondblclick = e => { if (!e.target.closest("button")) flip(); }; });
  camSel("all");
}
const isFull = () => $("stage").classList.contains("full");
function setFull(on) {
  const s = $("stage"); s.classList.toggle("full", on); (on ? s : document.body).append($("toasts")); $("lv-full").title = on ? "Exit full screen (F)" : "Full screen (F)";
  if (on && !document.fullscreenElement) s.requestFullscreen?.().catch(() => {}); if (!on && document.fullscreenElement) document.exitFullscreen().catch(() => {});
  requestAnimationFrame(drawLive);
}
$("lv-full").onclick = () => setFull(!isFull());
document.addEventListener("fullscreenchange", () => { if (!document.fullscreenElement && isFull()) setFull(false); });
document.addEventListener("keydown", e => { if (page !== "live" || e.ctrlKey || e.metaKey || e.altKey || /INPUT|SELECT/.test(e.target.tagName)) return; if (e.key === "Escape" && isFull()) setFull(false); if (e.key.toLowerCase() === "f" && !e.repeat) setFull(!isFull()); });

function setPhase(p, note = "") {
  L.phase = p; const busy = ["starting", "running", "paused", "saving"].includes(p), on = p === "running" || p === "paused";
  $("lv-venue").disabled = $("lv-clip").disabled = busy; $("lv-start").hidden = busy; $("lv-pause").hidden = $("lv-stop").hidden = !on;
  $("lv-pause").innerHTML = p === "paused" ? ic("tri") + "Continue Analysis" : ic("pause") + "Pause Analysis";
  $("lv-play").innerHTML = svg(p === "running" ? "pause" : "tri"); $("lv-play").disabled = p === "starting" || p === "saving";
  $("lv-text").textContent = {idle: "Ready to start", starting: "Starting…", running: "Live analysis is running", paused: "Paused", saving: note || "Saving the results…", done: "Analysis completed", error: "Analysis failed"}[p];
  $("navdot").classList.toggle("on", busy); $$("#lv-tiles em").forEach(e => e.hidden = p !== "running"); $("modal").hidden = p !== "starting" || page !== "live";
  const b = $("lv-banner"); b.hidden = !["done", "error"].includes(p); b.className = "banner" + (p === "error" ? " bad" : "");
  if (p === "done") b.innerHTML = note ? `<span>${note}</span>` : `${ic("check")}<span>The analysis is saved. All pages now show its results.</span><span class="grow"></span><button class="btn small" onclick="location.hash='overview'">Open Overview</button><button class="btn small" onclick="location.hash='recordings'">Watch Recording</button>`;
  if (p === "error") b.textContent = note || "The analysis stopped because of an error.";
  showStatus();
}
function modal(processed = 0, lag = 50) {
  if ($("md-cams").dataset.id !== L.clip.id) { $("md-cams").dataset.id = L.clip.id;
    $("md-cams").innerHTML = L.clip.cams.map(n => `<div class="tile"><img src="api/preview?id=${L.clip.id}&cam=${n}" alt=""><span class="tag">${cam(n)}</span></div>`).join(""); }
  const pct = processed ? 30 + 70 * Math.min(1, processed / lag) : 10;
  $("md-title").textContent = "Starting live analysis"; $("md-text").textContent = `${L.clip.venue_name} · ${L.clip.name}`;
  $("md-bar").style.width = pct + "%"; $("md-pct").textContent = Math.round(pct) + "%";
  $$("#md-steps li").forEach((li, i) => li.className = i < (processed ? 2 : 1) ? "ok" : i === (processed ? 2 : 1) ? "now" : "");
}
async function startLive() {
  L.state = null; L.alerts = []; L.toasted = 0; L.spots = null; idleTiles(); showAlerts();
  modal(); setPhase("starting");
  try { await json(`api/live/start?id=${encodeURIComponent(L.clip.id)}&ids=direct`); } catch (e) { return setPhase("error", "The analysis could not be started: " + e.message); }
  follow();
}
async function stopLive() { L.run++; setPhase("saving"); await fetch("api/live/stop"); finish(true); }
$("lv-start").onclick = startLive; $("lv-stop").onclick = $("md-cancel").onclick = stopLive;
$("lv-pause").onclick = async () => { const on = L.phase !== "paused"; await fetch("api/live/pause?on=" + (on ? 1 : 0)); setPhase(on ? "paused" : "running"); };
$("lv-play").onclick = () => ["running", "paused"].includes(L.phase) ? $("lv-pause").onclick() : startLive();
async function follow() {
  const run = ++L.run; let after = -1, misses = 0;
  while (run === L.run) {
    let s, img;
    try {
      const buf = await (await fetch("api/live/next?after=" + after)).arrayBuffer(), n = new DataView(buf).getUint32(0);
      s = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, n))); if (buf.byteLength > 4 + n) img = await createImageBitmap(new Blob([new Uint8Array(buf, 4 + n)], {type: "image/jpeg"})); misses = 0;
    } catch { if (++misses > 5) return run === L.run && setPhase("error", "The connection to the server was lost."); await new Promise(r => setTimeout(r, 1000)); continue; }
    if (run !== L.run) return;
    if (s.status === "idle") return setPhase("idle");
    if (s.status === "error") return setPhase("error", "The analysis stopped: " + (s.error || "").split("\n")[0]);
    after = s.version;
    if (!L.spots && (img || s.processed)) { const i = await json("api/live/info"); if (run !== L.run) return; L.spots = i.spots; }
    if (img) { L.bitmap?.close(); L.bitmap = img; L.state = s; if (L.phase === "starting") $$("#lv-tiles img").forEach(x => x.remove()); newAlerts(s.alerts); }
    const p = !L.state ? "starting" : s.paused ? "paused" : "running";
    if (p !== L.phase) setPhase(p);
    if (p === "starting") modal(s.processed, s.lag_frames);
    if (img) drawLive();
    if (s.status === "finished" || s.status === "stopped") return finish(s.status === "stopped");
  }
}
async function finish(stopped) {
  const run = ++L.run; setPhase("saving");
  for (let n = 0; run === L.run; n++) {
    const i = await json("api/live/info").catch(() => ({})), st = i.session?.status, f = i.final || {};
    if (st === "short") { L.state = null; idleTiles(); setPhase("done", "Stopped. The analysis was too short to save (at least 10 seconds are needed)."); break; }
    if (st === "error" || i.status === "error") { setPhase("error", "The results could not be saved: " + (i.session?.error || i.error || "").split("\n")[0]); break; }
    if (st === "ready" && (stopped || i.ids.method === "direct" || f.status === "done" || f.status === "error")) {
      sessions = await json("api/sessions"); if (run !== L.run) return;
      await pickSession(i.session.id, L.clip.venue); setPhase("done"); toast("Analysis saved", `${L.clip.venue_name} · ${L.clip.name}`); break;
    }
    if (n > 600 || (stopped && st === "none" && n > 90)) { setPhase("error", "The results could not be saved."); break; }
    if (st === "ready" && f.step) $("lv-text").textContent = f.step + "…";
    await new Promise(r => setTimeout(r, 1000));
  }
  drawLive();
}
function newAlerts(list) { const fresh = list.filter(a => a.id > (L.toasted || 0)); if (!fresh.length) return; L.alerts = [...L.alerts, ...fresh]; L.toasted = fresh.at(-1).id; if (L.state.t - fresh.at(-1).t < 3) fresh.filter(a => a.kind === "empty").forEach(a => toast(`Table ${tab(a.table)} is free`, `${fmt(a.t)} · ready for new customers`)); $("belldot").hidden = false; showAlerts(); }
function showAlerts() { $("bellpop").innerHTML = "<b>Table notifications</b>" + (L.alerts.length ? L.alerts.toReversed().map(a => `<div><span><i class="led ${a.kind === "empty" ? "off" : ""}"></i>${tab(a.table)} is ${a.kind === "empty" ? "free" : "occupied"}</span><span class="muted">${fmt(a.t)}</span></div>`).join("") : '<span class="muted">No notifications yet. Tables that fill up or become free during a live analysis are listed here.</span>'); }
$("bell").onclick = e => { e.stopPropagation(); $("bellpop").hidden = !$("bellpop").hidden; $("belldot").hidden = true; };
document.addEventListener("click", e => { if (!e.target.closest(".pop-wrap")) $("bellpop").hidden = true; });
function drawLive() {
  if (page !== "live" || !L.clip) return; const s = L.state, dash = "–";
  const occ = new Set((s?.tables || []).filter(t => t.full).map(t => t.id));
  if (s) showStatus();
  $("lv-kpis").innerHTML = kpi("table", "Occupied tables", s ? `${occ.size} / ${s.tables.length}` : dash, "", s && occ.size === s.tables.length ? "warn" : "") + kpi("seat", "Seated", s ? s.seated : dash) + kpi("users", "In queue", s ? s.queue : dash) + kpi("layers", "Groups", s ? s.tables.filter(t => t.count).length : dash) + kpi("live", "FPS (avg.)", s?.fps ?? dash);
  $("lv-clock").textContent = `${s ? fmt(s.t) : "--:--"} / ${fmt(L.clip.duration)}`;
  if (L.bitmap) $$("#lv-tiles canvas").forEach((c, i) => drawTile(c, L.bitmap, L.bitmap.width, L.bitmap.height, i, s.boxes, L.spots, occ));
  if (L.plan) { drawPlan($("lv-plan"), L.plan, occ); $("lv-legend").innerHTML = planLegend(occ.size, Object.keys(L.plan.tables).length); }
  const pp = (s?.people || []).filter(p => p.state !== "diger"); $("lv-np").textContent = pp.length;
  $("lv-people").innerHTML = pp.length ? `<table><tr><th>Person</th><th>Where</th><th class="r">Time</th></tr>${pp.map(p => `<tr><td><b>G${p.id}</b></td><td>${p.state === "kuyruk" ? '<span class="pill warn">In queue</span>' : "Table " + tab(p.table)}</td><td class="r">${fmt(p.elapsed)}</td></tr>`).join("")}</table>` : '<p class="muted">Nobody is seated or waiting right now.</p>';
  $("lv-tables").innerHTML = s ? `<tr><th>Table</th><th>People</th><th>Activity</th><th class="r">Occupied for</th></tr>` + s.tables.map(t => `<tr><td><i class="led ${t.full ? "" : "off"}"></i><b>${tab(t.id)}</b></td><td>${t.count || (t.full ? 0 : dash)}</td><td>${t.activity || dash}</td><td class="r">${t.full ? fmt(s.t - t.since) : "Empty"}</td></tr>`).join("") : '<tr><td class="muted" style="border:0">Start the analysis to see the tables.</td></tr>';
}

const xticks = T => { const st = [5, 10, 15, 30, 60, 120].find(s => T / s <= 7) || 300; return Array.from({length: Math.floor(T / st) + 1}, (_, i) => i * st); };
function frameOf(box, ymax, unit, h = 220) {
  const W = Math.max(280, box.clientWidth), m = {l: 42, r: 12, t: 10, b: 24}, X = t => m.l + (W - m.l - m.r) * t / D.duration, Y = v => m.t + (h - m.t - m.b) * (1 - v / ymax), n = Math.min(4, ymax);
  let g = `<svg viewBox="0 0 ${W} ${h}" height="${h}">`;
  for (let i = 0; i <= n; i++) { const v = ymax * i / n; g += `<line x1="${m.l}" x2="${W - m.r}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--grid)"/><text x="${m.l - 8}" y="${Y(v) + 4}" text-anchor="end" font-size="11.5">${Math.round(v)}${unit}</text>`; }
  for (const t of xticks(D.duration)) g += `<text x="${X(t)}" y="${h - 5}" text-anchor="middle" font-size="11.5">${fmt(t)}</text>`;
  return {W, h, m, X, Y, g};
}
function area(box, pts, ymax, unit, name) {
  const {W, h, m, X, Y, g} = frameOf(box, ymax, unit); let d = `M${X(pts[0][0])},${Y(pts[0][1])}`; pts.forEach(([t, v]) => d += `H${X(t).toFixed(1)}V${Y(v).toFixed(1)}`); d += `H${X(D.duration)}`;
  box.innerHTML = g + `<path d="${d}V${Y(0)}H${X(pts[0][0])}Z" fill="var(--g3)" opacity=".18"/><path d="${d}" fill="none" stroke="var(--accent)" stroke-width="2" stroke-linejoin="round"/><g visibility="hidden"><line y1="${m.t}" y2="${h - m.b}" stroke="var(--muted)" stroke-dasharray="3 3"/><circle r="5" fill="var(--accent)" stroke="var(--panel)" stroke-width="2"/></g><rect x="${m.l}" y="0" width="${W - m.l - m.r}" height="${h}" fill="transparent"/></svg>`;
  const s = box.firstChild, c = s.querySelector("g");
  s.onmousemove = v => { const r = s.getBoundingClientRect(), t = ((v.clientX - r.left) * W / r.width - m.l) / (W - m.l - m.r) * D.duration; if (t < 0) return; let p = pts[0]; for (const q of pts) if (q[0] <= t) p = q;
    c.setAttribute("visibility", "visible"); c.firstChild.setAttribute("x1", X(p[0])); c.firstChild.setAttribute("x2", X(p[0])); c.lastChild.setAttribute("cx", X(p[0])); c.lastChild.setAttribute("cy", Y(p[1])); showTip(v, `${fmt(p[0])} · ${name} <b>${Math.round(p[1])}${unit}</b>`); };
  s.onmouseleave = () => { hideTip(); c.setAttribute("visibility", "hidden"); };
}
const barPath = (x, y, w, h) => { const r = Math.min(4, w / 2, h); return `M${x},${y + h}V${y + r}q0,${-r} ${r},${-r}h${w - 2 * r}q${r},0 ${r},${r}V${y + h}z`; };
function timeline(box, rows) {
  const W = Math.max(320, box.clientWidth), l = 74, rh = 32, H = rows.length * rh + 24, X = t => l + (W - l - 8) * t / D.duration;
  let g = `<svg viewBox="0 0 ${W} ${H}" height="${H}">` + xticks(D.duration).map(t => `<line x1="${X(t)}" x2="${X(t)}" y1="18" y2="${H}" stroke="var(--grid)"/><text x="${X(t)}" y="11" text-anchor="middle" font-size="11">${fmt(t)}</text>`).join("");
  rows.forEach((r, i) => { const y = 24 + i * rh; g += `<text x="0" y="${y + 14}" font-size="12.5" font-weight="600">${r.name}</text><line x1="0" x2="${W}" y1="${y + 26}" y2="${y + 26}" stroke="var(--grid)"/>` + r.segs.map(([a, b, n, c]) => `<rect x="${X(a)}" y="${y}" width="${Math.max(3, X(b) - X(a))}" height="18" rx="4" fill="${c || r.color}" style="cursor:pointer" data-t="${a}" data-c="${r.cam ?? ""}" data-tip="${n || r.name}: <b>${fmt(a)} – ${fmt(b)}</b>"/>`).join(""); });
  box.innerHTML = g + "</svg>"; tips(box, " · click to watch"); $$("[data-t]", box).forEach(e => e.onclick = () => jump(+e.dataset.t));
}

const previous = () => sessions.find(s => s.venue === D.venue && s.started < D.started);
function delta(key, unit = "") { const p = previous(), a = D.kpi[key], b = p?.kpi[key]; if (a == null || b == null) return ""; const d = Math.round(a - b); return `<b>${d > 0 ? "↑ +" : d < 0 ? "↓ −" : "= "}${Math.abs(d)}${unit}</b> vs. previous session`; }
let allSessions = false;
function renderOverview() {
  const k = D.kpi, T = D.duration;
  $("ov-kpis").innerHTML = kpi("users", "Total people", k.unique_people, delta("unique_people") || (k.staff ? `+ ${k.staff} staff, not counted` : "Staff not counted")) + kpi("table", "Average occupancy", k.avg_occupancy + "%", delta("avg_occupancy", " pp") || `Peak ${k.peak_occupancy}%`) + kpi("clock", "Average waiting", k.avg_wait != null ? fmt(k.avg_wait) : "–", delta("avg_wait", " s") || (k.waiting_people ? `${count(k.waiting_people, "people")} waited` : "Nobody waited")) + kpi("cam", "Active cameras", `${D.cams.length} / ${D.cams.length}`, "All cameras working");
  area($("ov-occ"), D.timeline.map(x => [x.t, 100 * x.occ.length / Math.max(1, D.tables.length)]), 100, "%", "Occupancy");
  const st = T <= 90 ? 10 : T <= 180 ? 20 : 30, n = Math.max(1, Math.ceil(T / st - .2)), bins = Array.from({length: n}, () => [0, 0]), at = t => Math.min(n - 1, Math.floor(t / st));
  for (const p of D.people) if (!p.staff) { if (p.first > 1) bins[at(p.first)][0]++; if (p.last < T - 1) bins[at(p.last)][1]++; }
  const ymax = Math.max(4, ...bins.flat()), {X, Y, g} = frameOf($("ov-flow"), ymax, ""), bw = Math.min(26, (X(st) - X(0)) / 2 - 5);
  $("ov-flow").innerHTML = g + bins.map((b, i) => b.map((v, j) => { const c = (X(i * st) + X(Math.min(T, (i + 1) * st))) / 2; return v ? `<path d="${barPath(c + (j ? 1 : -bw - 1), Y(v), bw, Y(0) - Y(v))}" fill="var(--g${j ? 2 : 4})" data-tip="${fmt(i * st)} – ${fmt(Math.min(T, (i + 1) * st))}: <b>${v} ${j ? "left" : "arrived"}</b>"/>` : ""; }).join("")).join("") + "</svg>"
    + `<p class="muted small" style="margin:6px 0 0">${D.people.filter(p => !p.staff && p.first <= 1).length} people were already inside at the start.</p>`; tips($("ov-flow"));
  $("ov-cams").innerHTML = D.cameras.map(c => `<button class="camrow"><img src="${D.base + c.img}" alt=""><span><b>${cam(c.cam)}</b><br><i class="led"></i>Active</span><span>${count(c.people_seen, "people")}</span>${ic("next", 16)}</button>`).join("");
  $$("#ov-cams button").forEach(b => b.onclick = () => { location.hash = "recordings"; });
  const list = allSessions ? sessions : sessions.filter(s => s.venue === D.venue);
  $("ov-all").textContent = allSessions ? "This venue only" : "All sessions"; $("ov-all").onclick = () => { allSessions = !allSessions; renderOverview(); };
  $("ov-sessions").innerHTML = `<thead><tr><th>${allSessions ? "Venue and clip" : "Clip"}</th><th>Started</th><th>Ended</th><th>Duration</th><th>People</th><th>Avg. occupancy</th><th>Status</th></tr></thead><tbody>` + list.map(s => `<tr data-id="${s.id}" data-v="${s.venue}" class="${s.id === D.id ? "sel" : ""}"><td><b>${allSessions ? s.venue_name + " · " : ""}${s.clip_name}</b></td><td>${when(s.started)}</td><td>${when(s.ended)}</td><td>${fmt(s.duration)}</td><td>${s.kpi.unique_people}</td><td>${s.kpi.avg_occupancy}%</td><td><span class="pill ${s.complete ? "" : "warn"}">${s.complete ? "Completed" : "Stopped early"}</span></td></tr>`).join("") + "</tbody>";
  $$("#ov-sessions tr[data-id]").forEach(r => r.onclick = () => pickSession(r.dataset.id, r.dataset.v));
}

const video = $("video"); let recMode = "ai", recTab = "views", ticking = false;
const setRecTab = tabs("rc-tabs", t => { recTab = t; $$("#p-recordings > [data-v]").forEach(v => v.hidden = v.dataset.v !== t); $("rc-mode").hidden = t !== "views"; tick(); });
tabs("rc-mode", m => { recMode = m; tick(); });
const player = full => `<button class="pp" aria-label="Play or pause"></button><span class="tt"></span><input type="range" min="0" max="1000" value="0" aria-label="Position"><button class="rate" title="Playback speed">1×</button>${full ? `<button class="fs" aria-label="Full screen">${svg("full", 17)}</button>` : ""}`;
function mountRecordings() {
  $("rc-views").innerHTML = D.cameras.map((c, i) => `<div class="card"><h3>${ic("cam")}${cam(c.cam)}<span class="meta"><span>${svg("users", 16)}${count(c.people_seen, "people")}</span><span>${svg("clock", 16)}${fmt(D.duration)}</span></span></h3><div class="tile"><canvas data-i="${i}"></canvas><div class="player">${player(true)}</div></div></div>`).join("");
  $("rc-bar").innerHTML = player(false);
  $$("#p-recordings .player").forEach(p => {
    p.querySelector(".pp").onclick = () => video.paused ? video.play() : video.pause();
    p.querySelector("input").oninput = e => { video.currentTime = D.duration * e.target.value / 1000; };
    p.querySelector(".rate").onclick = () => { const r = [.5, 1, 2, 4]; video.playbackRate = r[(r.indexOf(video.playbackRate) + 1) % 4]; tick(); };
    const fs = p.querySelector(".fs"), t = p.parentElement; if (fs) { fs.onclick = () => document.fullscreenElement ? document.exitFullscreen() : t.requestFullscreen(); t.querySelector("canvas").onclick = () => p.querySelector(".pp").click(); }
  });
  video.src = D.base + "grid.mp4?v=" + Math.round(session.started); const d = D;
  json(D.base + "boxes.json").then(b => { if (D === d) { boxes = b; tick(); } });
}
new ResizeObserver(() => page === "recordings" && tick()).observe($("rc-views"));
document.addEventListener("fullscreenchange", () => setTimeout(tick, 60));
function indexAt(t) { const T = D.times; let lo = 0, hi = T.length - 1; while (lo < hi) { const m = (lo + hi + 1) >> 1; T[m] <= t + .02 ? lo = m : hi = m - 1; } return lo; }
function tick() {
  if (!D || page !== "recordings") return;
  const t = Math.min(video.currentTime || 0, D.duration), i = indexAt(t), fr = D.timeline[i], occ = new Set(fr.occ);
  if (recTab === "views" && video.videoWidth) $$("#rc-views canvas").forEach(c => drawTile(c, video, video.videoWidth, video.videoHeight, +c.dataset.i, recMode === "ai" ? boxes?.[i] || [] : null, D.spots, occ, true));
  if (recTab === "summary") { $("rc-now").textContent = fmt(t); const k = fr.occ.join(); if ($("rc-plan")._k !== D.id + k) { $("rc-plan")._k = D.id + k; drawPlan($("rc-plan"), D.plan, occ, null, true); $("rc-legend").innerHTML = planLegend(occ.size, D.tables.length); }
    const who = $("rc-plan").querySelector(".who"); if (who) { D.staffIds ||= new Set(D.people.filter(p => p.staff).map(p => p.id)); D.twins ||= staffTwins(D); drawPeople(who, t, i); } }
  $$("#p-recordings .player").forEach(p => { const st = String(video.paused), b = p.querySelector(".pp"); if (b.dataset.s !== st) { b.dataset.s = st; b.innerHTML = svg(video.paused ? "tri" : "pause", 18); } p.querySelector(".tt").textContent = `${fmt(t)} / ${fmt(D.duration)}`; p.querySelector("input").value = 1000 * t / D.duration; p.querySelector(".rate").textContent = video.playbackRate + "×"; });
}
function loop() { tick(); if (!video.paused && page === "recordings") requestAnimationFrame(loop); else ticking = false; }
video.addEventListener("play", () => { if (!ticking) { ticking = true; loop(); } });
["pause", "seeked", "loadeddata"].forEach(e => video.addEventListener(e, () => requestAnimationFrame(tick)));
function jump(t) { hideTip(); setRecTab("views"); location.hash = "recordings"; video.pause(); video.currentTime = t; }
function events() {
  const T = D.duration, out = [], add = (t, type, who, text) => out.push({t, type, who, text});
  for (const p of D.people) if (!p.staff) { if (p.first > 1) add(p.first, "Arrived", "G" + p.id, "First seen on " + path(p).slice(0, 1).map(cam)); if (p.last < T - 1) add(p.last, "Left", "G" + p.id, "Last seen after " + dur(p.visible)); }
  D.sittings.forEach(s => add(s.baslangic_sn, "Sat down", "G" + s.global_id, `Table ${tab(s.masa)} for ${dur(s.sure_sn)}`)); D.waits.forEach(w => add(w.baslangic_sn, "Joined the queue", "G" + w.global_id, "Waited " + dur(w.sure_sn)));
  D.periods.forEach(p => { if (p.baslangic_sn > 1) add(p.baslangic_sn, p.durum === "dolu" ? "Table occupied" : "Table free", tab(p.masa), `For ${dur(p.sure_sn)}`); });
  return out.sort((a, b) => a.t - b.t);
}
function renderRecordings() {
  setRecTab(recTab); $$("#rc-mode button").forEach(b => b.classList.toggle("on", b.dataset.m === recMode)); 
  $("rc-tables").innerHTML = `<tr><th>Table</th><th class="r">Occupied</th><th class="r">People</th><th class="r">Avg. sitting</th><th>Main activity</th></tr>` + D.tables.map(t => { const a = Object.entries(t.activity).sort((x, y) => y[1] - x[1])[0]; return `<tr><td><b>${tab(t.id)}</b></td><td class="r">${Math.round(100 * t.occ_ratio)}%</td><td class="r">${t.unique}</td><td class="r">${t.avg_sit != null ? fmt(t.avg_sit) : "–"}</td><td>${a ? a[0] : "–"}</td></tr>`; }).join("");
  $("rc-cams").innerHTML = `<tr><th>Camera</th><th class="r">People seen</th><th class="r">Average at once</th><th class="r">Most at once</th></tr>` + D.cameras.map(c => `<tr><td><b>${cam(c.cam)}</b></td><td class="r">${c.people_seen}</td><td class="r">${c.avg_people.toFixed(1)}</td><td class="r">${c.max_people}</td></tr>`).join("");
  const ev = events(), f = $("rc-filter"), old = f.value, types = [...new Set(ev.map(e => e.type))];
  f.innerHTML = options([["", "All detections"], ...types.map(t => [t, t])], types.includes(old) ? old : "");
  const draw = () => { $("rc-events").innerHTML = `<thead><tr><th>Time</th><th>Detection</th><th>Who / where</th><th>Details</th></tr></thead><tbody>` + (ev.filter(e => !f.value || e.type === f.value).map(e => `<tr data-t="${e.t}"><td>${fmt(e.t)}</td><td>${e.type}</td><td><b>${e.who}</b></td><td class="muted">${e.text}</td></tr>`).join("") || '<tr><td colspan="4" class="muted">Nothing was detected.</td></tr>') + "</tbody>"; $$("#rc-events [data-t]").forEach(r => r.onclick = () => jump(+r.dataset.t)); };
  f.onchange = draw; draw(); tick();
}

let person = null, pageNo = 0, sort = ["id", 1]; const PER = 9;
const path = p => Object.entries(p.cams).filter(([, s]) => s.length).sort((a, b) => a[1][0][0] - b[1][0][0]).map(([c]) => +c);
const face = p => p.thumbs.length ? `<img class="face" src="${D.base + p.thumbs[0].src}" alt="">` : '<span class="face"></span>';
$("pp-search").oninput = $("pp-filter").onchange = () => { pageNo = 0; peopleTable(); };
function renderPeople() {
  const g = D.people.filter(p => !p.staff), vis = g.map(p => p.visible);
  $("pp-kpis").innerHTML = kpi("users", "Detected people", g.length, delta("unique_people") || (D.kpi.staff ? `+ ${D.kpi.staff} staff` : "")) + kpi("cam", "Avg. cameras per person", D.kpi.avg_cameras, `${D.kpi.cross_camera} seen by 2+ cameras`) + kpi("clock", "Avg. visible time", fmt(D.kpi.avg_visible)) + kpi("layers", "Longest visible time", fmt(Math.max(0, ...vis)));
  if (!D.people.some(p => p.id === person)) { person = (g[0] || D.people[0])?.id; pageNo = 0; } peopleTable(); showPerson();
}
function peopleTable() {
  const q = $("pp-search").value.trim().replace(/^[#g]+/i, ""), f = $("pp-filter").value, key = {id: p => p.id, first: p => p.first, last: p => p.last, visible: p => p.visible}[sort[0]];
  const rows = D.people.filter(p => (!q || String(p.id).startsWith(q)) && (f === "all" || (f === "staff" ? p.staff : !p.staff && (f !== "multi" || path(p).length > 1)))).sort((a, b) => sort[1] * (key(a) - key(b)));
  const n = Math.max(1, Math.ceil(rows.length / PER)); pageNo = Math.min(pageNo, n - 1);
  const th = (k, t) => `<th data-s="${k}">${t} ${sort[0] === k ? (sort[1] > 0 ? "↑" : "↓") : "↕"}</th>`;
  $("pp-table").innerHTML = `<thead><tr>${th("id", "Global ID")}${th("first", "First seen")}${th("last", "Last seen")}<th>Camera path</th>${th("visible", "Visible")}<th></th></tr></thead><tbody>` + (rows.slice(pageNo * PER, (pageNo + 1) * PER).map(p => `<tr data-id="${p.id}" class="${p.id === person ? "sel" : ""}"><td style="white-space:nowrap">${face(p)}<b>G${p.id}</b>${p.staff ? ' <span class="pill gray">Staff</span>' : ""}</td><td>${fmt(p.first)}</td><td>${fmt(p.last)}</td><td>${path(p).map(pad).join(" → ")}</td><td>${fmt(p.visible)}</td><td><i class="led ${p.last < D.duration - 1 ? "off" : ""}" title="${p.last < D.duration - 1 ? "Left before the end" : "Still inside at the end"}"></i></td></tr>`).join("") || '<tr><td colspan="6" class="muted">No matching person.</td></tr>') + "</tbody>";
  $$("#pp-table [data-id]").forEach(r => r.onclick = () => { person = +r.dataset.id; peopleTable(); showPerson(); });
  $$("#pp-table [data-s]").forEach(h => h.onclick = () => { sort = [h.dataset.s, sort[0] === h.dataset.s ? -sort[1] : 1]; peopleTable(); });
  $("pp-pager").innerHTML = `<span>Total ${count(rows.length, "people")}</span><button aria-label="Previous page" ${pageNo ? "" : "disabled"} data-p="${pageNo - 1}">‹</button>` + Array.from({length: n}, (_, i) => `<button class="${i === pageNo ? "on" : ""}" data-p="${i}">${i + 1}</button>`).join("") + `<button aria-label="Next page" ${pageNo < n - 1 ? "" : "disabled"} data-p="${pageNo + 1}">›</button>`;
  $$("#pp-pager button").forEach(b => b.onclick = () => { pageNo = +b.dataset.p; peopleTable(); });
}
function showPerson() {
  const p = D.people.find(x => x.id === person), box = $("pp-detail"); if (!p) { box.innerHTML = '<p class="muted">No person was detected in this session.</p>'; return; }
  const way = path(p), g = D.groups.filter(g => g.people.includes(p.id)).sort((a, b) => b.end - b.start - a.end + a.start)[0];
  box.innerHTML = `<div class="who">${p.thumbs.length ? `<img src="${D.base + p.thumbs[0].src}" alt="">` : ""}<div><h2>Person G${p.id}<span class="pill ${p.staff ? "gray" : ""}">${p.staff ? "Staff" : "Global ID"}</span></h2><p class="muted" style="margin:6px 0 0">${fmt(p.first)} – ${fmt(p.last)} · visible for <b>${fmt(p.visible)}</b></p></div></div>
    <div class="mini"><div><span>Cameras seen</span><b>${way.length} of ${D.cams.length}</b></div><div><span>Camera path</span><b>${way.map(pad).join(" → ")}</b></div><div><span>Group</span><b>${g ? `${tab(g.table)} (${count(g.size, "people")})` : "–"}</b></div></div>
    <h3>Camera Timeline</h3><div class="chart" id="pp-line" style="margin-bottom:18px"></div><h3>Camera Images</h3><div class="shots">${p.thumbs.map(t => `<button data-t="${t.t}" title="Watch this moment"><img src="${D.base + t.src}" alt=""><span class="tag">${cam(t.cam)} ${fmt(t.t)}</span></button>`).join("")}</div>`;
  const rows = D.cams.map(c => ({name: cam(c), segs: p.cams[c] || [], color: "var(--g3)"}));
  if (p.seated.length) rows.push({name: "Seated", segs: p.seated.map(s => [s[1], s[2], "Table " + tab(s[0])]), color: "var(--g4)"}); if (p.queue.length) rows.push({name: "In queue", segs: p.queue, color: "var(--queue)"});
  timeline($("pp-line"), rows); $$(".shots button", box).forEach(b => b.onclick = () => jump(+b.dataset.t));
}

function renderAnalytics() {
  const k = D.kpi, G = D.groups, used = D.tables.filter(t => t.occ_ratio > 0).length;
  $("an-kpis").innerHTML = kpi("users", "Total people", k.unique_people, delta("unique_people")) + kpi("table", "Table occupancy rate", k.avg_occupancy + "%", delta("avg_occupancy", " pp")) + kpi("users", "Detected groups", G.length) + kpi("clock", "Average queue time", k.avg_wait != null ? fmt(k.avg_wait) : "–", delta("avg_wait", " s"));
  $("an-nt").textContent = count(D.tables.length, "tables"); drawPlan($("an-plan"), D.plan, new Set(D.tables.filter(t => t.occ_ratio > 0).map(t => t.id)), Object.fromEntries(D.tables.map(t => [t.id, t.occ_ratio])));
  $("an-tables").innerHTML = `<tr><td><i class="led"></i>Used</td><td class="r">${used}</td></tr><tr><td><i class="led off"></i>Never used</td><td class="r">${D.tables.length - used}</td></tr><tr><td>Occupancy rate</td><td class="r"><b>${k.avg_occupancy}%</b></td></tr><tr><td>Peak</td><td class="r">${k.tables_used_peak.join(" / ")}</td></tr>`;
  area($("an-queue"), D.timeline.map(x => [x.t, x.queue]), Math.max(4, ...D.timeline.map(x => x.queue)), "", "In queue");
  const W = D.waits.map(w => w.sure_sn), bins = [[0, 15, "< 15 s"], [15, 30, "15 – 30 s"], [30, 60, "30 – 60 s"], [60, 120, "1 – 2 min"], [120, 1e9, "> 2 min"]].map(([a, b, n]) => [n, W.filter(v => v >= a && v < b).length]), top = Math.max(1, ...bins.map(b => b[1]));
  $("an-dist").innerHTML = W.length ? bins.map(([n, v]) => `<tr><td style="white-space:nowrap">${n}</td><td style="width:60%">${v ? `<div class="meter" style="width:${100 * v / top}%"></div>` : ""}</td><td class="r">${v}</td></tr>`).join("") : '<tr><td class="muted" style="border:0">Nobody waited in this session.</td></tr>';
  const kinds = [["Single (1 person)", g => g.size === 1, 2], ["Pair (2 people)", g => g.size === 2, 3], ["Group (3+ people)", g => g.size > 2, 4]].map(([n, f, c]) => ({n, v: G.filter(f).length, c})), N = G.length, C = 2 * Math.PI * 70; let o = 0;
  $("an-donut").innerHTML = `<svg viewBox="0 0 190 190"><circle cx="95" cy="95" r="70" fill="none" stroke="var(--grid)" stroke-width="30"/>` + kinds.map(x => { const l = N ? C * x.v / N : 0, e = l ? `<circle cx="95" cy="95" r="70" fill="none" stroke="var(--g${x.c})" stroke-width="30" stroke-dasharray="${Math.max(1, l - (x.v < N ? 2 : 0))} ${C}" stroke-dashoffset="${-o}" transform="rotate(-90 95 95)" data-tip="${x.n}: <b>${x.v}</b>"/>` : ""; o += l; return e; }).join("") + `<text x="95" y="95" text-anchor="middle" font-size="26" font-weight="700" style="fill:var(--text)">${N}</text><text x="95" y="114" text-anchor="middle" font-size="13">${N === 1 ? "group" : "groups"}</text></svg>`; tips($("an-donut"));
  $("an-sizes").innerHTML = kinds.map(x => `<tr><td><i class="led" style="background:var(--g${x.c})"></i>${x.n}</td><td class="r">${N ? Math.round(100 * x.v / N) : 0}%</td><td class="r">${x.v}</td></tr>`).join("");
  const cls = ["Working", "Eating", "Fighting", "Other"], act = D.tables.filter(t => Object.keys(t.activity).length), aw = Math.max(300, $("an-act").clientWidth), tot = t => cls.reduce((a, c) => a + (t.activity[c] || 0), 0), mx = Math.max(1, ...act.map(tot));
  $("an-act").innerHTML = act.length ? `<svg viewBox="0 0 ${aw} ${act.length * 28}" height="${act.length * 28}">` + act.map((t, i) => { let x = 40; const y = i * 28 + 4; return `<text x="0" y="${y + 14}" font-size="12.5" font-weight="700">${tab(t.id)}</text>` + cls.map(c => { const v = t.activity[c] || 0, w = (aw - 130) * v / mx; if (!v) return ""; const r = `<rect x="${x}" y="${y}" width="${Math.max(1.5, w - 2)}" height="18" rx="3" fill="var(--${c})" data-tip="${tab(t.id)} · ${c}: <b>${dur(v)}</b>"/>` + (w > 60 ? `<text x="${x + 7}" y="${y + 13}" font-size="11.5" style="fill:#fff;pointer-events:none">${c}</text>` : ""); x += w; return r; }).join("") + `<text x="${x + 6}" y="${y + 13}" font-size="11.5">${dur(tot(t))}</text>`; }).join("") + "</svg>" : '<p class="muted">No activity was recognised at the tables.</p>'; tips($("an-act"));
  $("an-legend").innerHTML = act.length ? cls.filter(c => act.some(t => t.activity[c])).map(c => `<span><i style="background:var(--${c})"></i>${c}</span>`).join("") : "";
  const busy = D.timeline.reduce((a, b) => b.people > a.people ? b : a), best = kinds.reduce((a, b) => b.v > a.v ? b : a);
  $("an-finds").innerHTML = [["bars", "Busiest moment", fmt(busy.t), count(busy.people, "people") + " inside"], ["clock", "Average queue time", k.avg_wait != null ? fmt(k.avg_wait) : "–", k.waiting_people ? `${count(k.waiting_people, "people")} waited` : "Nobody waited"], ["users", "Most common group", N ? best.n.split(" (")[0] : "–", N ? `${Math.round(100 * best.v / N)}% (${best.v} of ${N})` : "No groups"], ["seat", "Average sitting time", k.avg_sit != null ? fmt(k.avg_sit) : "–", "within this session"]].map(([i, a, b, c]) => `<div>${ic(i, 26)}<span>${a}</span><strong>${b}</strong><span>${c}</span></div>`).join("");
  renderTableTimeline(); renderHeat(); renderCompare();
}

const TABLE_COLORS = {Empty: "var(--grid)", Occupied: "var(--else)", Working: "var(--Working)", Eating: "var(--Eating)", Fighting: "var(--Fighting)", Queueing: "var(--Queueing)", Other: "var(--Other)"};
const mean = v => v.length ? v.reduce((a, b) => a + b, 0) / v.length : null;
function tableRuns(d, id) {
  const runs = []; let last = null, seen = -9;
  d.timeline.forEach((x, i) => {
    const on = x.occ.includes(id), now = x.act[id]?.[0], end = d.timeline[i + 1]?.t ?? d.duration;
    if (!on) last = null; else if (now) { last = now; seen = x.t; }
    const kind = !on ? "Empty" : last && x.t - seen <= 3 ? last : "Occupied", run = runs.at(-1);
    if (run && run[2] === kind) run[1] = end; else runs.push([x.t, end, kind]);
  });
  return runs;
}
function tableUse(d, id) {
  const own = d.periods.filter(p => p.masa === id).sort((a, b) => a.baslangic_sn - b.baslangic_sn), full = own.filter(p => p.durum === "dolu"), free = own.filter(p => p.durum !== "dolu");
  return {free: own.length ? free.reduce((a, p) => a + p.sure_sn, 0) : d.duration, longest: own.length ? Math.max(0, ...free.map(p => p.sure_sn)) : d.duration, starts: full.map(p => p.baslangic_sn), refills: free.filter(p => !p.kesik && p.baslangic_sn > 1).map(p => p.sure_sn)};
}
function renderTableTimeline() {
  const rows = D.tables.map(t => ({id: t.id, runs: tableRuns(D, t.id)})), used = Object.keys(TABLE_COLORS).filter(k => rows.some(r => r.runs.some(s => s[2] === k)));
  timeline($("an-timeline"), rows.map(r => ({name: tab(r.id), segs: r.runs.map(([a, b, k]) => [a, b, `${tab(r.id)} · ${k} for ${dur(b - a)}`, TABLE_COLORS[k]])})));
  $("an-tl-legend").innerHTML = used.map(k => `<span><i style="background:${TABLE_COLORS[k]}"></i>${k === "Occupied" ? "Occupied, activity unknown" : k}</span>`).join("");
  $("an-source").textContent = D.table_source ? `Table model: ${D.table_source.found} of ${D.table_source.total} outlines` : "Hand-drawn tables";
  $("an-free").innerHTML = `<thead><tr><th>Table</th><th class="r">Free for</th><th class="r">Share</th><th class="r">Longest free</th><th>Became occupied at</th><th class="r">Free before refill</th></tr></thead><tbody>` + D.tables.map(t => { const u = tableUse(D, t.id), again = mean(u.refills);
    return `<tr><td><b>${tab(t.id)}</b></td><td class="r">${dur(u.free)}</td><td class="r">${Math.round(100 * Math.min(1, u.free / D.duration))}%</td><td class="r">${dur(u.longest)}</td><td>${u.starts.length ? `<div class="times">${u.starts.map(s => `<button class="btn" data-t="${s}" title="Watch this moment">${s <= 1 ? "From the start" : fmt(s)}</button>`).join("")}</div>` : '<span class="muted">Never</span>'}</td><td class="r">${again == null ? "–" : dur(again)}</td></tr>`; }).join("") + "</tbody>";
  $$("#an-free [data-t]").forEach(b => b.onclick = () => jump(+b.dataset.t));
}

let heatMode = "all";
tabs("an-heat-mode", m => { heatMode = m; if (D) renderHeat(); });
function smoothHeat(src, nx, ny, sigma) {
  const R = Math.ceil(3 * sigma), k = Array.from({length: 2 * R + 1}, (_, i) => Math.exp(-((i - R) ** 2) / (2 * sigma ** 2))), sum = k.reduce((a, b) => a + b, 0);
  const pass = (from, dx, dy) => { const out = new Float32Array(from.length);
    for (let y = 0; y < ny; y++) for (let x = 0; x < nx; x++) { const v = from[y * nx + x]; if (v) for (let i = -R; i <= R; i++) { const a = x + i * dx, b = y + i * dy; if (a >= 0 && a < nx && b >= 0 && b < ny) out[b * nx + a] += v * k[i + R] / sum; } }
    return out; };
  return pass(pass(src, 1, 0), 0, 1);
}
function renderHeat() {
  const box = $("an-heat"), legend = $("an-heat-legend"); drawPlan(box, D.plan, new Set()); legend.innerHTML = ""; if (!D.plan) return;
  const [x0, y0, x1, y1] = D.plan.layout.box, C = 5, W = 440, H = (y1 - y0) * W / (x1 - x0), nx = Math.ceil(W / C), ny = Math.ceil(H / C), cells = new Float32Array(nx * ny), tracks = planPoints();
  D.staffIds ||= new Set(D.people.filter(p => p.staff).map(p => p.id));
  D.timeline.forEach((fr, i) => {
    const step = Math.min(1, Math.max(0, (D.times[i + 1] ?? D.duration) - D.times[i]));
    for (const [id, , , kind] of fr.pos) {
      if (D.staffIds.has(id) || (heatMode === "moving" && kind === "masa")) continue;
      const p = tracks[i].get(id), x = Math.floor(p[0] / C), y = Math.floor(p[1] / C);
      if (x >= 0 && x < nx && y >= 0 && y < ny) cells[y * nx + x] += step;
    }
  });
  const heat = smoothHeat(cells, nx, ny, 2.6), top = heat.reduce((a, b) => Math.max(a, b), 0);
  if (!top) { legend.innerHTML = "<span>Nobody to show in this view.</span>"; return; }
  const cv = document.createElement("canvas"); cv.width = nx; cv.height = ny; const g = cv.getContext("2d"), img = g.createImageData(nx, ny);
  heat.forEach((h, i) => { const v = Math.sqrt(h / top); if (v < .08) return; img.data.set([255 - 55 * v, 196 - 166 * v, 30 * v, 180 * v], 4 * i); });
  g.putImageData(img, 0, 0);
  box.firstElementChild.insertAdjacentHTML("beforeend", `<image href="${cv.toDataURL()}" x="0" y="0" width="${nx * C}" height="${ny * C}" preserveAspectRatio="none" pointer-events="none"/>`);
  legend.innerHTML = `<span>Less time</span><span class="ramp"></span><span>More time</span><span class="end">Staff not included</span>`;
}

let other = null, otherId = null;
$("cmp-other").onchange = e => { otherId = e.target.value; renderCompare(); };
const mainActivity = d => { const sum = {}; d.tables.forEach(t => Object.entries(t.activity).forEach(([k, v]) => sum[k] = (sum[k] || 0) + v)); return Object.entries(sum).sort((a, b) => b[1] - a[1])[0]?.[0] ?? null; };
const COMPARE = [["Duration", d => d.duration, dur], ["Total people", d => d.kpi.unique_people, v => Math.round(v)], ["People inside on average", d => mean(d.timeline.map(x => x.people)), v => v.toFixed(1)],
  ["Average occupancy", d => d.kpi.avg_occupancy, v => Math.round(v) + "%"], ["Peak occupancy", d => d.kpi.peak_occupancy, v => Math.round(v) + "%"], ["Free before refill", d => mean(d.tables.flatMap(t => tableUse(d, t.id).refills)), dur],
  ["Average sitting time", d => d.kpi.avg_sit, dur], ["Average queue time", d => d.kpi.avg_wait, dur], ["People who waited", d => d.kpi.waiting_people, v => Math.round(v)],
  ["Detected groups", d => d.groups.length, v => Math.round(v)], ["Average group size", d => mean(d.groups.map(g => g.size)), v => v.toFixed(1)], ["Main table activity", mainActivity, null]];
function renderCompare() {
  const list = sessions.filter(s => s.id !== D.id).sort((a, b) => (b.venue === D.venue) - (a.venue === D.venue) || b.started - a.started), pick = $("cmp-other"), table = $("cmp-table"), bars = $("cmp-tables");
  pick.hidden = !list.length; bars.innerHTML = "";
  if (!list.length) { table.innerHTML = '<tr><td class="muted" style="border:0">Analyse another clip to compare it with this session.</td></tr>'; return; }
  if (!list.some(s => s.id === otherId)) otherId = list[0].id;
  pick.innerHTML = options(list.map(s => [s.id, `${s.venue === D.venue ? "" : s.venue_name + " · "}${sessionName(s)}`]), otherId);
  if (other?.id !== otherId) {
    const want = otherId, shown = D; table.innerHTML = '<tr><td class="muted" style="border:0">Loading…</td></tr>';
    json(list.find(s => s.id === want).base + "data.json").then(d => { other = d; if (D === shown && otherId === want) renderCompare(); }).catch(() => { if (D === shown && otherId === want) table.innerHTML = '<tr><td class="muted" style="border:0">This session could not be loaded.</td></tr>'; });
    return;
  }
  const key = c => `<i class="led" style="background:var(--${c})"></i>`, show = (v, f) => v == null ? "–" : f ? f(v) : v;
  table.innerHTML = `<thead><tr><th></th><th class="r">${key("g4")}This session</th><th class="r">${key("Working")}${other.clip_name}</th><th class="r">Difference</th></tr></thead><tbody>` + COMPARE.map(([name, get, f]) => { const a = get(D), b = get(other), gap = f && a != null && b != null ? a - b : null, size = gap == null ? "" : String(f(Math.abs(gap)));
    return `<tr><td class="muted">${name}</td><td class="r"><b>${show(a, f)}</b></td><td class="r">${show(b, f)}</td><td class="r">${gap == null ? "–" : size === String(f(0)) ? "=" : (gap > 0 ? "+" : "−") + size}</td></tr>`; }).join("") + "</tbody>";
  if (other.venue !== D.venue) return;
  const ratio = (d, id) => d.tables.find(t => t.id === id)?.occ_ratio, ids = [...new Set([...D.tables, ...other.tables].map(t => t.id))].sort((a, b) => a - b);
  const bar = (v, c) => v == null ? '<div class="muted">not in this session</div>' : `<div><span class="meter" style="width:${80 * Math.min(1, v)}%;background:var(--${c})"></span>${Math.round(100 * v)}%</div>`;
  bars.innerHTML = `<p class="cap" style="margin-top:18px">Occupancy of each table</p><table>` + ids.map(id => `<tr><td style="width:52px"><b>${tab(id)}</b></td><td><div class="pair">${bar(ratio(D, id), "g4")}${bar(ratio(other, id), "Working")}</div></td></tr>`).join("") + "</table>";
}

let params = null;
async function renderSettings() {
  params ||= await json("api/settings");
  $("st-params").innerHTML = params.map(([t, rows]) => `<div class="card"><h3>${t}</h3><table>${rows.map(([a, b]) => `<tr><td class="muted">${a}</td><td class="r"><b>${b}</b></td></tr>`).join("")}</table></div>`).join("");
}

(async () => {
  setTheme(document.documentElement.dataset.theme); showAlerts();
  let live; [clips, sessions, live] = await Promise.all([json("api/clips"), json("api/sessions"), json("api/live/info")]);
  if (!clips.length) { showStatus(); $("lv-start").disabled = true; const b = $("lv-banner"); b.hidden = false; b.className = "banner bad"; b.textContent = "No clips found. Copy the clip folders into cafe/dashboard/clips and restart the dashboard."; return; }
  const busy = ["starting", "running"].includes(live.status), first = busy ? live.clip : (sessions[0]?.clip_id && clips.some(c => c.id === sessions[0].clip_id) ? sessions[0].clip_id : clips[0].id);
  pickClip(first); route();
  if (busy) { modal(); setPhase("starting"); follow(); }
})();
