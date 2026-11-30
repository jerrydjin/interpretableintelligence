// ii lab: pick a block and some neurons, switch them off or turn them up, and see how far the
// answer moves beside random neurons. The server (ii lab) runs the model; this page only draws.

const $ = (id) => document.getElementById(id);
const api = async (path, body, type = "application/json") => {
  const res = await fetch(`/lab/v1/${path}`, body === undefined ? {} : {
    method: "POST", headers: { "content-type": type }, body: type === "application/json" ? JSON.stringify(body) : body,
  });
  const out = await res.json();
  if (!res.ok) throw new Error(out?.error?.message || res.statusText);
  return out;
};

const ui = {
  info: null, imageId: null, before: [], square: null, credit: "",
  block: 1, tiles: [], picked: [], verb: "off", value: 4, result: null, hover: null, run: 0, timer: 0,
};

// ------------------------------------------------------------------ boot

async function boot() {
  ui.info = await api("model");
  const name = ui.info.model.split("/").pop();
  $("model").textContent = name;
  $("model").title = ui.info.model;
  document.title = `${name} · lab`;
  ui.block = Math.ceil(ui.info.blocks.length / 2);
  buildBlocks();
  wireVerbs();
  wireDrop();
  const samples = await fetch("/static/lab/samples/samples.json").then((r) => r.json()).catch(() => []);
  buildThumbs(samples);
  if (samples.length) await pickSample(samples[0]);
}

function buildThumbs(samples) {
  const box = $("thumbs");
  box.replaceChildren(...samples.map((s) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "thumb";
    b.style.backgroundImage = `url(/static/lab/samples/${s.file})`;
    b.setAttribute("aria-label", "Example picture");
    b.onclick = () => pickSample(s);
    b.dataset.file = s.file;
    return b;
  }));
}

async function pickSample(s) {
  for (const t of $("thumbs").children) t.setAttribute("aria-pressed", String(t.dataset.file === s.file));
  const img = new Image();
  img.src = `/static/lab/samples/${s.file}`;
  await img.decode();
  ui.credit = s.credit ? { text: s.credit, url: s.url } : null;
  await usePicture(img);
}

// ------------------------------------------------------------------ picture

async function usePicture(img) {
  const side = Math.min(img.naturalWidth || img.width, img.naturalHeight || img.height);
  const sx = ((img.naturalWidth || img.width) - side) / 2;
  const sy = ((img.naturalHeight || img.height) - side) / 2;
  const square = document.createElement("canvas");
  square.width = square.height = 448;
  square.getContext("2d").drawImage(img, sx, sy, side, side, 0, 0, 448, 448);
  ui.square = square;
  drawPhoto();
  const credit = $("credit");
  credit.replaceChildren();
  if (ui.credit) {
    const a = Object.assign(document.createElement("a"), { href: ui.credit.url, textContent: ui.credit.text, target: "_blank", rel: "noopener" });
    credit.append(a);
  }

  const s = ui.info.image_size;
  const small = document.createElement("canvas");
  small.width = small.height = s;
  const ctx = small.getContext("2d", { willReadFrequently: true });
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(img, sx, sy, side, side, 0, 0, s, s);
  const rgba = ctx.getImageData(0, 0, s, s).data;
  const rgb = new Uint8Array(s * s * 3);
  for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) { rgb[j] = rgba[i]; rgb[j + 1] = rgba[i + 1]; rgb[j + 2] = rgba[i + 2]; }

  await busy(async () => {
    const read = await api("read", rgb, "application/octet-stream");
    ui.imageId = read.image_id;
    ui.before = read.answer;
    ui.result = null;
    await loadBlock();
    if (!ui.started) {
      ui.started = true; // open on a result: the neuron that picks out the most of the first picture, switched off
      const first = ui.tiles.find((t) => t.top);
      if (first) { ui.picked = [first.id]; renderTiles(); }
    }
  });
  schedule(0);
}

function drawPhoto() {
  const c = $("photo");
  const px = Math.round(c.clientWidth * devicePixelRatio) || 448;
  c.width = c.height = px;
  c.getContext("2d").drawImage(ui.square, 0, 0, px, px);
  drawHeat();
}

// One look for "where it fires": the rest of the picture dims, the firing patches glow ember.
function paintMap(ctx, size, grid, values) {
  if (!grid || !values) return;
  const g = document.createElement("canvas");
  g.width = grid.w; g.height = grid.h;
  const gx = g.getContext("2d");
  const img = gx.createImageData(grid.w, grid.h);
  values.forEach((v, i) => {
    img.data[i * 4] = 20; img.data[i * 4 + 1] = 20; img.data[i * 4 + 2] = 19;
    img.data[i * 4 + 3] = Math.round(255 * 0.62 * (1 - v));
  });
  gx.putImageData(img, 0, 0);
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(g, 0, 0, size, size);
  const glow = gx.createImageData(grid.w, grid.h);
  values.forEach((v, i) => {
    glow.data[i * 4] = 232; glow.data[i * 4 + 1] = 88; glow.data[i * 4 + 2] = 42;
    glow.data[i * 4 + 3] = Math.round(255 * 0.5 * v ** 2);
  });
  gx.putImageData(glow, 0, 0);
  ctx.drawImage(g, 0, 0, size, size);
}

function drawHeat() {
  const c = $("heat");
  const px = Math.round(c.clientWidth * devicePixelRatio) || 448;
  c.width = c.height = px;
  const ctx = c.getContext("2d");
  let grid = null, values = null;
  if (ui.hover !== null) {
    const t = ui.tiles.find((n) => n.id === ui.hover);
    if (t) ({ map: values } = t), (grid = ui.grid);
  } else if (ui.result) {
    ({ grid, map: values } = ui.result);
  }
  paintMap(ctx, px, grid, values);
}

// ------------------------------------------------------------------ block and neurons

function buildBlocks() {
  const box = $("blocks");
  const ink = document.createElement("span");
  ink.className = "ink";
  box.replaceChildren(ink, ...ui.info.blocks.map(({ block }) => {
    const b = document.createElement("button");
    b.type = "button";
    b.role = "tab";
    b.textContent = block;
    b.setAttribute("aria-label", `Block ${block}`);
    b.onclick = () => setBlock(block);
    return b;
  }));
  markBlock();
  addEventListener("resize", () => { markBlock(); if (ui.square) drawPhoto(); });
}

function markBlock() {
  const box = $("blocks");
  const buttons = [...box.querySelectorAll("button")];
  buttons.forEach((b, i) => b.setAttribute("aria-selected", String(i + 1 === ui.block)));
  const on = buttons[ui.block - 1];
  const ink = box.querySelector(".ink");
  ink.style.left = `${on.offsetLeft}px`;
  ink.style.width = `${on.offsetWidth}px`;
}

async function setBlock(block) {
  if (block === ui.block) return;
  ui.block = block;
  ui.picked = [];
  ui.result = null;
  markBlock();
  await busy(loadBlock);
  schedule(0);
}

async function loadBlock() {
  const out = await api("block", { image_id: ui.imageId, block: ui.block, neurons: ui.picked });
  ui.tiles = out.neurons;
  ui.grid = out.grid;
  const width = ui.info.blocks[ui.block - 1].neurons;
  $("neuron-hint").textContent = `${ui.tiles.filter((t) => t.top).length} most active here, of ${width.toLocaleString()}`;
  renderTiles();
}

function renderTiles() {
  const box = $("neurons");
  const tiles = ui.tiles.map((n) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "ntile";
    b.setAttribute("aria-pressed", String(ui.picked.includes(n.id)));
    b.setAttribute("aria-label", `Neuron ${n.id}`);
    const c = document.createElement("canvas");
    c.width = c.height = 144;
    const ctx = c.getContext("2d");
    ctx.drawImage(ui.square, 0, 0, 144, 144);
    paintMap(ctx, 144, ui.grid, n.map);
    const label = document.createElement("span");
    label.textContent = `#${n.id}`;
    b.append(c, label);
    b.onclick = () => toggle(n.id);
    b.onpointerenter = () => { ui.hover = n.id; drawHeat(); };
    b.onpointerleave = () => { ui.hover = null; drawHeat(); };
    return b;
  });
  const typed = document.createElement("label");
  typed.className = "ntile typed";
  const input = document.createElement("input");
  input.inputMode = "numeric";
  input.placeholder = "# id";
  input.setAttribute("aria-label", "Neuron number");
  input.onkeydown = async (e) => {
    if (e.key !== "Enter") return;
    const id = Number.parseInt(input.value, 10);
    const width = ui.info.blocks[ui.block - 1].neurons;
    if (!Number.isInteger(id) || id < 0 || id >= width) { input.value = ""; input.placeholder = `0–${width - 1}`; return; }
    if (!ui.picked.includes(id)) ui.picked.push(id);
    await busy(loadBlock);
    schedule(0);
  };
  typed.append(input);
  box.replaceChildren(...tiles, typed);
}

function toggle(id) {
  const at = ui.picked.indexOf(id);
  if (at >= 0) ui.picked.splice(at, 1);
  else if (ui.picked.length < ui.info.max_neurons) ui.picked.push(id);
  for (const t of $("neurons").querySelectorAll(".ntile:not(.typed)")) {
    t.setAttribute("aria-pressed", String(ui.picked.includes(Number(t.getAttribute("aria-label").split(" ")[1]))));
  }
  schedule();
}

// ------------------------------------------------------------------ verbs

function wireVerbs() {
  const seg = document.querySelector(".seg");
  const ink = seg.querySelector(".seg-ink");
  const place = () => {
    const on = seg.querySelector('[aria-checked="true"]');
    ink.style.left = `${on.offsetLeft}px`;
    ink.style.width = `${on.offsetWidth}px`;
  };
  for (const b of seg.querySelectorAll("button")) {
    b.onclick = () => {
      ui.verb = b.dataset.verb;
      for (const o of seg.querySelectorAll("button")) o.setAttribute("aria-checked", String(o === b));
      seg.classList.toggle("up", ui.verb === "up");
      $("panel").classList.toggle("up", ui.verb === "up");
      $("times").hidden = ui.verb !== "up";
      place();
      schedule();
    };
  }
  $("value").oninput = (e) => {
    ui.value = Number(e.target.value);
    $("value-out").textContent = `×${ui.value}`;
    schedule(180);
  };
  requestAnimationFrame(place);
}

function wireDrop() {
  $("file").onchange = (e) => e.target.files[0] && useFile(e.target.files[0]);
  addEventListener("dragover", (e) => { e.preventDefault(); document.body.classList.add("dragging"); });
  addEventListener("dragleave", (e) => { if (!e.relatedTarget) document.body.classList.remove("dragging"); });
  addEventListener("drop", (e) => {
    e.preventDefault();
    document.body.classList.remove("dragging");
    const f = [...(e.dataTransfer?.files || [])].find((x) => x.type.startsWith("image/"));
    if (f) useFile(f);
  });
}

async function useFile(f) {
  for (const t of $("thumbs").children) t.setAttribute("aria-pressed", "false");
  const img = new Image();
  img.src = URL.createObjectURL(f);
  await img.decode();
  ui.credit = null;
  await usePicture(img);
}

// ------------------------------------------------------------------ experiment

function schedule(ms = 120) {
  clearTimeout(ui.timer);
  ui.timer = setTimeout(runExperiment, ms);
}

async function runExperiment() {
  const run = ++ui.run;
  if (!ui.picked.length) {
    ui.result = null;
    renderAnswer();
    $("result").hidden = true;
    $("nudge").hidden = false;
    drawHeat();
    return;
  }
  const body = { image_id: ui.imageId, block: ui.block, neurons: [...ui.picked], verb: ui.verb, value: ui.value };
  await busy(async () => {
    const out = await api("experiment", body);
    if (run !== ui.run) return;
    ui.result = out;
    $("nudge").hidden = true;
    renderAnswer();
    renderSpread();
    drawHeat();
  });
}

function pct(p) {
  const v = p * 100;
  return v >= 10 ? `${v.toFixed(0)}%` : v >= 1 ? `${v.toFixed(1)}%` : v >= 0.05 ? `${v.toFixed(1)}%` : "<0.1%";
}

function renderAnswer() {
  const box = $("answer");
  const rows = ui.result ? ui.result.answer : ui.before.map((a) => ({ label: a.label, before: a.p, after: a.p }));
  const old = new Map([...box.children].map((li) => [li.dataset.label, li]));
  const items = rows.map((r) => {
    let li = old.get(r.label);
    if (!li) {
      li = document.createElement("li");
      li.dataset.label = r.label;
      li.innerHTML = '<span class="name"></span><span class="pct"></span><span class="track"><span class="fill" style="width:0"></span><span class="was"></span></span>';
      li.querySelector(".name").textContent = r.label.split(",")[0];
      li.querySelector(".name").title = r.label;
    }
    const moved = ui.result && Math.abs(r.after - r.before) >= 0.005;
    li.className = moved ? (r.after < r.before ? "down" : "up") : "";
    li.querySelector(".pct").innerHTML = moved ? `${pct(r.before)} → <b>${pct(r.after)}</b>` : `<b>${pct(r.after)}</b>`;
    const was = li.querySelector(".was");
    was.style.left = `${r.before * 100}%`;
    was.style.opacity = moved ? "1" : "0";
    requestAnimationFrame(() => { li.querySelector(".fill").style.width = `${Math.max(r.after * 100, 0.4)}%`; });
    return li;
  });
  box.replaceChildren(...items);
  const r = ui.result;
  $("answer-hint").textContent = r ? `${r.verb === "off" ? "off" : `×${r.value}`}: ${r.neurons.map((n) => `#${n}`).join(" ")} in block ${r.block}` : "";
}

function renderSpread() {
  const r = ui.result;
  $("result").hidden = false;
  const box = $("spread");
  const shifts = [r.shift, ...r.random.map((x) => x.shift)];
  const top = Math.max(...shifts, 1e-4) * 1.12;
  const x = (s) => (s / top) * 100;
  const old = [...box.querySelectorAll(".dot")];
  const dots = [];
  // Random sets first, each in the nearest free lane (0, -1, +1, -2, +2) so none hide another; yours on top.
  const lanes = [0, -1, 1, -2, 2];
  const placed = [];
  r.random.map((d) => d.shift).sort((a, b) => a - b).forEach((s, i) => {
    const d = old[i + 1] || document.createElement("span");
    d.className = "dot";
    const lane = lanes.find((l) => !placed.some((p) => p.l === l && x(s) - p.x < 2.2)) ?? 0;
    placed.push({ l: lane, x: x(s) });
    d.style.left = `${x(s)}%`;
    d.style.top = `calc(50% + ${lane * 10}px)`;
    dots.push(d);
  });
  const mine = old[0] || document.createElement("span");
  mine.className = `dot mine ${r.verb}`;
  mine.style.left = `${x(r.shift)}%`;
  mine.style.top = "50%";
  box.replaceChildren(box.querySelector(".axis") || Object.assign(document.createElement("div"), { className: "axis" }), mine, ...dots);

  const most = Math.max(...r.random.map((d) => d.shift));
  const share = (s) => `${(s * 100).toFixed(s < 0.01 ? 2 : 1)}%`;
  const verdict = $("verdict");
  if (r.stands_out) {
    verdict.innerHTML = `Moves the answer more than all ${r.n_random} random sets.<small>${share(r.shift)} of the answer moved; at most ${share(most)} for random neurons from block ${r.block} that fire about as strongly here.</small>`;
  } else {
    verdict.innerHTML = `No more than random neurons.<small>${r.beats} of ${r.n_random} random sets moved the answer less (${share(r.shift)} against up to ${share(most)}).</small>`;
  }
}

async function busy(fn) {
  const panel = $("panel");
  panel.classList.add("busy");
  try {
    await fn();
  } catch (err) {
    $("verdict").textContent = err.message;
    $("result").hidden = false;
  } finally {
    panel.classList.remove("busy");
  }
}

boot().catch((err) => { $("model").textContent = err.message; });
