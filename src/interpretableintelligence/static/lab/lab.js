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
  found: null, query: null, card: null,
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
  wireFind();
  wireBox();
  const samples = await fetch("/static/lab/samples/samples.json").then((r) => r.json()).catch(() => []);
  buildThumbs(samples);
  if (samples.length) await pickSample(samples[0]);
  wireAgent();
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
    ui.found = null;
    if (ui.query?.label) await find(ui.query, false); // a class search follows you to the next picture
    else ui.query = null;
    await loadBlock();
    if (ui.card) await openCard(ui.card.block, ui.card.id);
    if (!ui.started) {
      ui.started = true; // open on a result: the neuron that picks out the most of the first picture, switched off
      const first = ui.tiles.find((t) => t.top);
      if (first) { ui.picked = [first.id]; renderTiles(); await openCard(ui.block, first.id); }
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
    img.data[i * 4 + 3] = Math.round(255 * 0.7 * (1 - v));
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
  if (ui.hover) {
    ({ grid, map: values } = ui.hover);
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
  closeCard();
  markBlock();
  await busy(loadBlock);
  schedule(0);
}

async function loadBlock() {
  const out = await api("block", { image_id: ui.imageId, block: ui.block, neurons: ui.picked });
  ui.tiles = out.neurons;
  ui.grid = out.grid;
  renderTiles();
}

function tile(n, label, onclick) {
  const b = document.createElement("button");
  b.type = "button";
  b.className = "ntile";
  b.dataset.block = n.block ?? ui.block;
  b.dataset.id = n.id;
  b.setAttribute("aria-label", `Neuron ${n.id} in block ${b.dataset.block}`);
  const c = document.createElement("canvas");
  c.width = c.height = 144;
  const ctx = c.getContext("2d");
  ctx.drawImage(ui.square, 0, 0, 144, 144);
  const grid = n.grid || ui.grid;
  paintMap(ctx, 144, grid, n.map);
  const span = document.createElement("span");
  span.textContent = label;
  b.append(c, span);
  b.onclick = onclick;
  b.onpointerenter = () => { ui.hover = { grid, map: n.map }; drawHeat(); };
  b.onpointerleave = () => { ui.hover = null; drawHeat(); };
  return b;
}

function markPressed() {
  for (const t of $("neurons").querySelectorAll(".ntile:not(.typed)")) {
    const on = Number(t.dataset.block) === ui.block && ui.picked.includes(Number(t.dataset.id));
    t.setAttribute("aria-pressed", String(on));
  }
}

function renderTiles() {
  const box = $("neurons");
  const title = $("neuron-title");
  if (ui.found) {
    title.replaceChildren(document.createTextNode(ui.found.title));
    const clear = Object.assign(document.createElement("button"), { type: "button", className: "clear", textContent: "×" });
    clear.setAttribute("aria-label", "Back to the most active neurons");
    clear.onclick = () => { ui.found = null; ui.query = null; $("find-q").value = ""; renderTiles(); };
    title.append(clear);
    $("neuron-hint").textContent = ui.found.hint;
    box.replaceChildren(...ui.found.neurons.map((n) => tile(n, `b${n.block} #${n.id}`, () => pickFound(n))));
    markPressed();
    return;
  }
  title.textContent = "Neurons";
  const width = ui.info.blocks[ui.block - 1].neurons;
  $("neuron-hint").textContent = `${ui.tiles.filter((t) => t.top).length} most active here, of ${width.toLocaleString()}`;
  const tiles = ui.tiles.map((n) => tile(n, `#${n.id}`, () => toggle(n.id)));
  const typed = document.createElement("label");
  typed.className = "ntile typed";
  const input = document.createElement("input");
  input.inputMode = "numeric";
  input.placeholder = "# id";
  input.setAttribute("aria-label", "Neuron number");
  input.onkeydown = async (e) => {
    if (e.key !== "Enter") return;
    const id = Number.parseInt(input.value.replace("#", ""), 10);
    if (!Number.isInteger(id) || id < 0 || id >= width) { input.value = ""; input.placeholder = `0–${width - 1}`; return; }
    await openNeuron(ui.block, id);
  };
  typed.append(input);
  box.replaceChildren(...tiles, typed);
  markPressed();
}

function toggle(id) {
  const at = ui.picked.indexOf(id);
  if (at >= 0) ui.picked.splice(at, 1);
  else if (ui.picked.length < ui.info.max_neurons) { ui.picked.push(id); openCard(ui.block, id); }
  if (!ui.picked.length) closeCard();
  markPressed();
  schedule();
}

// Open one neuron wherever it lives: switch to its block, pick it alone, show its card.
async function openNeuron(block, id) {
  if (block !== ui.block) {
    ui.block = block;
    ui.picked = [];
    markBlock();
  }
  if (!ui.picked.includes(id)) ui.picked.push(id);
  ui.result = null;
  await busy(async () => { await loadBlock(); await openCard(block, id); });
  schedule(0);
}

function pickFound(n) {
  if (n.block === ui.block && ui.picked.includes(n.id)) return toggle(n.id);
  if (n.block !== ui.block) ui.picked = [];
  return openNeuron(n.block, n.id);
}

// ------------------------------------------------------------------ find

function wireFind() {
  $("labels").replaceChildren(...[...new Set(ui.info.labels.flatMap((l) => l.split(",").map((a) => a.trim())))].map((v) => Object.assign(document.createElement("option"), { value: v })));
  $("find").onsubmit = async (e) => {
    e.preventDefault();
    const q = $("find-q").value.trim();
    if (!q) return;
    const id = q.match(/^(?:b(?:lock)?\s*(\d+)\s*[\s#:/.,-]\s*)?#?(\d+)$/i);
    if (id) {
      const block = id[1] ? Number(id[1]) : ui.block;
      const n = Number(id[2]);
      const info = ui.info.blocks[block - 1];
      if (!info) return say(`blocks run 1 to ${ui.info.blocks.length}`);
      if (n >= info.neurons) return say(`block ${block} has neurons 0 to ${info.neurons - 1}`);
      say();
      return openNeuron(block, n);
    }
    await find({ label: q });
  };
}

function say(text) {
  const hint = $("find-hint");
  hint.classList.toggle("err", Boolean(text));
  if (text) hint.textContent = text;
  else hint.innerHTML = "or drag a box on the picture · open one with <kbd>b6 402</kbd>";
}

async function find(query, show = true) {
  ui.query = query;
  const run = async () => {
    try {
      const out = await api("find", { image_id: ui.imageId, ...query });
      say();
      if (out.query.class) {
        const name = out.query.class.split(",")[0];
        ui.found = { title: `Push toward ${name}`, hint: `${pct(out.p)} now · all blocks`, neurons: out.neurons };
      } else {
        ui.found = { title: "Fire in your box", hint: "more than elsewhere · all blocks", neurons: out.neurons };
      }
    } catch (err) {
      ui.found = null;
      ui.query = null;
      say(err.message);
    }
    renderTiles();
  };
  if (show) await busy(run);
  else await run();
}

function wireBox() {
  const stage = $("stage");
  const box = $("box");
  let start = null;
  const at = (e) => {
    const r = stage.getBoundingClientRect();
    return [Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)), Math.min(1, Math.max(0, (e.clientY - r.top) / r.height))];
  };
  const draw = (a, b) => {
    box.hidden = false;
    box.style.left = `${Math.min(a[0], b[0]) * 100}%`;
    box.style.top = `${Math.min(a[1], b[1]) * 100}%`;
    box.style.width = `${Math.abs(a[0] - b[0]) * 100}%`;
    box.style.height = `${Math.abs(a[1] - b[1]) * 100}%`;
  };
  stage.onpointerdown = (e) => {
    if (!ui.imageId || e.button !== 0) return;
    start = at(e);
    stage.setPointerCapture(e.pointerId);
    draw(start, start);
  };
  stage.onpointermove = (e) => { if (start) draw(start, at(e)); };
  stage.onpointerup = async (e) => {
    if (!start) return;
    const end = at(e);
    const a = start;
    start = null;
    if (Math.abs(a[0] - end[0]) < 0.04 || Math.abs(a[1] - end[1]) < 0.04) { box.hidden = true; return; }
    $("find-q").value = "";
    await find({ box: [Math.min(a[0], end[0]), Math.min(a[1], end[1]), Math.max(a[0], end[0]), Math.max(a[1], end[1])] });
    setTimeout(() => { box.hidden = true; }, 900);
  };
  stage.onpointercancel = () => { start = null; box.hidden = true; };
}

// ------------------------------------------------------------------ neuron card

async function openCard(block, id) {
  ui.card = { block, id };
  const out = await api("neuron", { image_id: ui.imageId, block, neuron: id });
  if (ui.card?.block !== block || ui.card?.id !== id) return;
  renderCard(block, id, out);
}

function renderCard(block, id, out) {
  ui.card = { block, id };
  $("card").hidden = false;
  $("card-title").textContent = `Block ${block} · #${id}`;
  const shots = out.top.map((t) => {
    const a = document.createElement(t.url ? "a" : "span");
    if (t.url) Object.assign(a, { href: t.url, target: "_blank", rel: "noopener" });
    a.title = t.credit || t.name || "";
    const c = document.createElement("canvas");
    c.width = c.height = 160;
    a.append(c);
    const img = new Image();
    img.src = `/lab/v1/gallery/${t.index}.jpg`;
    img.decode().then(() => {
      const ctx = c.getContext("2d");
      ctx.drawImage(img, 0, 0, 160, 160);
      paintMap(ctx, 160, out.grid, t.map);
    }).catch(() => {});
    return a;
  });
  $("shots").replaceChildren(...shots);
  const pushes = $("pushes");
  pushes.replaceChildren(document.createTextNode(`Turned up ×${out.up} here, it pushes toward `));
  out.pushes.forEach((p, i) => {
    if (i) pushes.append(document.createTextNode(i === out.pushes.length - 1 ? " and " : ", "));
    const b = document.createElement("b");
    b.textContent = p.label.split(",")[0];
    b.title = `${p.label}: ${pct(p.before)} → ${pct(p.after)}`;
    pushes.append(b, document.createTextNode(` (${pct(p.before)} → ${pct(p.after)})`));
  });
  pushes.append(document.createTextNode("."));
}

function closeCard() {
  ui.card = null;
  $("card").hidden = true;
}

// ------------------------------------------------------------------ verbs

function placeVerb() {
  const seg = document.querySelector(".seg");
  const ink = seg.querySelector(".seg-ink");
  const on = seg.querySelector('[aria-checked="true"]');
  ink.style.left = `${on.offsetLeft}px`;
  ink.style.width = `${on.offsetWidth}px`;
}

function setVerb(verb, value) {
  const seg = document.querySelector(".seg");
  ui.verb = verb;
  for (const o of seg.querySelectorAll("button")) o.setAttribute("aria-checked", String(o.dataset.verb === verb));
  seg.classList.toggle("up", verb === "up");
  $("panel").classList.toggle("up", verb === "up");
  $("times").hidden = verb !== "up";
  if (verb === "up" && value) {
    ui.value = value;
    $("value").value = String(value);
    $("value-out").textContent = `×${value}`;
  }
  placeVerb();
}

function wireVerbs() {
  const seg = document.querySelector(".seg");
  for (const b of seg.querySelectorAll("button")) {
    b.onclick = () => {
      setVerb(b.dataset.verb);
      schedule();
    };
  }
  $("value").oninput = (e) => {
    ui.value = Number(e.target.value);
    $("value-out").textContent = `×${ui.value}`;
    schedule(180);
  };
  requestAnimationFrame(placeVerb);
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

// ------------------------------------------------------------------ agent
// An AI agent (ii lab-mcp) works the bench: each call it makes arrives as a step, shows as a card in
// the trail and, while the page follows it live, puts the bench in that state. Click any card to go
// back to that step and carry on by hand. Claims are graded by the bench on held-out pictures.

const agent = { steps: [], budget: 40, follow: true, pics: new Map(), answers: new Map(), at: -1, queue: Promise.resolve() };

function wireAgent() {
  api("agent/trail").then((t) => { if (t.question) loadTrail(t); }).catch(() => {});
  if (!window.EventSource) return;
  const events = new EventSource("/lab/v1/agent/events");
  events.onmessage = (e) => {
    const ev = JSON.parse(e.data);
    if (ev.type === "start") loadTrail(ev.trail);
    else if (ev.type === "step") addStep(ev.step, ev.calls);
  };
  $("live").onclick = () => {
    agent.follow = true;
    markLive();
    const last = [...agent.steps].reverse().find(showable);
    if (last) enqueue(last);
  };
  for (const id of ["panel", "stage", "thumbs"]) {
    $(id).addEventListener("pointerdown", () => {
      if ($("agent").hidden || !agent.follow) return;
      agent.follow = false; // you took over the bench
      markLive();
    }, true);
  }
}

function markLive() {
  $("live").setAttribute("aria-pressed", String(agent.follow));
  $("live").lastChild.textContent = agent.follow ? "Live" : "Follow";
}

function loadTrail(t) {
  agent.steps = [];
  agent.at = -1;
  agent.answers.clear();
  agent.follow = true;
  $("agent").hidden = false;
  $("question").textContent = t.question;
  $("trail").replaceChildren();
  $("claims").replaceChildren();
  $("final").hidden = true;
  markLive();
  for (const step of t.steps) addStep(step, t.calls, false);
  agent.budget = t.budget;
  $("agent-calls").textContent = `${t.calls} of ${t.budget} calls`;
  const last = [...agent.steps].reverse().find(showable);
  if (last) enqueue(last);
}

const showable = (step) => ["open_picture", "find_neurons", "inspect_neuron", "run_experiment"].includes(step.tool);

function picture(imageId) {
  if (!agent.pics.has(imageId)) {
    const img = new Image();
    img.src = `/lab/v1/picture/${imageId}.jpg`;
    agent.pics.set(imageId, img.decode().then(() => img));
  }
  return agent.pics.get(imageId);
}

function galleryPicture(index) {
  const key = `g${index}`;
  if (!agent.pics.has(key)) {
    const img = new Image();
    img.src = `/lab/v1/gallery/${index}.jpg`;
    agent.pics.set(key, img.decode().then(() => img));
  }
  return agent.pics.get(key);
}

function thumb(size, source, grid, map) {
  const c = document.createElement("canvas");
  c.width = c.height = size * 2;
  source.then((img) => {
    const ctx = c.getContext("2d");
    ctx.drawImage(img, 0, 0, size * 2, size * 2);
    if (map) paintMap(ctx, size * 2, grid, map);
  }).catch(() => {});
  return c;
}

const short = (label) => String(label || "").split(",")[0];

function stepView(step) {
  const r = step.result;
  switch (step.tool) {
    case "list_pictures": return { icon: "list", title: r.label ? `Pictures of ${short(r.label)}` : "Pictures", sub: `${r.matching} found` };
    case "open_picture": return { pic: true, title: "Open", sub: r.answer?.[0] ? short(r.answer[0].label) : "" };
    case "find_neurons": {
      const top = r.neurons[0];
      return { pic: true, map: top?.map, grid: top?.grid, title: r.query.class ? `Find ${short(r.query.class)}` : "Find in box", sub: top ? `top b${top.block} #${top.id}` : "none" };
    }
    case "inspect_neuron": return { pic: true, map: r.map, grid: r.grid, title: `b${r.block} #${r.id}`, sub: `pushes ${short(r.pushes?.[0]?.label)}` };
    case "run_experiment": return {
      pic: true, map: r.map, grid: r.grid, title: `${r.verb === "off" ? "Off" : `×${r.value}`} b${r.block} ${r.neurons.map((n) => `#${n}`).join(" ")}`,
      sub: r.stands_out ? `beats all ${r.n_random}` : `beats ${r.beats} of ${r.n_random}`, good: r.stands_out, dots: r,
    };
    case "claim": return { icon: "claim", title: "Claim", sub: verdictWord(r.verdict), good: r.verdict === "holds", bad: r.verdict !== "holds" };
    default: return null;
  }
}

const verdictWord = (v) => ({ holds: "Holds", fails: "Didn't hold", not_specific: "Not specific" })[v] || "Can't check";

function miniDots(r) {
  const box = document.createElement("span");
  box.className = "mini";
  const all = [r.shift, ...r.random.map((d) => d.shift)];
  const top = Math.max(...all, 1e-4) * 1.08;
  for (const d of r.random) {
    const dot = document.createElement("i");
    dot.style.left = `${(d.shift / top) * 100}%`;
    box.append(dot);
  }
  const mine = document.createElement("i");
  mine.className = "mine";
  mine.style.left = `${(r.shift / top) * 100}%`;
  box.append(mine);
  return box;
}

function addStep(step, calls, apply = true) {
  agent.steps.push(step);
  if (step.tool === "open_picture") agent.answers.set(step.image_id, step.result.answer);
  if (calls !== undefined) $("agent-calls").textContent = `${calls} of ${agent.budget} calls`;
  if (step.tool === "finish") {
    $("final").hidden = false;
    $("final").textContent = step.result.answer;
    return;
  }
  const view = stepView(step);
  if (!view) return;
  const li = document.createElement("li");
  const b = document.createElement("button");
  b.type = "button";
  b.className = `tcard${view.good ? " good" : ""}${view.bad ? " bad" : ""}`;
  b.dataset.i = step.i;
  if (view.pic && step.image_id) b.append(thumb(40, picture(step.image_id), view.grid, view.map));
  else {
    const icon = document.createElement("span");
    icon.className = `ticon ${view.icon}`;
    b.append(icon);
  }
  const text = document.createElement("span");
  text.className = "ttext";
  const title = document.createElement("b");
  title.textContent = view.title;
  const sub = document.createElement("small");
  sub.textContent = view.sub;
  text.append(title, sub);
  if (view.dots) text.append(miniDots(view.dots));
  b.append(text);
  b.onclick = () => {
    if (step.tool === "claim") return $(`claim-${step.i}`)?.scrollIntoView({ behavior: "smooth", block: "nearest" });
    agent.follow = false;
    markLive();
    enqueue(step);
  };
  li.append(b);
  $("trail").append(li);
  requestAnimationFrame(() => { li.classList.add("in"); $("trail").scrollTo({ left: $("trail").scrollWidth, behavior: "smooth" }); });
  if (step.tool === "claim") addClaim(step);
  if (apply && agent.follow && showable(step)) enqueue(step);
}

function addClaim(step) {
  const r = step.result;
  const card = document.createElement("article");
  card.className = `claim ${r.verdict}`;
  card.id = `claim-${step.i}`;
  const head = document.createElement("div");
  head.className = "claim-head";
  const word = document.createElement("span");
  word.className = "claim-verdict";
  word.textContent = verdictWord(r.verdict);
  const what = document.createElement("span");
  what.className = "hint";
  what.textContent = `${r.verb === "off" ? "off" : `×${r.value}`} · b${r.block} ${r.neurons.map((n) => `#${n}`).join(" ")} · ${short(r.label)}`;
  head.append(word, what);
  const text = document.createElement("p");
  text.className = "claim-text";
  text.textContent = r.statement;
  const pics = document.createElement("div");
  pics.className = "claim-pics";
  for (const p of r.pictures) {
    const f = document.createElement("figure");
    f.className = p.win ? "win" : "loss";
    f.title = `${short(p.says)}: ${short(r.label)} ${pct(p.before)} → ${pct(p.after)}`;
    f.append(thumb(56, galleryPicture(p.index), r.grid, p.map));
    const mark = document.createElement("span");
    mark.className = "mark";
    mark.textContent = p.win ? "✓" : "✕";
    mark.setAttribute("aria-label", p.win ? "beat all 20 random sets" : "did not beat all 20 random sets");
    f.append(mark);
    pics.append(f);
  }
  const note = document.createElement("p");
  note.className = "claim-note";
  const tries = `after ${r.experiments_before} experiment${r.experiments_before === 1 ? "" : "s"}`;
  note.textContent = r.verdict === "untestable"
    ? "Too few held-out pictures fit this claim. Start the bench with --images and more pictures of this class."
    : r.verdict === "not_specific"
      ? `Beat random on ${r.wins} of ${r.pictures.length}, but other classes' answers fell nearly as much: needed for answers in general · ${tries}`
      : `${r.wins} of ${r.pictures.length} new pictures beat all 20 random sets (needs ${r.need}) · ${tries}`;
  card.append(head, text, pics, note);
  $("claims").append(card);
}

function enqueue(step) {
  agent.queue = agent.queue.then(() => applyStep(step)).catch(() => {});
}

async function showPicture(imageId) {
  if (imageId === ui.imageId) return;
  const img = await picture(imageId);
  const square = document.createElement("canvas");
  square.width = square.height = 448;
  square.getContext("2d").drawImage(img, 0, 0, 448, 448);
  ui.square = square;
  ui.imageId = imageId;
  ui.before = agent.answers.get(imageId) || [];
  ui.credit = null;
  ui.result = null;
  ui.found = null;
  ui.query = null;
  $("credit").replaceChildren();
  for (const t of $("thumbs").children) t.setAttribute("aria-pressed", "false");
  drawPhoto();
}

async function applyStep(step) {
  if (!step.image_id) return;
  ui.run++; // drop any experiment of the page's own still in flight
  clearTimeout(ui.timer);
  agent.at = step.i;
  for (const c of $("trail").querySelectorAll(".tcard")) c.setAttribute("aria-current", String(Number(c.dataset.i) === step.i));
  await busy(async () => {
    await showPicture(step.image_id);
    const r = step.result;
    if (step.tool === "open_picture") {
      ui.picked = [];
      ui.result = null;
      closeCard();
      await loadBlock();
      renderAnswer();
      $("result").hidden = true;
      $("nudge").hidden = true;
    } else if (step.tool === "find_neurons") {
      const name = r.query.class ? short(r.query.class) : null;
      ui.found = name
        ? { title: `Push toward ${name}`, hint: `${pct(r.p)} now · all blocks`, neurons: r.neurons }
        : { title: "Fire in the box", hint: "more than elsewhere · all blocks", neurons: r.neurons };
      renderTiles();
    } else if (step.tool === "inspect_neuron") {
      ui.found = null;
      ui.block = r.block;
      ui.picked = [r.id];
      markBlock();
      await loadBlock();
      renderCard(r.block, r.id, r);
    } else if (step.tool === "run_experiment") {
      ui.found = null;
      ui.block = r.block;
      ui.picked = [...r.neurons];
      markBlock();
      setVerb(r.verb, r.verb === "up" ? r.value : undefined);
      await loadBlock();
      ui.result = r;
      $("nudge").hidden = true;
      renderAnswer();
      renderSpread();
    }
    drawHeat();
  });
}

boot().catch((err) => { $("model").textContent = err.message; });
