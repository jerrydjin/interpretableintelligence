// The playground's robot tab: V-JEPA 2-AC on DROID clips, from a static pack (`ii export-world`).
// Everything was worked out ahead of time; this page only draws it. Exploration, never evidence.

const PARAMS = new URLSearchParams(location.search);
const PACK = (PARAMS.get("pack") || "packs/vjepa2ac-droid/").replace(/\/?$/, "/");
const EMBER = [232, 88, 42];
const N_LIT = 6;
const MOVES = ["forward", "back", "left", "right", "up", "down"];
const GRIPS = ["close", "open"];

const $ = (id) => document.getElementById(id);
const el = (tag, attrs = {}, ...kids) => {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") node.className = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else if (v !== false && v != null) node.setAttribute(k, v === true ? "" : v);
  }
  for (const kid of kids.flat()) if (kid != null && kid !== false) node.append(kid.nodeType ? kid : String(kid));
  return node;
};

const ui = { pack: null, clip: 0, frame: 0, button: null, feature: null, hover: null, clips: {} };
window.__ii = { ui };

const label = (id) => ui.pack.buttons.find((b) => b.id === id)?.label || id;
const frameData = () => ui.clips[ui.pack.clips[ui.clip].id]?.frames[ui.frame];

function crops(id, n = 3) {
  const f = ui.pack.features[id];
  return el(
    "span",
    { class: "previews", title: `Feature #${id}: where it fires most on other robot frames` },
    (f?.crops || []).slice(0, n).map((c) => el("img", { src: PACK + c.src, alt: "", loading: "lazy" })),
  );
}

function sizeCanvas(canvas) {
  const rect = $("stage").getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  const w = Math.max(1, Math.round(rect.width * dpr));
  const h = Math.max(1, Math.round(rect.height * dpr));
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  return canvas.getContext("2d");
}

// A glow per patch, 0-255. The model squashes the frame to a square grid, so the grid stretches with it.
function paintLights(values) {
  const canvas = $("heat");
  const g = sizeCanvas(canvas);
  g.clearRect(0, 0, canvas.width, canvas.height);
  if (!values) {
    $("stage").classList.remove("mapping");
    return;
  }
  $("stage").classList.add("mapping");
  const W = ui.pack.model.grid.w;
  const H = ui.pack.model.grid.h;
  const cw = canvas.width / W;
  const ch = canvas.height / H;
  const r0 = Math.min(cw, ch) * 0.62;
  g.fillStyle = "rgba(20,20,19,0.18)";
  g.fillRect(0, 0, canvas.width, canvas.height);
  for (let t = 0; t < W * H; t++) {
    const a = Math.min(1, Math.max(0, values[t] / 255));
    if (a < 0.04) continue;
    const cx = ((t % W) + 0.5) * cw;
    const cy = (Math.floor(t / W) + 0.5) * ch;
    const r = r0 * (0.25 + 0.95 * Math.sqrt(a));
    const glow = g.createRadialGradient(cx, cy, 0, cx, cy, r);
    glow.addColorStop(0, `rgba(255,214,170,${0.35 + 0.6 * a})`);
    glow.addColorStop(0.35, `rgba(${EMBER.join(",")},${0.3 + 0.6 * a})`);
    glow.addColorStop(1, `rgba(${EMBER.join(",")},0)`);
    g.fillStyle = glow;
    g.beginPath();
    g.arc(cx, cy, r, 0, Math.PI * 2);
    g.fill();
  }
}

function drawStage() {
  const fr = frameData();
  const key = $("stage-key");
  if (!fr) return paintLights(null);
  const id = ui.hover ?? ui.feature;
  if (id != null) {
    const lit = fr.lit.find((l) => l.id === id);
    paintLights(lit ? lit.map : null);
    key.replaceChildren(el("span", { class: "swatch ember" }), lit ? `Where #${id} lights up in its guess` : `#${id} is not among the top features here`);
  } else if (ui.button) {
    paintLights(fr.buttons[ui.button].map);
    key.replaceChildren(el("span", { class: "swatch ember" }), `Where its guess changes for “${label(ui.button).toLowerCase()}”, against standing still`);
  } else if (specific(fr).length) {
    const first = specific(fr)[0];
    paintLights(first.map);
    key.replaceChildren(el("span", { class: "swatch ember" }), `Where #${first.id} lights up in its guess`);
  } else {
    paintLights(null);
    key.replaceChildren();
  }
}

const alwaysOn = () => new Set(ui.pack.always_on || []);
const specific = (fr) => fr.lit.filter((l) => !alwaysOn().has(l.id));

function litView(fr) {
  const list = specific(fr).slice(0, N_LIT);
  const top = list[0]?.score || 1;
  return el(
    "div",
    { id: "active", "data-testid": "active" },
    el("div", { class: "lit-head" }, el("h2", { class: "lit-title" }, "Lit up inside")),
    el("p", { class: "muted small lit-note" }, "In its guess of the next moment, as the robot really moved."),
    el(
      "div",
      { class: "flist" },
      list.map((r) =>
        el(
          "button",
          {
            class: `frow lit${ui.feature === r.id ? " on" : ""}`,
            type: "button",
            "data-feature": r.id,
            onclick: () => {
              ui.feature = ui.feature === r.id ? null : r.id;
              ui.button = null;
              render();
            },
            onmouseenter: () => ((ui.hover = r.id), drawStage()),
            onmouseleave: () => ((ui.hover = null), drawStage()),
          },
          el(
            "span",
            { class: "lit-mid" },
            el("span", { class: "fname unnamed" }, `#${r.id}`),
            el("span", { class: "fbar" }, el("span", { style: `width:${Math.max(4, Math.min(100, Math.round((r.score / top) * 100)))}%` })),
          ),
          crops(r.id),
        ),
      ),
    ),
    ui.pack.always_on?.length
      ? el("p", { class: "muted small always" }, `Left out: ${ui.pack.always_on.map((i) => `#${i}`).join(", ")}, which light up on every frame.`)
      : null,
  );
}

// Top-3 features of each move, and how alike they are on this frame (mean pairwise overlap).
function sameness(fr) {
  const sets = MOVES.map((m) => new Set(fr.buttons[m].top.slice(0, 3).map(([id]) => id)));
  let sum = 0;
  let n = 0;
  for (let i = 0; i < sets.length; i++)
    for (let j = i + 1; j < sets.length; j++) {
      const inter = [...sets[i]].filter((x) => sets[j].has(x)).length;
      sum += inter / new Set([...sets[i], ...sets[j]]).size;
      n++;
    }
  return n ? sum / n : 0;
}

function moveView(fr) {
  const names = [...MOVES, ...GRIPS, "real"];
  const biggest = Math.max(...names.map((b) => fr.buttons[b].size)) || 1;
  const pick = (b) => {
    ui.button = ui.button === b ? null : b;
    ui.feature = null;
    render();
  };
  const row = (b) =>
    el(
      "button",
      { class: `frow move${ui.button === b ? " on" : ""}`, type: "button", "data-button": b, onclick: () => pick(b) },
      el(
        "span",
        { class: "lit-mid" },
        el("span", { class: "fname" }, label(b)),
        el("span", { class: "fbar" }, el("span", { style: `width:${Math.max(3, Math.round((fr.buttons[b].size / biggest) * 100))}%` })),
      ),
      el(
        "span",
        { class: "previews", title: "The three features this changes most" },
        fr.buttons[b].top.slice(0, 3).map(([id, d]) => {
          const c = ui.pack.features[id]?.crops?.[0];
          return c ? el("img", { src: PACK + c.src, alt: "", loading: "lazy", class: d < 0 ? "fades" : null, title: `#${id} ${d < 0 ? "fades" : "grows"}` }) : el("span", { class: "nocrop" }, `#${id}`);
        }),
      ),
    );
  const same = sameness(fr);
  return el(
    "div",
    { class: "section", "data-testid": "moves" },
    el("h2", { class: "lit-title" }, "Tell the arm to move"),
    el("p", { class: "muted small lit-note" }, "Each bar is how much its guess changes against standing still. The pictures are the features that change most."),
    el(
      "p",
      { class: "verdict-line", "data-testid": "sameness" },
      same >= 0.5
        ? "Whichever way the arm moves, the same features change."
        : same >= 0.25
          ? "Most directions change the same features here."
          : "Different directions change different features here.",
    ),
    el("div", { class: "flist" }, MOVES.map(row)),
    el("p", { class: "cap moves-cap" }, "Gripper"),
    el("div", { class: "flist" }, GRIPS.map(row)),
    el("div", { class: "flist" }, row("real")),
  );
}

function render() {
  const fr = frameData();
  const body = $("panel-body");
  if (!fr) return body.replaceChildren(el("p", { class: "muted" }, "Loading."));
  body.replaceChildren(el("div", { class: "view" }, litView(fr), moveView(fr)));
  drawStage();
  const c = ui.pack.clips[ui.clip];
  const t = c.frames[ui.frame].t;
  $("time-label").textContent = `${(t / ui.pack.fps).toFixed(1)} s`;
  history.replaceState(null, "", `#c=${encodeURIComponent(c.id)}&t=${t}${ui.button ? `&b=${ui.button}` : ""}`);
}

async function loadClip(i) {
  const c = ui.pack.clips[i];
  if (!ui.clips[c.id]) ui.clips[c.id] = await (await fetch(PACK + c.file)).json();
}

function showFrame() {
  const c = ui.pack.clips[ui.clip];
  $("photo").src = PACK + c.frames[ui.frame].img;
  $("time").value = ui.frame;
  render();
}

async function selectClip(i, frame = 0) {
  ui.clip = i;
  const c = ui.pack.clips[i];
  for (const t of document.querySelectorAll("#thumbs .thumb")) t.classList.toggle("on", Number(t.dataset.i) === i);
  $("time").max = String(c.frames.length - 1);
  $("task").textContent = c.task ? `“${c.task}”` : "";
  await loadClip(i);
  ui.frame = Math.min(frame, c.frames.length - 1);
  showFrame();
}

async function main() {
  try {
    ui.pack = await (await fetch(PACK + "pack.json")).json();
  } catch (err) {
    $("loader-text").textContent = `The robot clips could not load (${err.message}).`;
    return;
  }
  $("credit").textContent = ui.pack.credit;
  $("n-features").textContent = ui.pack.sae.n_latents.toLocaleString("en-GB");
  $("thumbs").replaceChildren(
    ...ui.pack.clips.map((c, i) =>
      el(
        "button",
        { class: "thumb", type: "button", "data-i": i, title: c.task || c.id, onclick: () => selectClip(i) },
        el("img", { src: PACK + c.frames[Math.floor(c.frames.length / 2)].img, alt: c.task || c.id, loading: "lazy" }),
      ),
    ),
  );
  $("time").addEventListener("input", (e) => {
    ui.frame = Number(e.target.value);
    showFrame();
  });
  window.addEventListener("resize", drawStage);
  const h = new URLSearchParams(location.hash.slice(1));
  const ci = Math.max(0, ui.pack.clips.findIndex((c) => c.id === h.get("c")));
  const fi = h.has("t") ? Math.max(0, ui.pack.clips[ci].frames.findIndex((f) => f.t === Number(h.get("t")))) : Math.floor(ui.pack.clips[ci].frames.length / 3);
  ui.button = h.get("b");
  $("loader").hidden = true;
  $("work").hidden = false;
  await selectClip(ci, fi);
  document.body.classList.add("ready");
}

main();
