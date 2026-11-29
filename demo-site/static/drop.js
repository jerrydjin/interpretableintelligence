// The answer card, on the home page and in the playground: what the model sees, as words sized by
// how likely it says each, and two features to drop onto the picture (the one found for the word and
// a random one). Drag either onto the picture, or tap it; tap it again to take it off. The words
// glide to their new sizes and places, so the change reads as one movement.
//
//   dropCard({ word, states, tokens, stage, kind, onChange, from })
//     word     the word the card is about (drawn in ember, with its chance beside it)
//     states   { as, now, ctl }: each a list of [word, chance], most likely first
//     tokens   [{ kind: "now" | "ctl", label, face }]: face() makes a node showing the feature
//     stage    the element holding the picture (the drop target and where the dropped feature sits)
//     kind     which is on to start with: "now", "ctl" or null (as it is)
//     onChange called with the new kind after a tap or a drop
//     from     the card this one replaces, so the words glide from where they were
// Returns the card element; card.set(kind) changes it from outside.

const N_WORDS = 6;
const EASE = "cubic-bezier(.22, .9, .3, 1)";
const reduced = () => window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;

export const pct = (p) => (p >= 0.995 ? "99%" : p >= 0.1 ? `${Math.round(p * 100)}%` : p >= 0.01 ? `${(p * 100).toFixed(1)}%` : p >= 0.001 ? `${(p * 100).toFixed(2)}%` : "<0.1%");

function node(tag, cls, ...kids) {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  for (const k of kids) if (k != null) n.append(k);
  return n;
}

// Where each word sits now, and how big it is, to glide from.
function measure(box) {
  const out = new Map();
  if (!box) return out;
  for (const n of box.querySelectorAll("[data-w]")) {
    const r = n.getBoundingClientRect();
    out.set(n.dataset.w, { x: r.left, y: r.top, size: parseFloat(getComputedStyle(n).fontSize) || 16 });
  }
  return out;
}

// Size from chance: the square root keeps a 2% word readable beside a 98% one.
const sizeOf = (p) => 15 + 41 * Math.sqrt(Math.max(0, p));

function fill(cloud, word, list, before) {
  const shown = list.slice(0, N_WORDS);
  if (!shown.some(([w]) => w === word)) shown.push([word, (list.find(([w]) => w === word) || [word, 0])[1]]);
  cloud.replaceChildren(
    ...shown.map(([w, p]) => {
      const n = node("span", w === word ? "dw t" : "dw", w);
      n.dataset.w = w;
      n.style.fontSize = `${sizeOf(p).toFixed(1)}px`;
      n.title = pct(p);
      if (w === word) n.append(node("small", "", pct(p)));
      return n;
    }),
  );
  if (reduced() || !before.size) return;
  for (const n of cloud.children) {
    const was = before.get(n.dataset.w);
    if (!was) {
      n.animate([{ opacity: 0, transform: "translateY(6px)" }, { opacity: 1, transform: "none" }], { duration: 420, delay: 120, easing: EASE, fill: "backwards" });
      continue;
    }
    const r = n.getBoundingClientRect();
    const size = parseFloat(n.style.fontSize);
    const s = was.size / size;
    n.animate(
      [{ transform: `translate(${was.x - r.left}px, ${was.y - r.top}px) scale(${s})` }, { transform: "none" }],
      { duration: 520, easing: EASE },
    );
  }
}

export function dropCard({ word, states, tokens, stage, kind = "now", onChange = () => {}, from = null }) {
  const card = node("div", "drop");
  const cloud = node("div", "cloud");
  cloud.setAttribute("aria-live", "polite");
  const row = node("div", "tokens");
  const hint = node("p", "drop-hint-line", "Drop one on the picture, or tap it.");
  card.append(node("p", "cap", "It sees"), cloud, row);
  if (dropCard.used || !tokens.length) hint.classList.add("gone"); // with no features yet, it keeps their place
  card.append(hint);
  let current = kind;
  const buttons = new Map();
  const faces = new Map(tokens.map((t) => [t.kind, t.face]));

  for (const t of tokens) {
    const b = node("button", `token ${t.kind}`, t.face(), node("span", "", t.label));
    b.type = "button";
    b.dataset.kind = t.kind;
    b.setAttribute("aria-pressed", "false");
    grab(b, t.kind);
    buttons.set(t.kind, b);
    row.append(b);
  }

  // The dropped feature, small in the picture's corner; tap it to take it off.
  function stamp() {
    stage?.querySelector(".drop-stamp")?.remove();
    if (!stage || !current || !faces.has(current)) return;
    const s = node("button", `drop-stamp ${current}`, faces.get(current)());
    s.type = "button";
    s.title = "Take it off";
    s.setAttribute("aria-label", "Take the feature off the picture");
    s.addEventListener("click", (e) => {
      e.preventDefault(); // the home picture is a link: taking the feature off stays on the page
      e.stopPropagation();
      set(null, true);
    });
    stage.append(s);
  }

  function set(next, user = false) {
    const before = measure(cloud);
    current = next;
    for (const [k, b] of buttons) {
      b.classList.toggle("on", k === current);
      b.setAttribute("aria-pressed", String(k === current));
    }
    stage?.classList.toggle("dropped", !!current);
    stage?.classList.toggle("dropped-now", current === "now");
    fill(cloud, word, states[current || "as"] || states.as, before);
    stamp();
    if (user) {
      dropCard.used = true; // once someone has dropped or tapped one, the hint goes
      hint.classList.add("gone"); // fades, keeping its line so nothing below jumps
      onChange(current);
    }
  }

  // Drag a feature onto the picture, or tap it. A short move is a tap.
  function grab(b, k) {
    b.addEventListener("pointerdown", (e) => {
      if (e.button !== 0) return;
      e.preventDefault(); // no native image drag or text selection: the feature is what moves
      const x0 = e.clientX, y0 = e.clientY;
      let ghost = null;
      const over = (x, y) => {
        const r = stage?.getBoundingClientRect();
        return r && x > r.left && x < r.right && y > r.top && y < r.bottom;
      };
      const move = (ev) => {
        if (!ghost && Math.hypot(ev.clientX - x0, ev.clientY - y0) > 6) {
          ghost = node("div", "drop-ghost", faces.get(k)());
          document.body.append(ghost);
          document.body.classList.add("feature-drag");
        }
        if (!ghost) return;
        ev.preventDefault();
        ghost.style.transform = `translate(${ev.clientX}px, ${ev.clientY}px) translate(-50%, -50%) rotate(-3deg)`;
        stage?.classList.toggle("drop-over", over(ev.clientX, ev.clientY));
      };
      const up = (ev) => {
        removeEventListener("pointermove", move);
        removeEventListener("pointerup", up);
        removeEventListener("pointercancel", up);
        document.body.classList.remove("feature-drag");
        stage?.classList.remove("drop-over");
        if (!ghost) return;
        ghost.remove();
        if (ev.type === "pointerup" && over(ev.clientX, ev.clientY)) set(k, true);
        b.dataset.dragged = "1"; // the click that follows a drag is not a tap
      };
      addEventListener("pointermove", move, { passive: false });
      addEventListener("pointerup", up);
      addEventListener("pointercancel", up);
    });
    b.addEventListener("dragstart", (e) => e.preventDefault());
    b.addEventListener("click", () => {
      if (b.dataset.dragged) return void delete b.dataset.dragged;
      set(current === k ? null : k, true);
    });
  }

  const before = measure(from?.querySelector?.(".cloud"));
  card.set = (k) => set(k);
  card.dataset.kind = current || "";
  // Fill once the card is on the page, so the words can glide from the card it replaces.
  set(current);
  if (before.size) requestAnimationFrame(() => card.isConnected && fill(cloud, word, states[current || "as"] || states.as, before));
  return card;
}
