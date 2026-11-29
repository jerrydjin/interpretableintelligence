// The home picture's answer card: the playground's own (drop.js), fed the baked words the page
// carries in #hero-data (ii export-site). It opens as it is, then drops the feature on once.
import { dropCard } from "./drop.js";
const data = JSON.parse(document.getElementById("hero-data").textContent);
const face = (kind) => () => {
  const box = document.createElement("span");
  box.className = "face";
  const row = document.createElement("span");
  row.className = "crops";
  for (const c of data.crops[kind]) {
    const crop = document.createElement("span");
    crop.className = "crop";
    const img = new Image();
    img.src = c.src;
    img.alt = "";
    Object.assign(img.style, { width: `${c.width}%`, left: `${c.left}%`, top: `${c.top}%` });
    crop.append(img);
    row.append(crop);
  }
  box.append(row);
  return box;
};
let touched = false;
const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
const card = dropCard({
  word: data.word,
  states: data.states,
  tokens: [{ kind: "now", label: "feature", face: face("after") }, { kind: "ctl", label: "random feature", face: face("control") }],
  stage: document.querySelector("[data-testid=hero-picture]"),
  kind: still ? "now" : null,
  onChange: () => (touched = true),
});
const old = document.querySelector("[data-testid=hero-card]");
card.dataset.testid = "hero-card";
old.replaceWith(card);
// Show the move once: the feature drops onto the picture, unless the visitor got there first.
if (!still) setTimeout(() => touched || card.set("now"), 900);
