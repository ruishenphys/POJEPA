/* The first picture of the site: one painted wheel, two laws, two starts side by side.
   Calculated from the two formulas of the theory page: resistance g w with g = .2, and its twin k w|w|
   with k and the start fitted to the film (least squares). Both wheels run for the same length of time. */
(() => {
  const host = document.querySelector("[data-hero]");
  if (!host) return;
  const G = .2, K = .220434, W0 = 1.003963, C = -.000305, R = 150;
  const law = (w, t) => w * (1 - Math.exp(-G * t)) / G;
  const twin = (w, t) => Math.log(1 + K * w * t) / K;
  const parts = { film: [t => law(1, t), t => C + twin(W0, t)], fast: [t => law(3, t), t => twin(3, t)] };
  const calm = matchMedia("(prefers-reduced-motion: reduce)");
  const word = key => SITE.t("hero." + key, document.documentElement.dataset.lang);
  const state = { at: calm.matches ? 1 : 0, hold: 0, on: !calm.matches, seen: true };
  const DRAW = 2.8, HOLD = 4.2;

  const el = (tag, cls, parent) => { const e = document.createElement(tag); e.className = cls; parent.append(e); return e; };
  const bar = el("div", "hero-bar", host);
  const src = el("p", "", bar); src.dataset.i18n = "hero.src"; src.textContent = word("src");
  const pair = el("div", "hero-pair", host);
  const views = Object.keys(parts).map(part => {
    const box = el("figure", "hero-one", pair);
    const top = el("figcaption", "hero-top", box); top.dataset.i18n = "hero." + part; top.textContent = word(part);
    return { part, picture: el("div", "hero-wheel", box), says: el("p", "hero-says", box) };
  });
  const stop = el("button", "hero-stop", bar);
  stop.type = "button";
  stop.onclick = () => { state.on = !state.on; if (state.on && state.at >= 1) { state.at = 0; state.hold = 0; } draw(); wake(); };

  const spot = (angle, r = R) => [Math.sin(angle) * r, -Math.cos(angle) * r].map(v => v.toFixed(1));
  function arc(angle, r) {
    if (angle < .01) return "";
    const [x, y] = spot(angle, r);
    return `M0 ${-r}A${r} ${r} 0 ${angle > Math.PI ? 1 : 0} 1 ${x} ${y}`;
  }
  function wheel(part) {
    const [a, b] = parts[part], at = state.at, one = a(at), two = b(at), end = at === 1, gap = one - two > .02;
    const [x1, y1] = spot(one), [x2, y2] = spot(two), [lx, ly] = spot(one + .42, 92);
    const wedge = end && gap ? `<path class="hw-gap" d="M0 0L${spot(two, R - 9).join(" ")}A${R - 9} ${R - 9} 0 0 1 ${spot(one, R - 9).join(" ")}Z"/><text class="hw-num" x="${lx}" y="${+ly + 10}" text-anchor="middle">15 %</text>` : "";
    return `<svg viewBox="-200 -200 400 370" role="img" aria-label="${word("alt_" + part)}">` +
      `<circle class="hw-rim" r="${R}"/><g class="hw-spokes" transform="rotate(${(one * 180 / Math.PI).toFixed(2)})">` +
      [0, 60, 120].map(d => `<path transform="rotate(${d})" d="M0 -141V141"/>`).join("") + `</g>${wedge}` +
      `<path class="hw-a" d="${arc(one, 172)}"/><path class="hw-b" d="${arc(two, 188)}"/>` +
      `<path class="hw-start" d="M0 -138V-198"/><circle class="hw-hub" r="10"/>` +
      `<circle class="hw-dot" cx="${x1}" cy="${y1}" r="15"/><circle class="hw-ring" cx="${x2}" cy="${y2}" r="23"/></svg>`;
  }
  function draw() {
    for (const v of views) {
      v.picture.innerHTML = wheel(v.part);
      v.says.innerHTML = word("say_" + v.part);
    }
    const key = state.on ? "pause" : "play";
    stop.innerHTML = `<span aria-hidden="true">${state.on ? "❚❚" : "▶"}</span> <span data-i18n="hero.${key}">${word(key)}</span>`;
  }
  let last = 0, asked = 0;
  function run(now) {
    asked = 0;
    if (!state.on || !state.seen || document.hidden) { last = 0; return; }
    const dt = last ? Math.min(.05, (now - last) / 1000) : 0; last = now;
    if (state.at < 1) { state.at = Math.min(1, state.at + dt / DRAW); draw(); }
    else if ((state.hold += dt) > HOLD) { state.hold = 0; state.at = 0; draw(); }
    wake();
  }
  function wake() { if (!asked && state.on && state.seen && !document.hidden) asked = requestAnimationFrame(run); }
  new IntersectionObserver(e => { state.seen = e.at(-1).isIntersecting; wake(); }).observe(host);
  calm.addEventListener("change", () => { if (calm.matches) { Object.assign(state, { on: false, at: 1, hold: 0 }); draw(); } });
  document.addEventListener("visibilitychange", wake);
  new MutationObserver(draw).observe(document.documentElement, { attributeFilter: ["data-lang"] });
  document.addEventListener("DOMContentLoaded", () => { draw(); wake(); });
})();
