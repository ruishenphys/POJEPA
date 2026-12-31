/* The first picture of the site: one painted wheel, two laws, two starts side by side.
   Calculated from the two formulas of the theory page: resistance g w with g = .2, and its twin k w|w|
   with k and the start fitted to the film (least squares). Both wheels run for the same length of time.
   The reader sets the start of the second wheel. The faint marks are earlier moments, as in a strobe photograph. */
(() => {
  const host = document.querySelector("[data-hero]");
  if (!host) return;
  const G = .2, K = .220434, W0 = 1.003963, C = -.000305, R = 150, FLASHES = 6;
  const law = (w, t) => w * (1 - Math.exp(-G * t)) / G;
  const twin = (w, t) => Math.log(1 + K * w * t) / K;
  const calm = matchMedia("(prefers-reduced-motion: reduce)");
  const state = { at: calm.matches ? 1 : 0, hold: 0, on: !calm.matches, seen: true, times: 3 };
  const parts = { film: [t => law(1, t), t => C + twin(W0, t)], fast: [t => law(state.times, t), t => twin(state.times, t)] };
  const lang = () => document.documentElement.dataset.lang;
  const share = () => Math.round(100 * (1 - parts.fast[1](1) / parts.fast[0](1)));
  const word = key => SITE.t("hero." + key, lang()).replace("{n}", state.times).replace("{d}", share());
  const DRAW = 2.8, HOLD = 4.2;

  const el = (tag, cls, parent) => { const e = document.createElement(tag); e.className = cls; parent.append(e); return e; };
  const pair = el("div", "hero-pair", host);
  const views = Object.keys(parts).map(part => {
    const box = el("figure", "hero-one is-" + part, pair);
    const top = el("figcaption", "hero-top", box);
    const picture = el("div", "hero-wheel", box), says = el("p", "hero-says", box);
    return { part, top, picture, says };
  });
  const bar = el("div", "hero-bar", host);
  const stop = el("button", "hero-stop", bar);
  stop.type = "button";
  stop.onclick = () => { state.on = !state.on; if (state.on && state.at >= 1) { state.at = 0; state.hold = 0; } draw(); wake(); };
  const label = el("label", "hero-speed", bar), name = el("span", "", label), slider = el("input", "", label);
  Object.assign(slider, { type: "range", min: 2, max: 5, step: .5, value: 3 });
  // While the reader drags, both wheels stand at the end of the run, so that the gap opens under the hand.
  slider.oninput = () => { state.times = +slider.value; state.at = 1; state.hold = 0; state.on = false; draw(); };
  slider.onchange = () => { if (calm.matches) return; state.at = 0; state.hold = 0; state.on = true; draw(); wake(); };

  const spot = (angle, r = R) => [Math.sin(angle) * r, -Math.cos(angle) * r].map(v => v.toFixed(1));
  function arc(angle, r) {
    if (angle < .01) return "";
    const [x, y] = spot(angle, r);
    return `M0 ${-r}A${r} ${r} 0 ${angle > Math.PI ? 1 : 0} 1 ${x} ${y}`;
  }
  function wheel(part) {
    const [a, b] = parts[part], at = state.at, one = a(at), two = b(at), gap = one - two > .02;
    const [x1, y1] = spot(one), [x2, y2] = spot(two);
    const wedge = gap ? `<path class="hw-gap" d="M0 0L${spot(two, R).join(" ")}A${R} ${R} 0 0 1 ${spot(one, R).join(" ")}Z"/>` : "";
    let flashes = "";
    for (let i = 0; i < FLASHES && i / FLASHES < at; i++) {
      const [ax, ay] = spot(a(i / FLASHES)), [bx, by] = spot(b(i / FLASHES)), shade = (.18 + .4 * i / FLASHES).toFixed(2);
      flashes += `<g opacity="${shade}"><circle class="hw-dot" cx="${ax}" cy="${ay}" r="11"/><circle class="hw-ring" cx="${bx}" cy="${by}" r="18"/></g>`;
    }
    return `<svg viewBox="-196 -196 392 392" role="img" aria-label="${word("alt_" + part)}">` +
      `<circle class="hw-rim" r="${R}"/>${wedge}<g class="hw-spokes" transform="rotate(${(one * 180 / Math.PI).toFixed(2)})">` +
      [0, 60, 120].map(d => `<path transform="rotate(${d})" d="M0 -146V146"/>`).join("") + `</g>` +
      `<path class="hw-a" d="${arc(one, 176)}"/><path class="hw-b" d="${arc(two, 190)}"/>` +
      `<circle class="hw-hub" r="11"/>${flashes}` +
      `<circle class="hw-dot" cx="${x1}" cy="${y1}" r="15"/><circle class="hw-ring" cx="${x2}" cy="${y2}" r="24"/></svg>`;
  }
  function draw() {
    for (const v of views) {
      v.top.textContent = word(v.part);
      v.picture.innerHTML = wheel(v.part);
      v.says.innerHTML = word("say_" + v.part);
    }
    const key = state.on ? "pause" : "play";
    stop.dataset.i18n = "hero." + key; stop.textContent = word(key);
    name.textContent = word("speed"); slider.setAttribute("aria-valuetext", word("fast"));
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
