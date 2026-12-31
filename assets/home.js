/* The moving figures of the home page: the two wheels, the exam's two springs step by step, and the clips of the six systems. */

/* Figure 1: one wheel, two laws, two starts. Calculated from the two formulas of the theory page: drag g w with g = .2, and its twin
   k w|w| with k and the start fitted to the film (least squares). It runs once when it is first seen, then stands still like a figure
   in the paper until the reader presses Play or moves the slider. The faint marks are earlier moments, as in a strobe photograph. */
(() => {
  const host = document.querySelector("[data-hero]");
  if (!host) return;
  const G = .2, K = .220434, W0 = 1.003963, C = -.000305, R = 150, FLASHES = 6;
  const law = (w, t) => w * (1 - Math.exp(-G * t)) / G;
  const twin = (w, t) => Math.log(1 + K * w * t) / K;
  const calm = matchMedia("(prefers-reduced-motion: reduce)");
  const state = { at: 1, on: false, seen: true, times: 3 };
  const parts = { film: [t => law(1, t), t => C + twin(W0, t)], fast: [t => law(state.times, t), t => twin(state.times, t)] };
  const lang = () => document.documentElement.dataset.lang;
  const share = () => Math.round(100 * (1 - parts.fast[1](1) / parts.fast[0](1)));
  const word = key => SITE.t("hero." + key, lang()).replace("{n}", state.times).replace("{d}", share());
  const DRAW = 2.8;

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
  stop.onclick = () => { state.on = !state.on; if (state.on && state.at >= 1) { state.at = 0; } draw(); wake(); };
  const label = el("label", "hero-speed", bar), name = el("span", "", label), slider = el("input", "", label);
  Object.assign(slider, { type: "range", min: 2, max: 5, step: .5, value: 3 });
  // While the reader drags, both wheels stand at the end of the run, so that the gap opens under the hand.
  slider.oninput = () => { state.times = +slider.value; state.at = 1; state.on = false; draw(); };
  slider.onchange = () => { if (calm.matches) return; state.at = 0; state.on = true; draw(); wake(); };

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
      flashes += `<g opacity="${shade}"><circle class="hw-dot" cx="${ax}" cy="${ay}" r="7"/><circle class="hw-ring" cx="${bx}" cy="${by}" r="12"/></g>`;
    }
    return `<svg viewBox="-190 -190 380 380" role="img" aria-label="${word("alt_" + part)}">` +
      `<circle class="hw-rim" r="${R}"/>${wedge}<g class="hw-spokes" transform="rotate(${(one * 180 / Math.PI).toFixed(2)})">` +
      [0, 60, 120].map(d => `<path transform="rotate(${d})" d="M0 -146V146"/>`).join("") + `</g>` +
      `<path class="hw-a" d="${arc(one, 170)}"/><path class="hw-b" d="${arc(two, 180)}"/>` +
      `<circle class="hw-hub" r="5"/>${flashes}` +
      `<circle class="hw-dot" cx="${x1}" cy="${y1}" r="10"/><circle class="hw-ring" cx="${x2}" cy="${y2}" r="17"/></svg>`;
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
    else { state.on = false; draw(); return; }
    wake();
  }
  function wake() { if (!asked && state.on && state.seen && !document.hidden) asked = requestAnimationFrame(run); }
  let shown = false;
  new IntersectionObserver(e => {
    state.seen = e.at(-1).isIntersecting;
    if (state.seen && !shown) { shown = true; if (!calm.matches) { Object.assign(state, { on: true, at: 0 }); draw(); } }
    wake();
  }, { threshold: .6 }).observe(host);
  calm.addEventListener("change", () => { if (calm.matches) { Object.assign(state, { on: false, at: 1 }); draw(); } });
  document.addEventListener("visibilitychange", wake);
  new MutationObserver(draw).observe(document.documentElement, { attributeFilter: ["data-lang"] });
  document.addEventListener("DOMContentLoaded", () => { draw(); wake(); });
})();

/* The exam's figure: one step for both plots. The whole curves stay faint behind the part already gone.
   It opens at step 32, which both questions score. */
(() => {
  const bar = document.querySelector("[data-steps]");
  if (!bar) return;
  const START = 38, STEP = 6.5, PIXEL = 1.4, LAST = 46, NS = "http://www.w3.org/2000/svg";   // the scales of drawings/exam.html
  const lang = () => document.documentElement.dataset.lang, t = key => SITE.t("hero." + key, lang());
  const plots = [...bar.closest(".diagram").querySelectorAll("svg")].map(svg => {
    const curves = ["ordinary", "stiff"].map(name => {
      const whole = svg.querySelector("polyline." + name), part = whole.cloneNode(), dot = document.createElementNS(NS, "circle");
      dot.setAttribute("class", "now-" + name); dot.setAttribute("r", name === "stiff" ? 4.5 : 7);
      whole.after(part); whole.classList.add("whole");
      return { part, dot, points: whole.getAttribute("points").trim().split(/\s+/).map(p => p.split(",").map(Number)) };
    });
    curves.forEach(c => svg.append(c.dot));
    return { svg, curves, marks: [...svg.querySelectorAll(".scored circle")] };
  });
  let step = 32, fresh = true, on = false, seen = false, last = 0, asked = 0;
  const button = bar.appendChild(document.createElement("button")), label = bar.appendChild(document.createElement("label"));
  const name = label.appendChild(document.createElement("span")), slider = label.appendChild(document.createElement("input"));
  const says = bar.appendChild(document.createElement("p"));
  button.type = "button"; Object.assign(slider, { type: "range", min: 0, max: LAST, step: 1 });
  function draw() {
    const half = Math.floor(step * 2 + .01) / 2, x = START + STEP * half;   // the curves are known at every half step; label, dots and gaps use the same one
    const gaps = plots.map(plot => {
      const ends = plot.curves.map(({ part, dot, points }) => {
        const past = points.filter(p => p[0] <= x + .01), end = past.at(-1);
        part.setAttribute("points", past.map(p => p.join()).join(" "));
        dot.setAttribute("cx", end[0]); dot.setAttribute("cy", end[1]);
        return end[1];
      });
      plot.svg.classList.toggle("running", half < LAST);
      plot.marks.forEach(m => { m.style.visibility = m.cx.baseVal.value <= x + .01 ? "" : "hidden"; });
      return Math.abs(ends[0] - ends[1]) / PIXEL;
    });
    slider.step = on ? .5 : 1; slider.value = half; name.textContent = t("step"); button.textContent = t(on ? "pause" : "play");
    says.innerHTML = t("apart").replace("{n}", half % 1 ? half.toFixed(1) : half).replace("{a}", gaps[0].toFixed(1)).replace("{b}", gaps[1].toFixed(1)) + (half > 32 ? t("beyond") : "");
  }
  function run(now) {
    asked = 0;
    if (!on || !seen || document.hidden) { last = 0; return; }
    if (last) step = Math.min(LAST, step + Math.min(50, now - last) / 90);
    last = now;
    if (step >= LAST) { on = false; last = 0; }
    draw(); wake();
  }
  function wake() { if (!asked && on && seen && !document.hidden) asked = requestAnimationFrame(run); }
  button.onclick = () => { on = !on; if (on && (fresh || step >= LAST)) step = 0; fresh = false; if (!on) step = Math.round(step); draw(); wake(); };
  slider.oninput = () => { on = fresh = false; step = +slider.value; draw(); };
  new IntersectionObserver(e => { seen = e.at(-1).isIntersecting; wake(); }).observe(bar.closest(".diagram"));
  document.addEventListener("visibilitychange", wake);
  new MutationObserver(draw).observe(document.documentElement, { attributeFilter: ["data-lang"] });
  document.addEventListener("DOMContentLoaded", draw);
})();

/* The six systems: a picture chooses the system, triple.js runs its three clips on one clock, one sentence says how far apart the marks are. */
(() => {
  const group = document.querySelector("[data-triple]");
  if (!group) return;
  const lang = () => document.documentElement.dataset.lang, media = document.body.dataset.root + "assets/media/scenes/";
  const line = document.querySelector("[data-gap]"), said = document.querySelector("[data-gap-said]");
  group.querySelectorAll("video").forEach(video => { video.autoplay = false; });   // the shared player starts them
  let at = 0;
  function words() {
    const row = SITE.clipGaps[group.dataset.triple], i = Math.min(row.length - 1, Math.max(0, Math.round(at * 2)));
    return SITE.t(row[i] === 0 ? "hero.gap0" : row[i] < .1 ? "hero.gapSmall" : "hero.gap", lang()).replace("{n}", i / 2).replace("{d}", row[i].toFixed(1));
  }
  function show() { const text = words(); if (line.innerHTML !== text) line.innerHTML = text; }
  SITE.onClipStep = (scene, step) => { at = step; show(); };
  group.addEventListener("clipchange", e => { at = e.detail.step; if (!e.detail.running) said.innerHTML = words(); });
  new MutationObserver(show).observe(document.documentElement, { attributeFilter: ["data-lang"] });
  const picker = document.querySelector(".picker");
  picker.addEventListener("click", event => {
    const choice = event.target.closest("[data-scene]");
    if (!choice || choice.dataset.scene === group.dataset.triple) return;
    const scene = choice.dataset.scene;
    picker.querySelectorAll("button").forEach(b => b.setAttribute("aria-pressed", b === choice));
    group.dataset.triple = scene;
    group.querySelectorAll("[data-law]").forEach(figure => {
      const video = figure.querySelector("video"), caption = figure.querySelector("figcaption");
      const key = "law." + scene + "." + figure.dataset.law, name = media + scene + "_" + figure.dataset.law;
      caption.dataset.i18n = video.dataset.i18nAria = key;
      caption.textContent = SITE.t(key, lang());
      video.setAttribute("aria-label", caption.textContent);
      video.poster = name + ".jpg"; video.src = name + ".mp4";
    });
    SITE.triple.refresh(group);
  });
})();
