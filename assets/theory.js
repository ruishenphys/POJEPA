/* Interactive drawings of the question and the theory. Everything is calculated here from the formulas named beside
   each drawing; no film, no model and no result is involved. A host is <div data-widget="NAME">. Words come from the
   i18n files (th.*); a drawing is made again when the language, the width or a control changes. */
(() => {
  const html = document.documentElement;
  const t = (key, values = {}) => (SITE.t("th." + key, html.dataset.lang) || "").replace(/\{(\w+)\}/g, (_, k) => values[k]);
  const range = (a, b, n) => Array.from({length: n + 1}, (_, i) => a + (b - a) * i / n);
  const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
  const line = (points, sx, sy) => "M" + points.map(([x, y]) => sx(x).toFixed(1) + "," + sy(y).toFixed(1)).join("L");
  const scale = (a, b, p, q) => x => p + (x - a) * (q - p) / (b - a);
  const text = (x, y, words, more = "") => `<text x="${x}" y="${y}" ${more}>${words}</text>`;
  const calm = matchMedia("(prefers-reduced-motion: reduce)");

  function svg(W, H, label, body, cls = "") {
    return `<svg viewBox="0 0 ${W} ${H}" class="${cls}" role="img" aria-label="${label}">${body}</svg>`;
  }
  function make(tag, cls, parent, key) {
    const el = document.createElement(tag);
    if (cls) el.className = cls;
    if (key) { el.dataset.i18n = "th." + key; el.innerHTML = t(key); }
    if (parent) parent.append(el);
    return el;
  }
  /* A labelled slider. show(value) gives the words beside it. */
  function slider(parent, key, min, max, step, value, show, change) {
    const box = make("label", "w-slider", parent);
    make("span", "", box, key);
    const out = make("output", "", box);
    const input = make("input", "", box);
    Object.assign(input, {type: "range", min, max, step});
    input.value = value;
    const words = () => { out.textContent = show(+input.value); input.setAttribute("aria-valuetext", out.textContent); input.setAttribute("aria-label", t(key)); };
    input.addEventListener("input", () => { words(); change(+input.value); });
    return {box, input, words, get value() { return +input.value; }, set value(v) { input.value = v; words(); }};
  }
  function choice(parent, keys, first, change) {
    const row = make("div", "w-choice", parent);
    row.setAttribute("role", "group");
    const buttons = keys.map(key => {
      const b = make("button", "", row, key);
      b.type = "button";
      b.setAttribute("aria-pressed", key === first);
      b.addEventListener("click", () => {
        buttons.forEach(o => o.setAttribute("aria-pressed", o === b));
        change(key);
      });
      return b;
    });
    return row;
  }
  function say(parent) {
    const p = make("p", "w-say", parent);
    p.setAttribute("role", "status");
    /* a live sentence is written only when it changes, not on every frame of a replay */
    let now = "";
    Object.defineProperty(p, "said", {set(html) { if (html !== now) p.innerHTML = now = html; }});
    return p;
  }
  const signed = (x, digits = 0) => x.toFixed(digits).replace("-", "−");

  /* ---------- 1. Twin laws: one wheel, two laws ---------- */
  function twins(host) {
    const G = .2, K = .220434, W0 = 1.003963, C = -.000305;   // least squares fit of the square law to one film
    const drag = (w, time) => w * (1 - Math.exp(-G * time)) / G;
    const twin = (w, time, start = 0) => start + Math.log(1 + K * w * time) / K;
    const first = location.hash === "#faster" ? "fast" : "film";
    const state = {mode: first, length: 8, speed: 3, at: 1, playing: false};
    const modes = choice(host, ["tw_film", "tw_on", "tw_fast"], "tw_" + first, key => {
      state.mode = key.slice(3); state.at = calm.matches ? 1 : 0; state.playing = !calm.matches; arrange(); wake(); moment.value = 1;
    });
    modes.dataset.i18nAria = "th.tw_choose"; modes.setAttribute("aria-label", t("tw_choose"));
    const controls = make("div", "w-controls", host);
    const long = slider(controls, "tw_long", 1, 8, 1, 8, v => t(v === 1 ? "length1" : "lengths", {n: v}), v => { state.length = v; hold(); });
    const fast = slider(controls, "tw_speed", 1, 4, .25, 3, v => "× " + v, v => { state.speed = v; hold(); });
    const stage = make("div", "w-twins", host);
    const dial = make("div", "w-dial", stage), plot = make("div", "w-plot", stage);
    const words = say(host);
    const foot = make("div", "w-foot", host);
    const again = make("button", "w-play", foot, "replay");
    again.type = "button";
    again.addEventListener("click", () => { state.at = 0; state.playing = true; wake(); });
    const try3 = make("button", "w-play w-try", foot, "tw_try");
    try3.type = "button";
    try3.addEventListener("click", () => { fast.value = state.speed = 3; modes.lastElementChild.click(); modes.lastElementChild.focus(); });
    const moment = slider(foot, "time", 0, 1, .05, 1, v => Math.round(v * 100) + " %", v => { state.at = v; state.playing = false; draw(); });
    /* a changed number keeps the chosen moment where the reader steps through time by hand */
    function hold() { state.at = calm.matches ? moment.value : 1; state.playing = false; draw(); }
    const calmer = () => { again.hidden = calm.matches; moment.box.hidden = !calm.matches; };
    calm.addEventListener("change", calmer); calmer();
    const key = make("div", "w-key", foot);
    make("span", "k-true", key, "tw_a"); make("span", "k-twin", key, "tw_b");

    function arrange() { long.box.hidden = state.mode !== "on"; fast.box.hidden = state.mode !== "fast"; try3.hidden = state.mode === "fast"; draw(); }
    function now() {
      const end = state.mode === "on" ? state.length : 1, w = state.mode === "fast" ? state.speed : 1;
      const a = x => drag(w, x), b = state.mode === "fast" ? x => twin(w, x) : x => twin(W0, x, C);
      return {end, a, b};
    }
    function draw() {
      long.words(); fast.words(); moment.words();
      const {end, a, b} = now(), at = state.at * end;
      const hand = (angle, cls) => `<g transform="rotate(${(angle * 180 / Math.PI).toFixed(2)})"><path class="${cls}" d="M0 0V-70"/><circle class="${cls} tip" cy="-70" r="7"/></g>`;
      dial.innerHTML = svg(200, 200, t("tw_dial"), `<g transform="translate(100 100)"><circle class="w-rim" r="88"/>` +
        range(0, 330, 11).map(d => `<path class="w-tick" transform="rotate(${d})" d="M0 -88V-81"/>`).join("") +
        hand(a(at), "s-true") + hand(b(at), "s-twin") + `<circle class="w-hub" r="5"/></g>`);
      const W = Math.max(280, plot.clientWidth), H = 250, top = Math.max(a(end), b(end)) * 1.08, step = top > 2.5 ? 1 : top > 1.2 ? .5 : .25;
      const right = W - (state.mode === "film" ? 14 : 62), x = scale(0, end, 58, right), y = scale(0, top, H - 38, 16);
      const xs = range(0, end, 120), upto = xs.filter(v => v <= at + 1e-9);
      const film = state.mode === "fast" ? "" : `<rect class="w-film" x="${x(0)}" y="12" width="${x(1) - x(0)}" height="${H - 50}"/>` +
        (x(1) - x(0) > 60 ? text(x(0) + 6, 28, t("tw_seen"), 'class="soft"') : "");
      const marks = range(0, end, end > 1 ? end : 2).filter(v => end < 5 || v === end || (v % 2 === 0 && v < end - (W < 420 ? 1 : 0))).map(v => text(x(v), H - 20, v, 'text-anchor="middle"')).join("");
      const gap = Math.abs(a(end) - b(end)) / a(end) * 100, share = gap < 3 ? gap.toFixed(1) : Math.round(gap);
      const bracket = at === end && gap >= 2 ? `<path class="w-gap" d="M${x(end) + 5} ${y(a(end))}V${y(b(end))}"/>` + text(x(end) + 12, (y(a(end)) + y(b(end))) / 2 + 6, share + " %", 'class="w-gap-num"') : "";
      plot.innerHTML = svg(W, H, t("tw_plot"), film + `<path class="w-axis" d="M58 12V${H - 38}H${right}"/>` + marks +
        range(0, Math.floor(top / step) * step, Math.floor(top / step)).map(v => text(50, y(v) + 5, v, 'text-anchor="end"')).join("") +
        text(x(end), H - 3, t("tw_x"), 'text-anchor="end" class="soft"') + text(14, H / 2, t("tw_y"), `text-anchor="middle" class="soft" transform="rotate(-90 14 ${H / 2})"`) +
        `<path class="w-ghost" d="${line(xs.map(v => [v, a(v)]), x, y)}"/><path class="w-ghost" d="${line(xs.map(v => [v, b(v)]), x, y)}"/>` +
        `<path class="s-true" d="${line(upto.map(v => [v, a(v)]), x, y)}"/><path class="s-twin" d="${line(upto.map(v => [v, b(v)]), x, y)}"/>` + bracket);
      words.said = state.mode === "film" ? t("tw_say_film") :
        t(state.mode === "on" ? (state.length === 1 ? "tw_say_on1" : "tw_say_on") : state.speed === 1 ? "tw_say_fast1" : "tw_say_fast", {n: state.length, s: state.speed, d: share});
    }
    let last;
    function run(time) {
      if (!state.playing) return;
      const passed = Math.min(.05, (time - (last || time)) / 1000); last = time;
      state.at = calm.matches ? 1 : Math.min(1, state.at + passed / (state.mode === "on" ? 1.5 + state.length / 2 : 1.8));
      if (state.at === 1) state.playing = false;
      draw();
      if (state.playing) requestAnimationFrame(run);
    }
    function wake() { last = 0; requestAnimationFrame(run); }
    arrange();
    return draw;
  }

  /* ---------- 2. The three places where learning a law can break ---------- */
  function gates(host) {
    const on = {data: false, model: true, exam: true};
    make("p", "w-set", host, "g_set");
    const row = make("div", "w-gates", host);
    const cells = {};
    for (const name of ["data", "model", "exam"]) {
      const cell = make("div", "w-gate", row);
      make("h4", "", cell, "g_" + name);
      cells[name] = {pic: make("div", "w-pic", cell), words: make("p", "", cell)};
      const b = make("button", "w-switch", cell);
      b.type = "button"; b.setAttribute("role", "switch");
      b.addEventListener("click", () => { on[name] = !on[name]; draw(); });
      cells[name].button = b;
    }
    const marks = make("div", "w-marks", host), words = say(host);
    const arc = f => line(range(0, 1, 30).map(v => [v, f(v)]), scale(0, 1, 16, 184), scale(0, 1, 96, 14));
    function draw() {
      for (const name in on) {
        const c = cells[name];
        c.button.setAttribute("aria-checked", on[name]);
        c.button.textContent = t(on[name] ? "g_fixed" : "g_broken");
        c.button.setAttribute("aria-label", t("g_" + name) + ": " + c.button.textContent);
        c.words.textContent = t("g_" + name + (on[name] ? "_on" : "_off"));
        c.pic.parentElement.classList.toggle("is-off", !on[name]);
      }
      const both = !on.data;      // the films leave two laws open
      const axes = `<path class="w-axis" d="M16 10V96H186"/>` + text(20, 14, t("g_pos"), 'class="soft"') + text(186, 111, t("time"), 'text-anchor="end" class="soft"');
      cells.data.pic.innerHTML = svg(200, 114, t("g_data"), axes + (on.data
        ? `<path class="s-true" d="${arc(v => .95 * v ** .6)}"/><path class="s-twin" d="${arc(v => .55 * v ** .5)}"/>`
        : `<path class="s-true" d="${arc(v => .8 * v ** .7)}"/><path class="s-twin" d="${arc(v => .8 * v ** .7 + .012)}"/>`));
      const box = (x, cls, label, w) => `<rect class="${cls}" x="${x}" y="34" width="${w}" height="42" rx="6"/>` + text(x + w / 2, 60, label, 'text-anchor="middle"');
      cells.model.pic.innerHTML = svg(200, 114, t("g_model"), on.model
        ? box(4, "w-plain", t("g_film"), 46) + `<path class="w-arrow" d="M53 55h11l-5 -4m5 4-5 4"/>` + box(67, "w-law", t("g_law"), 46) + `<path class="w-arrow" d="M116 55h12l-5 -4m5 4-5 4"/>` + box(132, "w-plain", t("g_forecast"), 64)
        : box(4, "w-plain", t("g_film"), 58) + `<path class="w-arrow" d="M66 55h62l-5 -4m5 4-5 4"/>` + box(132, "w-plain", t("g_forecast"), 64));
      cells.exam.pic.innerHTML = svg(200, 114, t("g_exam"), axes + `<path class="w-cut" d="M100 20V96"/>` + text(100, 111, t("g_stop"), 'text-anchor="middle" class="soft"') + (on.exam
        ? `<path class="s-true" d="${arc(v => v < .5 ? .8 * v : .4 + (v - .5) * 1.1)}"/><path class="s-twin" d="${arc(v => v < .5 ? .8 * v + .012 : .4 - (v - .5) * .35)}"/>`
        : `<path class="s-true" d="${arc(v => .8 * v)}"/><path class="s-twin" d="${arc(v => .8 * v + .015)}"/>`));
      const mark = (key, state) => `<div class="w-mark m-${state}"><span>${t(key)}</span><b>${t("g_m_" + state)}</b></div>`;
      const learner = !on.exam || (on.model && !both) ? "good" : "luck";
      marks.innerHTML = mark("g_copier", on.exam ? "bad" : "good") + mark("g_learner", learner) +
        mark("g_apart", !on.exam ? "no" : learner === "good" ? "yes" : "both");
      /* one sentence: the first broken place in the order films, model, exam */
      const broken = ["data", "model", "exam"].filter(n => !on[n]);
      words.said = broken.length ? t("g_say_" + broken[0]) + (broken.length > 1 ? " " + t("g_say_more") : "") : t("g_say_all");
    }
    draw();
    return draw;
  }

  /* ---------- 3. Result 1: a missing force leaves evidence ---------- */
  function evidence(host) {
    const m = 2, own = D => m / 2 * Math.log(1 + D * D / m), shared = D => .5 * D * D / (1 + D * D / m);
    const controls = make("div", "w-controls", host);
    const force = slider(controls, "ev_force", 0, 10, .5, 4, v => signed(v, 1), () => draw());
    const stage = make("div", "w-two", host);
    const side = make("div", "", stage), left = make("div", "w-plot", side), other = make("div", "", stage), right = make("div", "w-plot", other), words = say(host);
    const band = make("p", "w-key w-under", side);
    make("span", "k-dot", band, "ev_dot"); make("span", "k-band", band, "ev_band");
    const jitter = [.4, -.7, .2, .9, -.3, -.8, .5, .1, -.5, .7, -.2, .3, -.9, .6, 0, -.4, .8];
    function draw() {
      force.words();
      const D = force.value, W = Math.max(280, left.clientWidth), H = 220, wide = Math.sqrt(1 + D * D / m);
      const x = scale(0, 1, 46, W - 14), y = scale(-13, 13, H - 20, 26);
      const bend = v => D * (6 * v * v - 6 * v + 1);
      left.innerHTML = svg(W, H, t("ev_left"), `<rect class="w-noise" x="46" width="${W - 60}" y="${y(wide)}" height="${y(-wide) - y(wide)}"/>` +
        `<path class="w-axis" d="M46 ${y(12)}V${y(-12)}"/><path class="s-twin" d="M46 ${y(0)}H${W - 14}"/><path class="s-true thin" d="${line(range(0, 1, 60).map(v => [v, bend(v)]), x, y)}"/>` +
        jitter.map((j, i) => `<circle class="w-dot" r="3.5" cx="${x(i / 16).toFixed(1)}" cy="${y(bend(i / 16) + j).toFixed(1)}"/>`).join("") +
        [-10, 0, 10].map(v => text(40, y(v) + 5, signed(v), 'text-anchor="end"')).join("") + text(8, 16, t("ev_gap"), 'class="soft"') + text(W - 14, H - 3, t("time"), 'text-anchor="end" class="soft"'));
      const V = Math.max(280, right.clientWidth), u = scale(0, 10, 40, V - 16), w = scale(0, 4.4, H - 38, 14), all = range(0, 10, 100);
      right.innerHTML = svg(V, H, t("ev_right"), `<path class="w-axis" d="M40 10V${H - 38}H${V - 16}"/><path class="w-cut" d="M40 ${w(1)}H${V - 16}"/>` +
        [0, 1, 2, 3, 4].map(v => text(32, w(v) + 5, v, 'text-anchor="end"')).join("") + [0, 5, 10].map(v => text(u(v), H - 19, v, 'text-anchor="middle"')).join("") +
        text(V - 16, H - 3, t("ev_x"), 'text-anchor="end" class="soft"') + text(48, 20, t("ev_y"), 'class="soft"') +
        `<path class="s-true" d="${line(all.map(v => [v, own(v)]), u, w)}"/><path class="s-twin" d="${line(all.map(v => [v, shared(v)]), u, w)}"/>` +
        `<circle class="w-now" r="6" cx="${u(D)}" cy="${w(own(D))}"/><circle class="w-now twin" r="6" cx="${u(D)}" cy="${w(shared(D))}"/>` +
        text(V - 20, w(1) - 10, t("ev_cap"), 'text-anchor="end" class="soft"'));
      words.said = t(D ? "ev_say" : "ev_say0", {w: wide.toFixed(1), a: own(D).toFixed(2), b: shared(D).toFixed(2)});
    }
    const key = make("p", "w-key w-under", other);
    make("span", "k-true", key, "ev_a"); make("span", "k-twin", key, "ev_b");
    draw();
    return draw;
  }

  /* ---------- 4. Result 2: noise forgets the object, a force does not ---------- */
  function memory(host) {
    /* Bends drawn at random: one fixed bend plus small errors, against errors alone of the same typical size. */
    const SIZE = .8, SMALL = .1;
    let deck = 104, force, noise;
    function deal() {
      let state = deck * 7919 + 17;
      const flat = () => (state = (state * 48271) % 2147483647) / 2147483647;
      const normal = () => Math.sqrt(-2 * Math.log(flat() + 1e-12)) * Math.cos(2 * Math.PI * flat());
      const list = (centre, width) => Array.from({length: 6}, () => clamp(centre + width * normal(), -1.9, 1.9));
      for (let i = 0; i < 5; i++) flat();
      force = list(SIZE, SMALL); noise = list(0, SIZE);
    }
    deal();
    const controls = make("div", "w-controls", host);
    const films = slider(controls, "me_films", 1, 6, 1, 3, v => String(v), () => draw());
    const again = make("button", "w-play", controls, "me_again");
    again.type = "button";
    again.addEventListener("click", () => { deck += 1; deal(); first.hidden = true; draw(); });
    const first = make("p", "small muted", host, "me_first");
    const rows = ["force", "noise"].map(kind => {
      const row = make("div", "w-row", host);
      make("h4", "", row, "me_" + kind);
      return {kind, list: make("div", "w-films", row), sum: make("div", "w-sum", row)};
    });
    const words = say(host);
    function draw() {
      films.words();
      const n = films.value, count = {};
      for (const {kind, list, sum} of rows) {
        const bends = kind === "force" ? force : noise, cls = kind === "force" ? "s-true" : "s-twin";
        const x = scale(0, 1, 8, 92), y = scale(-1.9, 1.9, 66, 4);
        list.innerHTML = bends.map((b, i) => i < n ? svg(100, 70, t("me_film", {n: i + 1, v: signed(b, 1)}),
          `<path class="w-cut" d="M8 35H92"/><path class="${cls}" d="${line(range(0, 1, 30).map(v => [v, b * (6 * v * v - 6 * v + 1) * .9]), x, y)}"/>`)
          : `<svg viewBox="0 0 100 70" class="is-empty" aria-hidden="true"><path class="w-cut" d="M8 35H92"/></svg>`).join("");
        const u = scale(-2, 2, 24, 266);
        const seen = bends.slice(0, n), right = seen.filter(b => b > 0).length;
        count[kind] = right;
        const row = i => 14 + 13 * i, foot = row(6);
        sum.innerHTML = svg(290, foot + 36, t("me_sum", {n, l: n - right, r: right}), `<path class="w-axis" d="M10 ${foot}H280M145 6V${foot + 5}"/>` +
          seen.map((b, i) => text(4, row(i) + 5, i + 1, 'class="soft"') + `<path class="w-row-line" d="M20 ${row(i)}H280"/><circle class="w-now ${kind === "force" ? "" : "twin"}" r="5.5" cx="${u(b).toFixed(1)}" cy="${row(i)}"/>`).join("") +
          text(145, foot + 18, "0", 'text-anchor="middle"') + text(145, foot + 34, t("me_axis"), 'text-anchor="middle" class="soft"'));
      }
      words.said = t(n === 1 ? "me_say1" : n < 4 ? "me_say2" : "me_say4", {n}) + " " + t("me_count", {n, a: count.force, b: count.noise});
    }
    draw();
    return draw;
  }

  /* ---------- 5. Result 3: what a hidden push can disguise ---------- */
  function disguise(host) {
    const G = 2.2, N = 96, truth = v => Math.exp(-G * v), xs = range(0, 1, N);
    const controls = make("div", "w-controls", host);
    const free = slider(controls, "di_free", 1, 9, 1, 2, v => v === 9 ? t("di_any") : t(v === 1 ? "di_n1" : "di_n", {n: v}), () => draw());
    const stage = make("div", "w-two", host);
    const left = make("div", "w-plot", stage), right = make("div", "w-plot", stage), words = say(host);
    /* Speed under k equal stretches of constant force: straight pieces, joined. Least squares in the k+1 joints. */
    function fit(k) {
      const A = Array.from({length: k + 1}, () => Array(k + 2).fill(0));
      for (const v of xs) {
        const j = Math.min(k - 1, Math.floor(v * k)), f = v * k - j, h = [[j, 1 - f], [j + 1, f]];
        for (const [r, a] of h) { for (const [c, b] of h) A[r][c] += a * b; A[r][k + 1] += a * truth(v); }
      }
      for (let i = 0; i <= k; i++) for (let r = 0; r <= k; r++) if (r !== i) {
        const q = A[r][i] / A[i][i];
        for (let c = i; c <= k + 1; c++) A[r][c] -= q * A[i][c];
      }
      return A.map((r, i) => r[k + 1] / r[i]);
    }
    function draw() {
      free.words();
      const k = free.value, any = k === 9, joints = any ? null : fit(k);
      const speed = any ? truth : v => { const j = Math.min(k - 1, Math.floor(v * k)); return joints[j] + (v * k - j) * (joints[j + 1] - joints[j]); };
      const push = any ? v => -G * truth(v) : v => { const j = Math.min(k - 1, Math.floor(v * k)); return (joints[j + 1] - joints[j]) * k; };
      const worst = xs.reduce((best, v) => Math.abs(speed(v) - truth(v)) > Math.abs(speed(best) - truth(best)) ? v : best, 0);
      const miss = Math.abs(speed(worst) - truth(worst)) * 100;
      const W = Math.max(280, left.clientWidth), H = 210, low = 100, tall = .22, x = scale(0, 1, 44, W - 14), y = scale(0, 1.12, H - 24, 26), z = scale(-tall, tall, H + low - 4, H + 22);
      left.innerHTML = svg(W, H + low, t("di_left"), `<path class="w-axis" d="M44 26V${H - 24}H${W - 14}M44 ${y(1).toFixed(1)}h-5"/>` + [0, 1].map(v => text(35, y(v) + 5, v, 'text-anchor="end"')).join("") + text(8, 16, t("di_speed"), 'class="soft"') + text(W - 14, H - 6, t("time"), 'text-anchor="end" class="soft"') +
        `<path class="s-true" d="${line(xs.map(v => [v, truth(v)]), x, y)}"/><path class="s-twin" d="${line(xs.map(v => [v, speed(v)]), x, y)}"/>` +
        `<circle class="w-now" r="5" cx="${x(0)}" cy="${y(truth(0))}"/><circle class="w-now twin" r="5" cx="${x(0)}" cy="${y(speed(0))}"/>` +
        `<path class="w-axis" d="M44 ${z(.2)}V${z(-.2)}"/><path class="w-cut" d="M44 ${z(0)}H${W - 14}"/>` + [-20, 0, 20].map(v => text(38, z(v / 100) + 5, signed(v), 'text-anchor="end"')).join("") + text(8, H + 10, t("di_gap"), 'class="soft"') + (any ? "" : text(x(worst) + (worst > .8 ? -9 : 11), z(speed(worst) - truth(worst)) + (speed(worst) < truth(worst) && miss < 10 ? 15 : speed(worst) < truth(worst) ? 5 : -7), (speed(worst) < truth(worst) ? "−" : "") + miss.toFixed(miss < 1 ? 1 : 0) + " %", `text-anchor="${worst > .8 ? "end" : "start"}" class="w-gap-num"`)) + `<path class="s-twin solid" d="${line(xs.map(v => [v, speed(v) - truth(v)]), x, z)}"/>` +
        (any ? "" : `<path class="w-gap" d="M${x(worst) + (worst ? 0 : 2)} ${z(0)}V${z(speed(worst) - truth(worst))}"/><circle class="w-now twin" r="4.5" cx="${x(worst) + (worst ? 0 : 2)}" cy="${z(speed(worst) - truth(worst))}"/>`));
      /* constant pushes jump upright at each joint */
      const steps = any ? xs.map(v => [v, push(v)]) : range(0, k - 1, k - 1 || 1).slice(0, k).flatMap(j => [[j / k, (joints[j + 1] - joints[j]) * k], [(j + 1) / k, (joints[j + 1] - joints[j]) * k]]);
      const V = Math.max(280, right.clientWidth), u = scale(0, 1, 36, V - 14), w = scale(-2.4, 0, H - 24, 40);
      right.innerHTML = svg(V, H, t("di_right"), `<path class="w-axis" d="M36 40H${V - 14}M36 40V${w(-2.4)}"/>` + [0, -1, -2].map(v => text(30, w(v) + 5, signed(v), 'text-anchor="end"')).join("") + text(8, 16, t("di_push"), 'class="soft"') + text(V - 14, H - 6, t("time"), 'text-anchor="end" class="soft"') +
        `<path class="s-twin solid" d="${line(steps, u, w)}"/>`);
      words.said = any ? t("di_say_any") : t("di_say", {n: k, d: miss.toFixed(miss < 1 ? 1 : 0)});
    }
    const key = make("div", "w-key", host);
    make("span", "k-true", key, "di_a"); make("span", "k-twin", key, "di_b");
    draw();
    return draw;
  }

  /* ---------- 6. Result 4: the true law stays among the open ones ---------- */
  /* [loss, answer] of five laws for start speeds 1.0, 1.1, ... 4.0 of the second film; tools/figures/open_laws.py */
  const OPEN = [[[0.01,3.909],[0.0,3.813],[0.0,3.625],[0.0,3.306],[0.01,2.868]],[[0.09,3.905],[0.02,3.808],[0.0,3.625],[0.02,3.321],[0.09,2.909]],[[0.33,3.9],[0.08,3.803],[0.0,3.625],[0.08,3.338],[0.31,2.955]],[[0.72,3.896],[0.18,3.798],[0.0,3.625],[0.17,3.355],[0.63,3.002]],[[1.27,3.891],[0.31,3.793],[0.0,3.625],[0.28,3.372],[1.03,3.05]],[[1.98,3.887],[0.48,3.788],[0.0,3.625],[0.41,3.389],[1.48,3.096]],[[2.85,3.882],[0.68,3.783],[0.0,3.625],[0.56,3.405],[1.94,3.139]],[[3.87,3.878],[0.92,3.777],[0.0,3.625],[0.71,3.421],[2.4,3.179]],[[5.05,3.873],[1.18,3.772],[0.0,3.625],[0.88,3.435],[2.86,3.216]],[[6.39,3.869],[1.48,3.767],[0.0,3.625],[1.04,3.449],[3.3,3.251]],[[7.89,3.864],[1.8,3.762],[0.0,3.625],[1.21,3.462],[3.73,3.283]],[[9.54,3.86],[2.15,3.757],[0.0,3.625],[1.37,3.474],[4.14,3.312]],[[11.35,3.855],[2.53,3.752],[0.0,3.625],[1.53,3.486],[4.52,3.339]],[[13.32,3.851],[2.93,3.747],[0.0,3.625],[1.69,3.497],[4.89,3.364]],[[15.45,3.846],[3.35,3.742],[0.0,3.625],[1.85,3.507],[5.23,3.387]],[[17.73,3.842],[3.8,3.737],[0.0,3.625],[2.01,3.517],[5.56,3.409]],[[20.17,3.837],[4.27,3.732],[0.0,3.625],[2.16,3.526],[5.87,3.429]],[[22.77,3.832],[4.75,3.727],[0.0,3.625],[2.3,3.534],[6.17,3.448]],[[25.53,3.828],[5.26,3.722],[0.0,3.625],[2.45,3.542],[6.44,3.465]],[[28.44,3.823],[5.78,3.717],[0.0,3.625],[2.59,3.55],[6.71,3.481]],[[31.51,3.819],[6.33,3.712],[0.0,3.625],[2.72,3.557],[6.96,3.497]],[[34.74,3.814],[6.88,3.708],[0.0,3.625],[2.85,3.564],[7.2,3.511]],[[38.13,3.81],[7.46,3.703],[0.0,3.625],[2.98,3.571],[7.42,3.525]],[[41.67,3.805],[8.05,3.698],[0.0,3.625],[3.11,3.577],[7.64,3.538]],[[45.37,3.801],[8.66,3.694],[0.0,3.625],[3.23,3.583],[7.85,3.55]],[[49.23,3.796],[9.28,3.689],[0.0,3.625],[3.35,3.589],[8.04,3.561]],[[53.24,3.792],[9.91,3.685],[0.0,3.625],[3.46,3.595],[8.23,3.572]],[[57.41,3.787],[10.56,3.68],[0.0,3.625],[3.58,3.6],[8.41,3.583]],[[61.74,3.783],[11.22,3.676],[0.0,3.625],[3.68,3.605],[8.58,3.593]],[[66.23,3.778],[11.89,3.671],[0.0,3.625],[3.79,3.61],[8.74,3.602]],[[70.88,3.774],[12.58,3.667],[0.0,3.625],[3.89,3.615],[8.9,3.611]]];
  function open(host) {
    const limit = Math.log(20), names = ["op_0", "op_1", "op_2", "op_3", "op_4"];
    const controls = make("div", "w-controls", host);
    const fast = slider(controls, "op_speed", 1, 4, .1, 2, v => "× " + v.toFixed(1), () => draw());
    const stage = make("div", "w-two", host);
    const list = make("div", "w-laws", stage), side = make("div", "", stage), right = make("div", "w-plot", side), words = say(host);
    make("p", "small muted", side, "op_key");
    function draw() {
      fast.words();
      const row = OPEN[Math.round((fast.value - 1) * 10)], left = row.map(([loss]) => loss <= limit);
      list.innerHTML = row.map(([loss], i) => `<div class="w-law-row ${left[i] ? "" : "is-out"} ${i === 2 ? "is-true" : ""}"><span><em>${i + 1}</em> ${t(names[i])}</span>` +
        `<i aria-hidden="true"><i style="width:${clamp(loss / limit * 50, 0, 100).toFixed(1)}%"></i></i><small class="${loss > 2 * limit ? "is-more" : ""}">${(loss / limit).toFixed(loss / limit < 9.95 ? 2 : 1)}</small><b>${t(left[i] ? "op_open" : "op_out")}</b></div>`).join("") + `<div class="w-law-row w-scale" aria-hidden="true"><span></span><span>${[0, 1, 2].map(v => `<i>${v}</i>`).join("")}</span></div><p class="small muted">${t("op_bar")}</p>`;
      const W = Math.max(280, right.clientWidth), x = scale(2.7, 4.1, 16, W - 16), answers = row.filter((_, i) => left[i]).map(r => r[1]);
      const lo = Math.min(...answers), hi = Math.max(...answers);
      const y = i => 46 + i * 24, foot = y(5) - 6;
      right.innerHTML = svg(W, foot + 44, t("op_right"), text(16, 18, t("op_answers"), 'class="soft"') +
        (answers.length > 1 ? `<rect class="w-noise" x="${x(lo)}" y="30" width="${x(hi) - x(lo)}" height="${foot - 30}"/>` : "") + `<path class="w-axis" d="M16 ${foot}H${W - 16}"/>` +
        [2.8, 3.2, 3.6, 4].map(v => `<path class="w-axis" d="M${x(v)} ${foot}v6"/>` + text(x(v), foot + 20, v.toFixed(1), 'text-anchor="middle"')).join("") +
        `<path class="w-cut" d="M${x(row[2][1])} 30V${foot}"/>` +
        row.map(([, a], i) => text(16, y(i) + 5, i + 1, left[i] ? "" : 'class="soft"') + (left[i] ? `<circle class="${i === 2 ? "w-now" : "w-now twin"}" r="6.5" cx="${x(a)}" cy="${y(i)}"/>` : text(32, y(i) + 5, t("op_out"), 'class="soft"'))).join("") +
        text(W - 16, foot + 38, t("op_unit"), 'text-anchor="end" class="soft"'));
      const n = answers.length;
      words.said = t(n === 5 ? "op_say5" : n > 1 ? "op_say" : "op_say1", {n, a: lo.toFixed(2), b: hi.toFixed(2)});
    }
    draw();
    return draw;
  }

  /* ---------- 7. One object, one law ---------- */
  function onelaw(host) {
    const G = .3, starts = [1, 2.2, .6, 3], angle = (g, w, v) => w * (1 - Math.exp(-g * v)) / g;
    const jitter = [.3, -.5, .8, -.2, -.9, .4, .1, .6, -.6, .2];
    const controls = make("div", "w-controls", host);
    const number = slider(controls, "on_number", .02, .8, .02, .7, v => v.toFixed(2), () => draw());
    const films = make("div", "w-four", host), words = say(host);
    function draw() {
      number.words();
      let fits = 0;
      films.innerHTML = starts.map((w, f) => {
        const x = scale(0, 4, 34, 190), y = scale(0, 12, 112, 26);
        const seen = range(.4, 4, 9).map((v, i) => [v, angle(G, w, v) + .05 * jitter[(i + 3 * f) % 10]]);
        const off = Math.sqrt(seen.reduce((s, [v, a]) => s + (a - angle(number.value, w, v)) ** 2, 0) / 10), ok = off < .09;
        fits += ok;
        return `<div class="${ok ? "is-fit" : ""}">` + svg(200, 154, t("on_film", {n: f + 1}), `<path class="w-axis" d="M34 26V112H192"/>` + [0, 5, 10].map(v => text(28, y(v) + 6, v, 'text-anchor="end"')).join("") + [0, 2, 4].map(v => text(x(v), 131, v, 'text-anchor="middle"')).join("") + text(6, 15, t("on_y"), 'class="soft"') + text(192, 151, t("on_x"), 'text-anchor="end" class="soft"') + `<path class="s-true" d="${line(range(0, 4, 40).map(v => [v, angle(number.value, w, v)]), x, y)}"/>` +
          seen.map(([v, a]) => `<circle class="w-dot" r="3" cx="${x(v).toFixed(1)}" cy="${y(a).toFixed(1)}"/>`).join("")) + `<p>${t("on_film", {n: f + 1})}<b>${t(ok ? "on_fits" : "on_not")}</b><small>${t("on_off", {d: off.toFixed(4)})}</small></p></div>`;
      }).join("");
      words.said = t(fits === 4 ? "on_say4" : fits ? "on_say" : "on_say0", {n: fits});
    }
    const key = make("div", "w-key", host);
    make("span", "k-dot", key, "on_dots"); make("span", "k-true", key, "on_line");
    draw();
    return draw;
  }

  /* ---------- 8. One stretch or several ---------- */
  function cut(host) {
    const g = .05, step = ([q, v], n) => [q + v * (1 - Math.exp(-g * n)) / g, v * Math.exp(-g * n)];
    const controls = make("div", "w-controls", host);
    const at = slider(controls, "cu_at", 1, 31, 1, 8, v => t("cu_step", {n: v}), () => draw());
    const plot = make("div", "w-plot", host), words = say(host);
    function draw() {
      at.words();
      const s = at.value, start = [0, 1], mid = step(start, s), once = step(start, 32), twice = step(mid, 32 - s);
      const W = Math.max(280, plot.clientWidth), H = 230, x = scale(0, 32, 44, W - 20), y = scale(0, 17, H - 40, 34);
      const path = (from, state, n) => line(range(0, n, Math.max(1, n)).map(k => [from + k, step(state, k)[0]]), x, y);
      plot.innerHTML = svg(W, H, t("cu_plot"), `<path class="w-axis" d="M44 28V${H - 40}H${W - 20}"/>` +
        [0, 8, 16, 24, 32].map(n => text(x(n), H - 22, n, 'text-anchor="middle"')).join("") + [0, 5, 10, 15].map(v => text(36, y(v) + 5, v, 'text-anchor="end"')).join("") +
        text(44, 16, t("cu_y"), 'class="soft"') + text(W - 20, H - 4, t("cu_x"), 'text-anchor="end" class="soft"') +
        `<path class="s-once" d="${path(0, start, 32)}"/><path class="s-twin" d="${path(0, start, s)}"/><path class="s-twin" d="${path(s, mid, 32 - s)}"/>` +
        `<path class="w-cut" d="M${x(s)} 28V${H - 40}"/><circle class="w-now twin" r="7" cx="${x(s)}" cy="${y(mid[0])}"/><circle class="w-now" r="7" cx="${x(32)}" cy="${y(once[0])}"/>`);
      words.said = t("cu_say", {d: Math.abs(once[0] - twice[0]).toFixed(3), a: once[0].toFixed(3), b: twice[0].toFixed(3), s, r: 32 - s});
    }
    const key = make("div", "w-key", host);
    make("span", "k-once", key, "cu_once"); make("span", "k-twin", key, "cu_two");
    draw();
    return draw;
  }

  /* ---------- 9. A bent ruler ---------- */
  function ruler(host) {
    const g = 1.6, full = 1 - Math.exp(-g), read = v => (1 - Math.exp(-g * v)) / full, back = y => -Math.log(1 - y * full) / g;
    const controls = make("div", "w-controls", host);
    const bend = slider(controls, "ru_bend", 0, 1, .05, .5, v => v === 0 ? t("ru_straight") : Math.round(v * 100) + " %", () => draw());
    const plot = make("div", "w-plot", host), words = say(host);
    function draw() {
      bend.words();
      const b = bend.value, W = Math.max(280, plot.clientWidth), H = 250, x = scale(0, 1, 26, W - 26), place = y => (1 - b) * y + b * back(y);
      /* the ruler: where a mark of true place p stands among the readings */
      const mark = p => { let lo = 0, hi = 1; for (let i = 0; i < 40; i++) { const m = (lo + hi) / 2; if (place(m) < p) lo = m; else hi = m; } return lo; };
      const speed = v => (1 - b) * g * Math.exp(-g * v) / full + b, y = scale(0, 2.1, H - 26, 128);
      plot.innerHTML = svg(W, H, t("ru_plot"), text(26, 16, t("ru_read"), 'class="soft"') +
        range(0, 1, 8).map(v => `<circle class="w-dot" r="6" cx="${x(read(v)).toFixed(1)}" cy="36"/>`).join("") +
        `<rect class="w-ruler" x="18" y="50" width="${W - 36}" height="30" rx="3"/>` + range(0, 1, 20).map((p, i) => `<path class="w-axis" d="M${x(mark(p)).toFixed(1)} 50v${i % 5 ? 9 : 17}"/>`).join("") +
        `<path class="w-axis" d="M26 128V${H - 26}H${W - 26}"/>` + text(32, 118, t("ru_speed"), 'class="soft"') + text(W - 26, H - 8, t("time"), 'text-anchor="end" class="soft"') +
        [0, 1, 2].map(v => `<path class="w-axis" d="M26 ${y(v).toFixed(1)}h-5"/>` + text(17, y(v) + 5, v, 'text-anchor="end"')).join("") +
        `<path class="w-ref" d="${line(range(0, 1, 60).map(v => [v, g * Math.exp(-g * v) / full]), x, y)}"/>` +
        `<path class="s-true" d="${line(range(0, 1, 60).map(v => [v, speed(v)]), x, y)}"/>`);
      words.said = t(b === 0 ? "ru_say0" : b === 1 ? "ru_say1" : "ru_say");
    }
    const key = make("div", "w-key", host);
    make("span", "k-true", key, "ru_a"); make("span", "k-ref", key, "ru_b");
    draw();
    return draw;
  }

  const kinds = {twins, gates, evidence, memory, disguise, open, onelaw, cut, ruler};
  addEventListener("DOMContentLoaded", () => {
    const draws = [...document.querySelectorAll("[data-widget]")].map(host => kinds[host.dataset.widget](host));
    const again = () => draws.forEach(draw => draw());
    new MutationObserver(again).observe(html, {attributes: true, attributeFilter: ["data-lang"]});
    let width = innerWidth;
    addEventListener("resize", () => { if (innerWidth !== width) { width = innerWidth; again(); } });
    addEventListener("load", again);
  });
})();
