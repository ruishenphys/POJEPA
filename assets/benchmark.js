/* Each panel reads the same simulator samples for the film and the plot.
   The native clips are fallbacks. No decoder seeks are needed while scrubbing. */
(() => {
  const demo = document.querySelector(".spring-demo");
  const [ordinary, , stiff] = SITE.stylesForScene("spring");
  for (const [name, law] of [["ordinary", ordinary], ["stiff", stiff]]) {
    const css = document.documentElement.style;
    css.setProperty("--" + name, law.color);
    css.setProperty("--" + name + "-dash", law.dash.join(" ") || "none");
    for (const key of demo.querySelectorAll(`.ring-label.${name} canvas`)) {
      const ctx = key.getContext("2d");
      ctx.scale(2, 2);
      law.stroke(ctx, [[2, 8], [34, 8]]);
      law.marker(ctx, 18, 8);
    }
  }

  const controls = demo.querySelector(".spring-controls");
  const play = controls.querySelector(".start-pause");
  const half = controls.querySelector(".half");
  const range = controls.querySelector("input");
  const jumps = controls.querySelectorAll(".jump-steps button");
  // The slider announces the same information without reading both rows on every frame.
  const rows = controls.querySelectorAll(".score-guide > div");
  const motion = matchMedia("(prefers-reduced-motion: reduce)");
  const start = 2 * Number(range.min);
  const end = 2 * Number(range.max);
  const translate = key => SITE.t(key, document.documentElement.dataset.lang);

  // Display geometry from worlds.spring and canvas.zigzag, in the local
  // coordinates of the tilted track. The plot scale is y = 56 - 28 q.
  const angle = -14 * Math.PI / 180;
  const along = point => (56 - point.y) * 40 / 28;
  function scene(canvas, i, position, copy, labels = true) {
    const ctx = canvas.getContext("2d");
    const white = "#fff";
    function line(points, color, width) {
      ctx.beginPath();
      for (const [x, y] of points) ctx.lineTo(x, y);
      ctx.lineWidth = width;
      ctx.strokeStyle = color;
      ctx.stroke();
    }
    function disc(x, radius, color) {
      ctx.beginPath();
      ctx.arc(x, 0, radius, 0, 2 * Math.PI);
      ctx.fillStyle = color;
      ctx.fill();
    }
    function ring(x, radius, law) {
      ctx.beginPath();
      ctx.arc(x, 0, radius, 0, 2 * Math.PI);
      ctx.lineWidth = 4.1;
      ctx.strokeStyle = white;
      ctx.stroke();
      ctx.lineWidth = 2.7;
      ctx.setLineDash(law.dash);
      ctx.strokeStyle = law.color;
      ctx.stroke();
      ctx.setLineDash([]);
    }
    ctx.setTransform(canvas.width / 256, 0, 0, canvas.height / 256, 0, 0);
    ctx.lineJoin = ctx.lineCap = "round";
    ctx.fillStyle = "#222";
    ctx.fillRect(0, 0, 256, 256);
    for (let n = 32; n < 256; n += 32) {
      line([[n, 0], [n, 256]], "#2e2e2e", .7);
      line([[0, n], [256, n]], "#2e2e2e", .7);
    }
    ctx.save();
    ctx.translate(150, 122);
    ctx.rotate(angle);
    line([[-128, 0], [200, 0]], "#535458", .8);
    disc(-128, 7, "#787a80");
    const coil = [[-128, 0], [-114, 0]];
    for (let j = 1; j < 18; j++) coil.push([-114 + j * (position + 100) / 18, j % 2 ? -5 : 5]);
    coil.push([position - 14, 0], [position, 0]);
    line(coil, "#a1a3ab", 2);
    disc(position, 14, "#9698a0");
    disc(position, 12.5, "#544eb0");
    if (i >= 0) {
      ring(copy, 20, ordinary);
      ring(position, 15, stiff);
    }
    disc(position, 5.5, "#f5f5f5");
    ctx.restore();

    if (!labels) return;
    // The two leaders terminate on opposite sides, even when the rings nest.
    function leader(at, radius, anchor, y) {
      const x = 150 + at * Math.cos(angle);
      line([[anchor, radius < 0 ? 86 : 165], [anchor, y], [x, y],
            [x, 122 + at * Math.sin(angle) + radius]], white, .9);
    }
    leader(position, i < 0 ? -14 : -15, 62, 92);
    if (i >= 0) leader(copy, 20, 199, 157);
  }

  function panel(root) {
    const release = root.querySelector('[data-question="again"]');
    const canvas = root.querySelector(".spring-film");
    const observed = root.querySelector(".history");
    const history = observed.points;
    const spring = root.querySelector(".stiff-line").points;
    const copy = root.querySelector(".copy-line").points;
    const cursor = root.querySelector(".cursor");
    // In Q2 only, the observed trace ends to the left of a visible break.
    const historyOffset = observed.parentNode.transform?.baseVal[0]?.matrix.e || 0;
    const frame = observed.ownerSVGElement.viewBox.baseVal;
    const left = history.getItem(0).x + historyOffset;
    const span = spring.getItem(end).x - left;
    const time = root.querySelector(".clip-time");
    const fraction = x => (x - left) / span * 100 + "%";
    time.style.left = (left - frame.x) / frame.width * 100 + "%";
    time.style.width = span / frame.width * 100 + "%";
    time.style.setProperty("--stop", fraction(spring.getItem(0).x));
    const phase = root.querySelector(".phase");
    const key = root.querySelector(".ring-label.ordinary");
    return (i, step) => {
      const point = i < 0 ? history.getItem(i - start) : spring.getItem(i);
      const other = i < 0 ? null : copy.getItem(i);
      const label = step < 0 ? "demo.before" :
        step === 0 ? (release ? "demo.release" : "demo.stop") :
        !release ? "demo.after" :
        "demo.released";
      phase.textContent = translate(label).replace("{n}", Math.abs(step));
      const x = i < 0 ? point.x + historyOffset : point.x;
      time.style.setProperty("--elapsed", fraction(x));
      cursor.setAttribute("transform", `translate(${x} 0)`);
      key.hidden = i < 0;
      // The fallback movies use this renderer without the page's label leaders.
      scene(canvas, i, along(point), other && along(other), !canvas.hasAttribute("data-unlabelled"));
    };
  }
  const pair = [...demo.querySelectorAll(".spring-question")].map(panel);
  const lastScored = 2 * Number(range.defaultValue);
  let picture = lastScored;
  let playing = !motion.matches;
  let visible = false;
  let raf, due = 0;

  function render() {
    const step = picture / 2;
    for (const draw of pair) draw(picture, step);
    range.value = String(step);
    const signed = step > 0 ? "+" + step : step < 0 ? "−" + Math.abs(step) : "0";
    for (const row of rows) {
      let scored = false;
      for (const mark of row.querySelectorAll("b")) {
        const current = Number(mark.textContent) === step;
        mark.classList.toggle("at-step", current);
        if (current) scored = true;
      }
      const status = row.querySelector(".now");
      status.classList.toggle("counts", scored);
      status.textContent = signed + " · " + translate(scored ? "demo.scored" : row === rows[0] ? "demo.tail" : "demo.unmarkedStep");
    }
    const description = step < 0 ? "demo.before" : step === 0 ? "demo.skipZero" :
      step % 1 ? "demo.halfStep" : step === 8 || step === 16 ? "demo.q1Only" : step === 32 ? "demo.both" : "demo.unmarked";
    range.setAttribute("aria-valuetext", translate(description).replace("{n}", Math.abs(step)));
    for (const button of jumps) button.classList.toggle("at-step", Number(button.value) === step);
  }

  // Two pictures per step, with pauses at the stop and the last scored step.
  function wake() {
    if (!raf && visible && !document.hidden && playing) raf = requestAnimationFrame(tick);
  }
  function tick(now) {
    raf = null;
    if (!visible || document.hidden || !playing) return;
    if (now >= due) {
      picture = picture === end ? start : picture + 1;
      render();
      const period = 1000 / 32 * (half.getAttribute("aria-pressed") === "true" ? 2 : 1);
      const hold = picture === 0 ? 850 : picture === lastScored ? 2000 : 0;
      due = (now - due > period ? now : due) + period + hold;
    }
    wake();
  }
  function setPlaying(value) {
    playing = value;
    demo.classList.toggle("is-playing", playing);
    play.dataset.i18n = playing ? "demo.pause" : "demo.play";
    play.textContent = translate(play.dataset.i18n);
    due = 0;
    wake();
  }
  function jump(step) {
    setPlaying(false);
    picture = 2 * step;
    render();
  }
  play.addEventListener("click", () => setPlaying(!playing));
  range.addEventListener("input", () => jump(Number(range.value)));
  for (const button of jumps) button.addEventListener("click", () => jump(Number(button.value)));
  half.addEventListener("click", () => {
    half.setAttribute("aria-pressed", String(half.getAttribute("aria-pressed") !== "true"));
  });
  for (const canvas of demo.querySelectorAll(".spring-film")) {
    canvas.addEventListener("click", () => setPlaying(!playing));
  }
  motion.addEventListener("change", () => { if (motion.matches) setPlaying(false); });
  document.addEventListener("visibilitychange", wake);
  new MutationObserver(render).observe(document.documentElement, { attributeFilter: ["data-lang"] });
  new IntersectionObserver(entries => {
    visible = entries.at(-1).isIntersecting;
    wake();
  }).observe(demo.querySelector(".spring-pair"));
  controls.hidden = false;
  render();
  demo.classList.add("is-ready");
  setPlaying(playing);
  due = performance.now() + 2000;
})();

/* A hand-set illustration, independent of the display clips and scoreboard. */
(() => {
  const drawing = document.querySelector(".measure-error");
  const [first, second] = drawing.querySelectorAll("input");
  const comparison = drawing.querySelector("output");
  const choice = drawing.querySelector(".count-choice");
  const extra = drawing.querySelectorAll(".second, .ring-second");
  let two = false;
  function compare() {
    const a = first.valueAsNumber, b = second.valueAsNumber;
    drawing.style.setProperty("--distance", a / first.max * 100 + "%");
    drawing.style.setProperty("--second", b / second.max * 100 + "%");
    const right = (a <= 10) + (b <= 10);
    const key = !two ? (a <= 10 ? "judge.in" : "judge.out") : ["judge.none", "judge.one", "judge.both"][right];
    const text = SITE.t(key, document.documentElement.dataset.lang).replace("{n}", a).replace("{a}", a).replace("{b}", b);
    if (comparison.innerHTML !== text) comparison.innerHTML = text;
    for (const slider of [first, second]) slider.setAttribute("aria-valuetext", comparison.textContent);
  }
  for (const button of choice.children) button.addEventListener("click", () => {
    two = button.value === "2";
    for (const other of choice.children) other.setAttribute("aria-pressed", String(other === button));
    for (const part of extra) part.hidden = !two;
    first.previousElementSibling.dataset.i18n = two ? "judge.first" : "judge.move";
    first.previousElementSibling.textContent = SITE.t(first.previousElementSibling.dataset.i18n, document.documentElement.dataset.lang);
    compare();
  });
  first.parentElement.hidden = choice.hidden = false;
  for (const slider of [first, second]) slider.addEventListener("input", compare);
  new MutationObserver(compare).observe(document.documentElement, { attributeFilter: ["data-lang"] });
  compare();
})();

/* Keep old author links working too. A history traversal can restore a
   document with the disclosure closed, without a click on this page. */
(() => {
  const participation = document.getElementById("participate");
  const guide = participation.querySelector("details");
  function revealEntry() {
    const atEntry = location.hash === "#enter" || location.hash === "#participate";
    // Restore the summary and open guide on Back, even after scrolling to the board.
    history.scrollRestoration = atEntry ? "manual" : "auto";
    if (atEntry) {
      guide.open = true;
      participation.scrollIntoView({ behavior: "instant" });
    }
  }
  document.querySelector('a[href="#enter"]').addEventListener("click", () => { guide.open = true; });
  window.addEventListener("hashchange", revealEntry);
  window.addEventListener("pageshow", revealEntry);
  revealEntry();
})();
