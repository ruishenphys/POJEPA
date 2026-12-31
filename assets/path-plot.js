/* Plot the display samples on the player's clock. Keep a full turn on the
   angle axis, but measure separation where the marks are on the circle. */
(() => {
  const css = getComputedStyle(document.documentElement);
  const token = name => css.getPropertyValue("--" + name).trim();
  const grid = token("line"), muted = token("muted"), font = token("sans");
  const text = key => SITE.t(key, document.documentElement.dataset.lang);

  function gap(points, angular) {
    let largest = 0;
    points.forEach((bodies, i) => {
      for (const other of points.slice(i + 1)) {
        bodies.forEach((p, j) => {
          const q = other[j];
          let d = Array.isArray(p) ? Math.hypot(p[0] - q[0], p[1] - q[1]) : Math.abs(p - q);
          if (angular) d = Math.min(d % 360, 360 - d % 360);
          largest = Math.max(largest, d);
        });
      }
    });
    return largest;
  }

  // Coordinates in the plane start at the bottom left. The spring and
  // slope keep their own zero along the rail. One unit spans 40 of 256 pixels.
  function convert(p) {
    const percent = 100 * 40 / 256;
    return Array.isArray(p) ? p.map(v => 50 + v * percent) : p * percent;
  }

  function line(ctx, color, x, y, x2, y2, width = 1) {
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.lineTo(x2, y2);
    ctx.lineWidth = width;
    ctx.strokeStyle = color;
    ctx.stroke();
  }

  function axes(canvas, labels, last, unit, spatial, rest) {
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w || !h) return;
    const ratio = window.devicePixelRatio || 1;
    canvas.width = Math.round(w * ratio);
    canvas.height = Math.round(h * ratio);
    const ctx = canvas.getContext("2d");
    ctx.scale(ratio, ratio);
    ctx.font = "13px " + font;
    ctx.fillStyle = muted;
    ctx.textAlign = "right";
    const tick = v => rest && v === 0 ? rest + "  0" + unit : v + unit;
    const tickWidth = Math.max(...labels.map(v => ctx.measureText(tick(v)).width));
    const xName = spatial ? "x" : text("player.step");
    const top = 14, bottom = h - 27;
    const min = labels[0], max = labels.at(-1);
    let left = tickWidth + 10, right = w - (xName ? ctx.measureText(xName).width + 21 : 10);
    let height = bottom - top;
    if (spatial) {
      const scale = Math.min((right - left) / 100, height / (max - min));
      left += (right - left - scale * 100) / 2;
      right = left + scale * 100;
      height = (max - min) * scale;
    }
    const x = v => left + v / last * (right - left);
    const y = v => bottom - height * (v - min) / (max - min);
    for (const v of labels) {
      line(ctx, rest && v === 0 ? muted : grid, left, y(v), right, y(v));
      ctx.fillText(tick(v), left - 9, y(v) + 4);
    }
    ctx.textAlign = "center";
    const divisions = right - left < 170 ? 2 : 4;
    for (let j = 0; j <= divisions; j++) {
      const n = last * j / divisions;
      if (spatial) line(ctx, grid, x(n), y(max), x(n), bottom);
      ctx.fillText(n + (spatial ? "%" : ""), x(n), h - 6);
    }
    ctx.textAlign = "left";
    ctx.fillText(xName, right + (spatial ? 21 : 15), h - 6);
    return {ctx, x, y, top: y(max), bottom};
  }

  // Cache the grid and projected polylines. Only the time cursor, traces
  // and moving symbols need painting at playback speed.
  function panel(parent, laws, title, series, labels, unit, spatial = false, rest = "") {
    const box = document.createElement("div");
    const canvas = document.createElement("canvas");
    box.className = spatial ? "plane" : "history";
    if (title) {
      const heading = document.createElement("b");
      heading.textContent = title;
      box.append(heading);
    }
    canvas.setAttribute("aria-hidden", "true");
    box.append(canvas);
    parent.append(box);
    const background = document.createElement("canvas");
    const end = series[0][0].length - 1;
    let axis, lines, size;
    return sample => {
      const nextSize = [canvas.clientWidth, canvas.clientHeight, devicePixelRatio].join("/");
      if (nextSize !== size) {
        axis = axes(canvas, labels, spatial ? 100 : end / 2, unit, spatial, rest);
        if (!axis) return;
        size = nextSize;
        background.width = canvas.width;
        background.height = canvas.height;
        background.getContext("2d").drawImage(canvas, 0, 0);
        lines = series.map(bodies => bodies.map(path => path.map((p, i) =>
          spatial ? [axis.x(p[0]), axis.y(p[1])] : [axis.x(i / 2), axis.y(p)])));
      }
      const {ctx, x, top, bottom} = axis;
      ctx.clearRect(0, 0, canvas.clientWidth, canvas.clientHeight);
      ctx.drawImage(background, 0, 0, canvas.clientWidth, canvas.clientHeight);
      if (!spatial) line(ctx, muted, x(sample / 2), top - 6, x(sample / 2), bottom + 5, 1.5);
      lines.forEach((bodies, i) => {
        for (const path of bodies) {
          ctx.globalAlpha = .67;
          laws[i].stroke(ctx, path);
          ctx.globalAlpha = 1;
          laws[i].stroke(ctx, path.slice(0, sample + 1));
        }
      });
      lines.forEach((bodies, i) => {
        bodies.forEach((path, j) => {
          const [x, y] = path[sample];
          // Nest coincident symbols without moving any centre off its path.
          const together = lines.every(law => {
            const [a, b] = law[j][sample];
            return Math.hypot(a - x, b - y) < 1;
          });
          laws[i].marker(ctx, x, y, together ? [10, 6, 3.5][i] : 5.5);
        });
      });
    };
  }

  SITE.createScenePlot = row => {
    const plot = document.createElement("div");
    plot.className = "path-plot";
    plot.innerHTML = '<div class="plot-title"><strong></strong><span><span></span> ' +
      '<output aria-live="off"></output></span></div><p class="gap-note small muted"></p>' +
      '<div class="path-views"></div>' +
      '<p class="small muted"></p>';
    row.append(plot);
    const views = plot.querySelector(".path-views"), number = plot.querySelector("output");
    const captions = row.querySelectorAll("figcaption b");
    const gapLabel = number.previousElementSibling;
    const angular = ["wheel", "collision"].includes(row.dataset.triple);
    gapLabel.dataset.i18n = angular ? "path.angleGap" : "path.gap";
    number.dataset.i18nAria = gapLabel.dataset.i18n;
    const note = plot.querySelector(".gap-note");
    note.id = row.dataset.triple+"-gap-note";
    number.setAttribute("aria-describedby",note.id);
    let name, sample, unit, paths, panels, title, bodyNames, rest;

    function layout() {
      const key = name === "push_off" ? "two_pucks" : name;
      const plane = key === "thrown_ball" || key === "two_pucks";
      unit = angular ? "°" : "%";
      title = text("path." + key);
      rest = key === "spring" ? text("path.rest") : "";
      const pair = key === "two_pucks" || key === "collision";
      bodyNames = pair ? (angular ? ["yellow", "blue"] : ["light", "heavy"]).map(k => text("path." + k)) : [];
      const laws = SITE.stylesForScene(name);
      const tracks = SITE.sceneTracks[name];
      paths = angular ? tracks : tracks.map(bodies => bodies.map(path => path.map(convert)));
      plot.querySelector("strong").textContent = title;
      gapLabel.textContent = text(gapLabel.dataset.i18n);
      number.setAttribute("aria-label", gapLabel.textContent);
      const gapKey = angular ? (pair ? "beadGap" : "wheelGap") : (pair ? "both" : "width");
      note.textContent = text("path." + gapKey);
      const origin = plane ? text("path.puckX") : key === "incline" ? text("path.slopeZero") : "";
      plot.lastElementChild.textContent = angular ? text(pair ? "lab.ring" : "path.arc") : origin;
      views.replaceChildren();
      views.classList.toggle("with-plane", plane);
      views.classList.toggle("with-pair", pair);
      panels = [];
      if (plane) {
        const ticks = key === "thrown_ball" ? [0, 25, 50, 75] : [25, 50, 75];
        panels.push(panel(views, laws, null, paths, ticks, "%", true));
      }
      const ticks = {
        wheel: [0, 150, 300, 450, 600], spring: [-30, -15, 0, 15, 30],
        incline: [-30, -20, -10, 0, 10], collision: [-90, 0, 90, 180, 270, 360],
        thrown_ball: [0, 25, 50, 75], two_pucks: [0, 25, 50, 75, 100]
      }[key];
      paths[0].forEach((_, j) => {
        const series = paths.map(bodies => [plane ? bodies[j].map(p => p[pair ? 0 : 1]) : bodies[j]]);
        const label = plane ? (pair ? bodyNames[j] + " · x" : text("path.height")) : bodyNames[j];
        panels.push(panel(views, laws, label, series, ticks, unit, false, rest));
      });
    }

    function paint() {
      if (!name || !plot.clientWidth) return;
      if (!panels) layout();
      const current = paths.map(bodies => bodies.map(path => path[sample]));
      const apart = gap(current, angular), shown = apart.toFixed(1);
      number.value = (apart > 1e-6 && shown === "0.0" ? "< 0.1" : shown) + unit;
      for (const draw of panels) draw(sample);
      const values = current.map((bodies, i) => {
        const label = captions[i].textContent;
        return label + " " + bodies.map((p, j) => {
          const value = Array.isArray(p) ? p.map(n => n.toFixed(1) + unit).join(", ") : p.toFixed(1) + unit;
          return (bodyNames[j] ? bodyNames[j] + " " : "") + value;
        }).join(" · ");
      });
      views.setAttribute("role", "img");
      views.setAttribute("aria-label", [title, rest && rest + " 0%", ...values].filter(Boolean).join(" · "));
    }
    new ResizeObserver(paint).observe(views);
    new MutationObserver(() => { panels = null; paint(); })
      .observe(document.documentElement, {attributeFilter: ["data-lang"]});
    return (scene, picture) => {
      if (scene !== name) panels = null;
      name = scene;
      sample = picture;
      paint();
    };
  };
})();
