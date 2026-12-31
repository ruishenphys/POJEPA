/* Two figures the reader plays: choosing the terms of a law for one film, and naming the law of a wheel. The numbers come from
   play-data.js; nothing here is a result of LF. */
(() => {
  const root = document.documentElement, lang = () => root.dataset.lang;
  const t = (key, values = {}) => SITE.t("play." + key, lang()).replace(/\{(\w+)\}/g, (_, k) => values[k]);
  const signed = (x, d) => x.toFixed(d).replace("-", "−");
  const add = (parent, tag, cls) => { const e = parent.appendChild(document.createElement(tag)); if (cls) e.className = cls; return e; };
  const button = (parent, press) => { const b = add(parent, "button"); b.type = "button"; b.onclick = press; return b; };
  const text = (x, y, words, more = "") => `<text x="${x}" y="${y}" ${more}>${words}</text>`;
  const calm = matchMedia("(prefers-reduced-motion: reduce)");
  const draws = [];
  new MutationObserver(() => draws.forEach(d => d())).observe(root, { attributeFilter: ["data-lang"] });
  document.addEventListener("DOMContentLoaded", () => draws.forEach(d => d()));

  /* ---------- choose the terms of a law ---------- */
  const terms = document.querySelector('[data-play="terms"]');
  if (terms) {
    const { readings, terms: rows } = SITE.play, NAMES = ["q", "q̇", "q³"], MOST = 46;
    const cost = key => +(rows[key].miss + rows[key].price).toFixed(1);
    const least = Object.keys(rows).reduce((a, b) => cost(b) < cost(a) ? b : a);
    const law = key => {
      const parts = NAMES.map((name, i) => key[i] === "1" ? [rows[key].c[i], name] : null).filter(Boolean);
      return "<i>q̈</i> = " + (parts.map(([c, name], i) => { const none = Math.abs(c) < .005; return (none ? i ? "+ " : "" : c < 0 ? "−" + (i ? " " : "") : i ? "+ " : "") + `${none ? "(≈ 0)" : Math.abs(c).toFixed(2)}&nbsp;<i>${name}</i>`; }).join(" ") || "0");
    };
    let now = "100";
    const tried = ["100"];
    const picture = add(terms, "div", "play-picture"), side = add(terms, "div", "play-side");
    const ask = add(side, "p", "play-ask"), chips = add(side, "div", "play-chips"); chips.setAttribute("role", "group");
    const switches = NAMES.map((name, i) => {
      const b = button(chips, () => {
        now = [...now].map((c, j) => j === i ? String(1 - c) : c).join("");
        if (!tried.includes(now)) tried.push(now);
        draw();
      });
      return b;
    });
    const says = add(side, "p", "play-says"); says.setAttribute("role", "status");
    const list = add(terms, "div", "play-list");
    function plot() {
      const x = i => 46 + 330 * i / 60, y = q => 80 - 52 * q, path = rows[now].path, off = readings.map((r, i) => r - path[i * 5]);
      // Two scales for the misses, never cut off: the wide one for poor fits, one eight times finer when every miss is below .1.
      const wide = off.some(r => Math.abs(r) > .1), most = wide ? .8 : .1, z = r => 222 - 42 * r / most;
      const good = now === least;
      return `<svg viewBox="0 0 390 312" role="img" aria-label="${t("terms_alt", { s: rows[now].size.toFixed(3) })}">` +
        text(376, 14, t("q"), 'text-anchor="end"') + `<path class="p-axis" d="M46 22V138"/><path class="p-rest" d="M46 ${y(0)}H376"/>` +
        [1, 0, -1].map(v => text(38, y(v) + 5, signed(v, 0), 'text-anchor="end"')).join("") +
        `<path class="p-fit${good ? "" : " other"}" d="M${path.map((q, i) => x(i).toFixed(1) + "," + y(q).toFixed(1)).join(" ")}"/>` +
        readings.map((q, i) => `<circle r="3.6" cx="${x(i * 5).toFixed(1)}" cy="${y(q).toFixed(1)}"/>`).join("") +
        text(6, 166, t("off") + (wide ? "" : ` (${t("finer")})`)) + `<path class="p-axis" d="M46 176V268"/><path class="p-rest" d="M46 222H376"/>` +
        [most, 0, -most].map(v => text(38, z(v) + 5, signed(v, v ? 1 : 0), 'text-anchor="end"')).join("") +
        [0, 6, 12].map(i => `<path class="p-axis" d="M${x(i * 5).toFixed(1)} 138v5M${x(i * 5).toFixed(1)} 268v5"/>` + text(x(i * 5), 288, i + 1, 'text-anchor="middle"')).join("") +
        off.map((r, i) => `<path class="p-stick${good ? " ok" : ""}" d="M${x(i * 5).toFixed(1)} 222V${z(r).toFixed(1)}"/>`).join("") +
        text(352, 306, t("time"), 'text-anchor="end"') + "</svg>";
    }
    function draw() {
      ask.innerHTML = t("terms_ask");
      chips.setAttribute("aria-label", t("terms_group"));
      switches.forEach((b, i) => { b.innerHTML = `<i>${NAMES[i]}</i> <small>${t("term" + i)}</small>`; b.setAttribute("aria-pressed", now[i] === "1"); });
      picture.innerHTML = plot();
      const best = tried.reduce((a, b) => cost(b) < cost(a) ? b : a), n = rows[now].n ?? [...now].filter(c => c === "1").length;
      says.innerHTML = `<span class="play-law">${law(now)}</span>` +
        t(now === least ? "terms_best" : now[2] === "1" ? "terms_over" : now === "000" ? "terms_none" : "terms_off", { m: rows[now].miss.toFixed(1), p: rows[now].price.toFixed(1), s: cost(now).toFixed(1), b: cost(least).toFixed(1), n });
      list.innerHTML = `<p class="play-head"><span>${t("tried")}</span><span class="play-key"><i class="miss"></i>${t("miss")}<i class="price"></i>${t("price")}</span></p>` +
        tried.map(key => `<div class="play-row${key === now ? " now" : ""}"><span>${NAMES.filter((_, i) => key[i] === "1").map(s => `<i>${s}</i>`).join(", ") || t("none")}</span>` +
          `<span class="play-bar"><i class="miss" style="width:${rows[key].miss / MOST * 100}%"></i><i class="price" style="width:${rows[key].price / MOST * 100}%"></i></span>` +
          `<b>${cost(key).toFixed(1)}</b><small>${key === best && tried.length > 1 ? t("lowest") : ""}</small></div>`).join("");
    }
    draws.push(draw);
  }

  /* ---------- name the law of a wheel ---------- */
  const game = document.querySelector('[data-play="wheels"]');
  if (game) {
    const cards = SITE.play.wheels, STOP = 48, END = 80, R = 100;
    const picks = cards.map(() => null);
    let at = 0, step = 0, on = false, seen = false, last = 0, asked = 0;
    const wheel = add(game, "div", "play-wheel"), plot = add(game, "div", "play-plot"), side = add(game, "div", "play-side");
    const ask = add(side, "p", "play-ask"); ask.setAttribute("role", "status");
    // The same readings as numbers, for readers who cannot use the picture. Nothing after the film is listed.
    const read = add(side, "details", "play-read"), opener = add(read, "summary"), box = add(read, "div", "play-read-box"); box.tabIndex = 0; box.setAttribute("role", "region");
    let listed = "";
    const choices = add(side, "div", "play-chips"); choices.setAttribute("role", "group");
    const laws = [0, 1, 2].map(i => button(choices, () => { if (picks[at] === null) { picks[at] = i; step = STOP; on = !calm.matches; if (!on) step = END; draw(); wake(); } }));
    const foot = add(side, "div", "play-foot");
    const again = button(foot, () => { step = picks[at] === null ? 0 : STOP; on = true; draw(); wake(); });
    const next = button(foot, () => {
      if (picks.every(p => p !== null)) picks.fill(null);
      at = (at + 1) % cards.length; step = calm.matches ? STOP : 0; on = !calm.matches; draw(); wake();
    });
    const tally = add(side, "p", "play-tally");
    const spot = (a, r = R) => [Math.sin(a) * r, -Math.cos(a) * r].map(v => v.toFixed(1));
    const point = (list, s) => { const i = Math.min(list.length - 1, Math.floor(s)), j = Math.min(list.length - 1, i + 1); return list[i] + (list[j] - list[i]) * (s - i); };
    function pictures() {
      // Before the choice the picture shows what was read and nothing of the true motion.
      const card = cards[at], pick = picks[at], angle = pick === null || step <= STOP ? point(card.read, Math.min(step, STOP)) : point(card.true, step), mine = pick === null ? 0 : point(card.laws[pick], step);
      const label = t(pick === null ? "wheel_alt" : "wheel_alt2", { n: at + 1, d: pick === null ? "" : card.miss[pick].toFixed(1) });
      const [x, y] = spot(angle), [mx, my] = spot(mine);
      const trail = card.read.slice(Math.max(0, Math.floor(Math.min(step, STOP)) - 8), Math.floor(Math.min(step, STOP)) + 1)
        .map((a, i, all) => { const [cx, cy] = spot(a); return `<circle cx="${cx}" cy="${cy}" r="3" opacity="${((i + 1) / all.length * .5).toFixed(2)}"/>`; }).join("");
      wheel.innerHTML = `<svg viewBox="-128 -128 256 256" role="img" aria-label="${label}"><circle class="hw-rim" r="${R}"/>` +
        `<g class="hw-spokes" transform="rotate(${(angle * 180 / Math.PI).toFixed(1)})">${[0, 60, 120].map(d => `<path transform="rotate(${d})" d="M0 -97V97"/>`).join("")}</g><circle class="hw-hub" r="4"/>` +
        (step <= STOP ? trail : "") + `<circle class="g-true" cx="${x}" cy="${y}" r="7"/>` +
        (pick !== null && step > STOP ? `<circle class="g-near" cx="${x}" cy="${y}" r="${(10 / 44 * R).toFixed(1)}"/><circle class="g-mine" cx="${mx}" cy="${my}" r="12"/>` : "") + "</svg>";
      // One scale for all wheels and all choices, so that the picture gives away nothing of what comes.
      const X = s => 34 + 336 * s / END, Y = a => 182 - 14 * a;
      const line = (list, a, b) => list.slice(a, b + 1).map((v, i) => X(a + i).toFixed(1) + "," + Y(v).toFixed(1)).join(" ");
      const to = Math.floor(step);
      plot.innerHTML = `<svg viewBox="0 0 384 236" aria-hidden="true"><rect class="g-ahead" x="${X(STOP)}" y="20" width="${X(END) - X(STOP)}" height="176"/><path class="p-axis" d="M34 20V196H370"/>` +
        text(34, 13, t("angle")) + [0, 5, 10].map(v => `<path class="p-axis" d="M29 ${Y(v)}h5"/>` + text(25, Y(v) + 5, v, 'text-anchor="end"')).join("") + text(X(0), 214, "0", 'text-anchor="middle"') + text(X(STOP), 214, STOP, 'text-anchor="middle"') + text(X(END), 214, END, 'text-anchor="middle"') +
        text(X(STOP) - 6, 34, t("film"), 'text-anchor="end"') + text(X(STOP) + 6, 34, t("ahead")) + text(370, 232, t("steps"), 'text-anchor="end"') +
        card.read.slice(0, Math.min(to, STOP) + 1).map((a, i) => `<circle r="2" cx="${X(i).toFixed(1)}" cy="${Y(a).toFixed(1)}"/>`).join("") +
        (pick === null || to <= STOP ? "" : `<polyline class="g-truth" points="${line(card.true, STOP, to)}"/><polyline class="g-forecast" points="${line(card.laws[pick], STOP, to)}"/>`) + "</svg>";
    }
    function draw() {
      pictures();
      const card = cards[at], pick = picks[at], done = pick !== null && step >= END;
      const seenFilm = step >= STOP, told = picks.map((p, i) => i === at && !done ? null : p), right = told.filter((p, i) => p === cards[i].kind).length, near = told.filter((p, i) => p !== null && cards[i].miss[p] <= 10).length, count = told.filter(p => p !== null).length;
      const words = !seenFilm ? t("watch", { n: at + 1 }) : pick === null ? t("which", { n: at + 1 }) : !done ? t("follows") :
        t(pick === card.kind ? "named" : "misnamed", { law: t("law" + card.kind) }) + " " + t(card.miss[pick] <= 10 ? "near" : "far", { d: card.miss[pick].toFixed(1) }) + (pick !== card.kind && card.miss[pick] <= 10 ? " " + t("lucky") : "");
      if (ask.innerHTML !== words) ask.innerHTML = words;
      const cap = t("read_cap", { n: at + 1 });
      if (listed !== cap) {
        listed = cap; opener.textContent = t("read_open"); box.setAttribute("aria-label", cap); box.scrollTop = 0;
        box.innerHTML = `<table><caption>${cap}</caption><thead><tr><th scope="col">${t("read_step")}</th><th scope="col">${t("read_angle")}</th></tr></thead><tbody>` +
          card.read.slice(0, STOP + 1).map((a, i) => `<tr><th scope="row">${i}</th><td>${a.toFixed(2).replace("-", "−")}</td></tr>`).join("") + "</tbody></table>";
      }
      choices.setAttribute("aria-label", t("wheel_group"));
      laws.forEach((b, i) => {
        b.innerHTML = t("law" + i); b.disabled = !seenFilm || pick !== null; b.setAttribute("aria-pressed", pick === i);
        b.classList.toggle("is-true", done && i === card.kind);
      });
      again.textContent = t("replay"); next.textContent = t(picks.every(p => p !== null) ? "restart" : "next"); next.disabled = pick === null;
      tally.innerHTML = count ? t(count === cards.length ? "total" : "tally", { n: count, r: right, p: near }) : t("tally0");
    }
    function run(now) {
      asked = 0;
      if (!on || !seen || document.hidden) { last = 0; return; }
      if (last) step = Math.min(picks[at] === null ? STOP : END, step + Math.min(50, now - last) / 55);
      last = now;
      if (step >= (picks[at] === null ? STOP : END)) { on = false; last = 0; draw(); return; }
      pictures(); wake();
    }
    function wake() { if (!asked && on && seen && !document.hidden) asked = requestAnimationFrame(run); }
    if (calm.matches) step = STOP;
    let begun = false;
    new IntersectionObserver(e => { seen = e.at(-1).isIntersecting; if (seen && !begun) { begun = true; if (!calm.matches) { on = true; draw(); } } wake(); }, { threshold: .4 }).observe(game);
    document.addEventListener("visibilitychange", wake);
    draws.push(draw);
  }
})();
