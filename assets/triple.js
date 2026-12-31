/* One clock for three silent films. Load after the figures, before DOMContentLoaded
   so site.js leaves autoplay to this player. Also used without scenes.css. */
(() => {
  const site = window.SITE = window.SITE || {};
  const fallback = {
    "player.play": { en: "Play", zh: "播放" },
    "player.pause": { en: "Pause", zh: "暂停" },
    "player.half": { en: "Half speed", zh: "半速播放" },
    "player.back": { en: "One step back", zh: "后退一步" },
    "player.next": { en: "One step forward", zh: "前进一步" },
    "player.step": { en: "Step", zh: "步" }
  };
  const players = new WeakMap();
  const motion = matchMedia("(prefers-reduced-motion: reduce)");
  const style = document.createElement("style");
  style.textContent = `
    .triple-bar { display:flex; grid-column:1/-1; align-items:center; flex-wrap:wrap;
      gap:6px; width:100%; font-size:14px; color:var(--ink,#202428); }
    .triple-bar button { cursor:pointer; min-height:40px; min-width:40px; padding:0 .6rem;
      font:inherit; color:inherit; background:white; border:1px solid var(--line-strong,#bbc4cd); border-radius:6px; }
    .triple-bar button:first-child { min-width:5em; color:white; background:var(--accent,#165caa); border-color:transparent; }
    .triple-bar button[aria-pressed=true] { background:var(--accent-soft,#ebf3ff); color:var(--accent,#165caa); border-color:currentColor; }
    .triple-bar button:hover { border-color:var(--ink,#202428); }
    .triple-bar input { flex:1 1 6rem; min-width:60px; height:36px; margin:0 .5rem; accent-color:var(--accent,#165caa); }
    .triple-bar output { min-width:4.5em; text-align:right; font-variant-numeric:tabular-nums; }
    @media(max-width:32rem) {
      .triple-bar input { order:-2; flex-basis:65%; margin:0; }
      .triple-bar output { order:-1; }
      .triple-bar button { flex:auto; min-height:44px; }
    }`;
  document.head.append(style);

  function create(root) {
    let videos, picture = 0, steps, visible = false, running = !motion.matches;
    let slow = false, raf, due, pending = true;
    // Only the Systems page supplies a plot. It reads this clock, including half steps.
    const plot = site.createScenePlot?.(root);
    const bar = document.createElement("div");
    bar.className = "triple-bar";
    bar.innerHTML = '<button type="button"></button><button type="button" aria-pressed="false">½×</button>' +
      '<button type="button">−1</button><button type="button">+1</button>' +
      '<input type="range" min="0" step="0.5" value="0"><output aria-live="off"></output>';
    root.append(bar);
    const [play, half, back, next, slider, count] = bar.children;
    const lang = () => document.documentElement.dataset.lang === "zh" ? "zh" : "en";
    const t = key => site.strings?.[key] ? site.t(key, lang()) : fallback[key]?.[lang()] || "";
    function labels() {
      const scene = root.dataset.triple;
      if (plot) count.dataset.unit = t("player.step");
      const prefix = plot ? t(scene === "push_off" ? "compare.pushOff" : "scene." + scene) +
        (lang() === "zh" ? "，" : ", ") : "";
      play.textContent = t(running ? "player.pause" : "player.play");
      if (plot) play.setAttribute("aria-label", prefix + play.textContent);
      for (const [el, key] of [[half,"player.half"], [back,"player.back"], [next,"player.next"], [slider,"player.step"]]) {
        el.title = t(key);
        el.setAttribute("aria-label", prefix + el.title);
      }
    }
    new MutationObserver(labels).observe(document.documentElement, {attributeFilter:["data-lang"]});

    function display() {
      const sample = Math.min(2 * steps, picture);
      slider.value = sample / 2;
      count.value = slider.value + " / " + steps;
      slider.setAttribute("aria-valuetext", count.value);
      plot?.(root.dataset.triple, sample);
      site.onClipStep?.(root.dataset.triple, sample / 2);
    }

    // Never advance past an outstanding seek. Native playback would give
    // each decoder its own clock, including during buffering and looping.
    function tick(now) {
      raf = null;
      if (!visible || document.hidden || !(running || pending)) return;
      if (videos.some(v => v.readyState < 2 || v.seeking)) {
        return; // loadeddata / seeked wakes us
      }
      const period = 1000 / 32 * (slow ? 2 : 1);
      if (pending || now >= due) {
        if (!pending) picture = (picture + 1) % (2 * steps + 13);
        due = (pending || !due || now - due > period ? now : due) + period;
        pending = false;
        for (const v of videos) v.currentTime = picture / 32;
        display();
      }
      wake();
    }
    function wake() {
      if (!raf && visible && !document.hidden && (running || pending)) raf = requestAnimationFrame(tick);
    }
    function setRunning(on) {
      if (running !== on) {
        running = on;
        labels();
      }
      due = null;
      wake();
    }
    // Report only deliberate changes, never the stream of playback samples.
    function userChange(on) {
      setRunning(on);
      root.dispatchEvent(new CustomEvent("clipchange", {
        detail: {running, step: Math.min(steps, picture / 2)}
      }));
    }
    function seek(step) {
      picture = 2 * Math.min(steps, Math.max(0, step));
      pending = true;
      display();
      userChange(false);
    }
    play.onclick = () => userChange(!running);
    half.onclick = () => {
      slow = !slow;
      half.setAttribute("aria-pressed", String(slow));
      due = null;
    };
    // The thumb can land on either picture in a step. Buttons and arrow
    // keys move one whole step from that exact position, even after a pause.
    const move = delta => seek(slider.valueAsNumber + delta);
    back.onclick = () => move(-1);
    next.onclick = () => move(1);
    slider.oninput = () => seek(slider.valueAsNumber);
    slider.onkeydown = event => {
      const delta = {ArrowRight: 1, ArrowUp: 1, ArrowLeft: -1, ArrowDown: -1}[event.key];
      if (!delta) return;
      event.preventDefault();
      move(delta);
    };
    motion.addEventListener("change", () => setRunning(!motion.matches));
    document.addEventListener("visibilitychange", wake);
    // Do not fetch the other systems while the reader is looking at this one.
    let unloaded = false;
    function load() {
      if (!unloaded || (!visible && plot)) return;
      unloaded = false;
      for (const video of videos) {
        video.preload = "auto";
        site.whole?.(video);
      }
    }
    new IntersectionObserver(entries => {
      visible = entries.at(-1).isIntersecting;
      load();
      due = null;
      wake();
    }).observe(root);

    let shown;
    const previous = new WeakMap();
    const reload = ({target}) => {
      if (plot && target.src.startsWith("blob:")) previous.set(target, target.src);
      pending = true;
      wake();
    };
    const stopNative = event => event.target.pause();
    return function reset() {
      videos = [...root.querySelectorAll("figure[data-law] video")];
      if (videos.length !== 3) return;
      if (!bar.isConnected) root.append(bar);
      steps = ({ spring:96, thrown_ball:60, push_off:32 })[root.dataset.triple] || 64;
      slider.max = steps;
      // The same films with or without arrows: stay on the same step.
      if (shown !== root.dataset.triple) picture = 0;
      shown = root.dataset.triple;
      pending = true;
      for (const v of videos) {
        // The stills illustrate different parts of a run. Keep them for
        // native controls without script, never above the plot at step zero.
        if (plot) v.removeAttribute("poster");
        v.autoplay = v.controls = false;
        v.pause();
        const old = previous.get(v);
        if (old && old !== v.src) {
          URL.revokeObjectURL(old);
          previous.delete(v);
        }
        v.addEventListener("play", stopNative);
        v.addEventListener("loadedmetadata", reload);
        for (const event of ["loadeddata", "canplay", "seeked"]) v.addEventListener(event, wake);
      }
      unloaded = true;
      load();
      labels();
      display();
      wake();
    };
  }

  function refresh(el) {
    if (!players.has(el)) players.set(el, create(el));
    players.get(el)();
  }
  site.triple = { refresh };
  document.querySelectorAll("[data-triple]").forEach(refresh);
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", () => {
    document.querySelectorAll("[data-triple]").forEach(el => { if (!players.has(el)) refresh(el); });
  });
})();
