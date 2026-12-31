(() => {
  // Enable each dependency when its files have been added to the site.
  const EXAM_CLIPS = true; // true selects spring_on.mp4 and spring_again.mp4
  const SHARED_PLAYER = true;

  const root = document.body.dataset.root + "assets/";
  const media = root + "media/scenes/";
  if (EXAM_CLIPS) {
    document.querySelectorAll("[data-question]").forEach(video => {
      const name = media + "spring_" + video.dataset.question;
      video.poster = name + ".jpg";
      video.src = name + ".mp4";
    });
    const help = document.querySelector("[data-help]");
    if (help) help.hidden = false;
    const example = document.querySelector("[data-example]");
    if (example) example.hidden = true;
  }

  const group = document.querySelector("[data-triple]");
  if (!group) {
    document.addEventListener("DOMContentLoaded", () => {
      document.querySelectorAll("[data-question]").forEach(examPlayer);
    });
    return;
  }

  // Keep the picture clear, with play, seek and the shared speed control below it.
  // The native controls stay in place if scripts are unavailable.
  function examPlayer(video) {
    const bar = video.nextElementSibling;
    if (!bar?.classList.contains("video-tools")) return;
    const playButton = document.createElement("button");
    playButton.type = "button";
    playButton.className = "clip-action";
    const seek = document.createElement("input");
    seek.type = "range";
    seek.min = seek.value = 0;
    seek.step = 0.1;
    seek.dataset.i18nAria = "fig.position";
    seek.setAttribute("aria-label", SITE.t("fig.position", document.documentElement.dataset.lang));
    function update() {
      const key = video.paused ? "fig.videoPlay" : "fig.videoPause";
      playButton.dataset.i18n = key;
      playButton.textContent = SITE.t(key, document.documentElement.dataset.lang);
    }
    function progress() {
      if (Number.isFinite(video.duration)) {
        seek.max = video.duration;
        seek.value = video.currentTime;
      }
    }
    function toggle() {
      if (video.paused) play(video);
      else video.pause();
    }
    playButton.addEventListener("click", toggle);
    video.addEventListener("click", toggle);
    video.addEventListener("play", update);
    video.addEventListener("pause", update);
    video.addEventListener("loadedmetadata", progress);
    video.addEventListener("timeupdate", progress);
    seek.addEventListener("input", () => {
      video.pause();
      video.currentTime = Number(seek.value);
    });
    update();
    progress();
    SITE.whole(video);
    video.controls = false;
    bar.prepend(playButton, seek);
  }

  // One sentence on how far apart the marks are. It follows the clips on screen,
  // and is announced only when the reader pauses or picks a step.
  const gapLine = document.querySelector("[data-gap]"), gapSaid = document.querySelector("[data-gap-said]");
  let shownStep = 0;
  function gapWords() {
    const row = SITE.clipGaps[group.dataset.triple], at = Math.min(row.length - 1, Math.max(0, Math.round(shownStep * 2)));
    return SITE.t(row[at] === 0 ? "home.gap0" : row[at] < .1 ? "home.gapSmall" : "home.gap", document.documentElement.dataset.lang)
      .replace("{n}", at / 2).replace("{d}", row[at].toFixed(1));
  }
  function showGap() {
    const words = gapWords();
    if (gapLine.innerHTML !== words) gapLine.innerHTML = words;
  }
  SITE.onClipStep = (scene, step) => { shownStep = step; showGap(); };
  group.addEventListener("clipchange", event => {
    shownStep = event.detail.step;
    if (!event.detail.running) gapSaid.innerHTML = gapWords();
  });
  new MutationObserver(showGap).observe(document.documentElement, {attributeFilter: ["data-lang"]});

  if (SHARED_PLAYER) {
    // Give the shared player sole control before site.js collects autoplay clips.
    group.querySelectorAll("video").forEach(video => { video.autoplay = false; });
    const script = document.createElement("script");
    script.src = root + "triple.js";
    script.async = false;
    document.body.append(script);
  }

  function play(video) {
    video.play().catch(() => {}); // A new selection can interrupt a pending play.
  }

  function setup() {
    const videos = [...group.querySelectorAll("video")];
    const picker = document.querySelector(".picker");
    picker.hidden = false;
    if (!SITE.triple) {
      if (SHARED_PLAYER && !matchMedia("(prefers-reduced-motion: reduce)").matches) {
        videos.forEach(play);
      }
      const button = document.createElement("button");
      button.className = "play-group";
      button.dataset.i18n = "fig.toggle";
      button.textContent = SITE.t("fig.toggle", document.documentElement.dataset.lang);
      button.addEventListener("click", () => {
        const resume = videos.every(v => v.paused);
        videos.forEach(v => resume ? play(v) : v.pause());
      });
      group.after(button);
    }

    picker.addEventListener("click", event => {
      const choice = event.target.closest("[data-scene]");
      if (!choice || choice.dataset.scene === group.dataset.triple) return;
      const scene = choice.dataset.scene;
      const lang = document.documentElement.dataset.lang;
      const playing = videos.some(v => !v.paused);
      picker.querySelectorAll("button").forEach(b => b.setAttribute("aria-pressed", b === choice));
      group.dataset.triple = scene;
      const enlarge = document.querySelector("[data-enlarge]");
      if (enlarge) enlarge.href = document.body.dataset.root + "systems/index.html" + (lang === "zh" ? "?lang=zh" : "") + "#" + scene;
      group.querySelectorAll("[data-law]").forEach(figure => {
        const video = figure.querySelector("video");
        const caption = figure.querySelector("figcaption");
        const key = "law." + scene + "." + figure.dataset.law;
        const name = media + scene + "_" + figure.dataset.law;
        caption.dataset.i18n = video.dataset.i18nAria = key;
        caption.textContent = SITE.t(key, lang);
        video.setAttribute("aria-label", caption.textContent);
        video.poster = name + ".jpg";
        video.src = name + ".mp4";
      });
      if (SITE.triple) SITE.triple.refresh(group);
      else if (playing) videos.forEach(play);
    });
  }
  window.addEventListener("load", setup);
})();
