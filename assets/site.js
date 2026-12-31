/* PO-JEPA project site: shared runtime.
   - SITE.sections (assets/sections.js) is the single registry of pages; the top nav and the landing-page tiles are built from it.
   - SITE.add({...}) registers translation strings (assets/i18n/*.js). Elements carry data-i18n="key" (innerHTML; also works on
     <text>, <tspan>, <title>, <desc> inside inline SVG), data-i18n-alt / -title / -aria / -content (attributes).
     The HTML keeps the English text as no-JS fallback; an element whose key is missing keeps that text.
   - Language: default English; the toggle switches to Chinese; remembered in localStorage; ?lang=zh|en overrides.
   - Media per language: data-src-en / data-src-zh on <img>, <video>, <source>; data-poster-en / data-poster-zh on <video>.
     A video keeps its position, speed and paused state when its source is swapped.
   - Every <video controls> gets a 1x / 0.5x speed button (opt out: data-no-speed on the video or any ancestor).
   - Autoplaying clips play only while on screen; none autoplays under prefers-reduced-motion.
   - Videos inside a closed <details> load when it is opened (write preload="none" on them in the HTML).
   - Narrow screens: the nav folds behind a menu button when site.css sets --nav-collapse: 1 on .topnav (one place for the breakpoint).
   Works from file:// (no fetch, no modules). */
(function () {
  var SITE = window.SITE = window.SITE || {};
  SITE.strings = SITE.strings || {};
  SITE.sections = SITE.sections || [];
  SITE.add = function (dict) { for (var k in dict) if (Object.prototype.hasOwnProperty.call(dict, k)) SITE.strings[k] = dict[k]; };
  SITE.t = function (key, lang) {
    var e = SITE.strings[key]; if (!e) return null;
    return e[lang] != null ? e[lang] : e.en;
  };
  /* Built-in texts for the controls made here. assets/i18n/common.js loads later and overrides any of them. */
  var BUILTIN = {
    "ui.menu":       { en: "Menu", zh: "菜单" },
    "ui.nav_aria":   { en: "Site sections", zh: "站内导航" },
    "ui.speed":      { en: "Speed", zh: "速度" },
    "ui.speed_aria": { en: "Play at half speed (0.5×)", zh: "半速播放（0.5×）" },
    "ui.clip_title": { en: "Click to pause or play", zh: "点击暂停或播放" }
  };
  for (var b in BUILTIN) if (!SITE.strings[b]) SITE.strings[b] = BUILTIN[b];

  var KEY = "pojepa-site-lang", html = document.documentElement, SVG_NS = "http://www.w3.org/2000/svg";
  var LANG_TAG = { en: "en", zh: "zh-Hans" };
  var reduceMotion = !!(window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches);

  function all(sel, from) { return Array.prototype.slice.call((from || document).querySelectorAll(sel)); }
  function root() { return document.body.getAttribute("data-root") || "./"; }
  function ready(fn) { if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", fn); else fn(); }
  function play(v) { var p = v.play(); if (p && p.catch) p.catch(function () {}); }

  /* ---------- navigation and landing tiles ---------- */
  function buildNav() {
    var host = document.getElementById("site-nav"); if (!host) return;
    var here = document.body.getAttribute("data-page"), r = root();
    var links = SITE.sections.filter(function (s) { return s.nav !== false; }).map(function (s) {
      var cls = (s.id === here ? "active" : "") + (s.status === "soon" ? " soon" : "");
      var cur = (cls.trim() ? ' class="' + cls.trim() + '"' : "") + (s.id === here ? ' aria-current="page"' : "");
      return '<a' + cur + ' href="' + r + s.href + '" data-i18n="nav.' + s.id + '">' + (SITE.t("nav." + s.id, "en") || s.id) + "</a>";
    }).join("");
    host.className = "topnav";
    host.setAttribute("data-i18n-aria", "ui.nav_aria");
    host.setAttribute("aria-label", "Site sections");
    host.innerHTML = '<div class="inner"><a class="brand" href="' + r + 'index.html">PO-JEPA</a>' +
      '<button class="nav-toggle" type="button" aria-expanded="false" aria-controls="site-nav-links" hidden>' +
      '<span class="nav-bars" aria-hidden="true"></span><span data-i18n="ui.menu">Menu</span></button>' +
      '<div class="links" id="site-nav-links">' + links + "</div>" +
      '<button class="lang-toggle" type="button" aria-pressed="false" data-i18n-aria="ui.lang_aria" aria-label="Switch language to Chinese">' +
      '<span class="t-en">EN</span><span class="t-zh">中文</span></button></div>';
    foldingNav(host);
    nextPage(here, r);
  }

  /* The way on at the foot of every page: the next page in the order of the nav (the first one from the landing page). */
  function nextPage(here, r) {
    var foot = document.querySelector("footer .inner"), at = SITE.sections.map(function (s) { return s.id; }).indexOf(here);
    if (!foot) return;
    foot.insertAdjacentHTML("afterbegin", fork());
    var next = SITE.sections[at + 1]; if (!next) return;
    foot.insertAdjacentHTML("afterbegin", '<p class="next-page"><a href="' + r + next.href + '"><span data-i18n="ui.next">Next: </span><b data-i18n="nav.' +
      next.id + '">' + SITE.t("nav." + next.id, "en") + '</b></a></p>');
  }

  /* The idea of the site in one line: the two laws of the first picture (same numbers as hero.js), nine film lengths long. */
  function fork() {
    var G = .2, K = .220434, W0 = 1.003963, C = -.000305, T = 9, W = 1240, H = 210, a = "", b = "";
    for (var i = 0; i <= 120; i++) {
      var t = T * i / 120, x = (W * i / 120).toFixed(1);
      a += (i ? "L" : "M") + x + " " + (H - 8 - 38 * (1 - Math.exp(-G * t)) / G).toFixed(1);
      b += (i ? "L" : "M") + x + " " + (H - 8 - 38 * (C + Math.log(1 + K * W0 * t) / K)).toFixed(1);
    }
    return '<figure class="fork" data-draw><svg viewBox="0 0 ' + W + " " + H + '" preserveAspectRatio="none" aria-hidden="true"><rect class="film-part" width="' + (W / T).toFixed(1) + '" height="' + H +
      '"/><path class="fa" d="' + a + '"/><path class="fb" d="' + b + '"/></svg><figcaption data-i18n="ui.fork">' + SITE.t("ui.fork", "en") + "</figcaption></figure>";
  }

  /* Curves over time are drawn from left to right when they first come into view, bars grow to their value. */
  function drawOnce() {
    var found = all("[data-draw], .exam .panels svg, .lf .panels svg, .share-bar, .err-track");
    if (reduceMotion || !("IntersectionObserver" in window)) return;
    html.classList.add("draws");
    var io = new IntersectionObserver(function (entries) {
      entries.forEach(function (e) { if (e.isIntersecting) { e.target.watched.forEach(function (el) { el.classList.add("is-drawn"); }); io.unobserve(e.target); } });
    }, { threshold: .2 });
    /* a clipped picture counts as out of view, so its parent is watched */
    found.forEach(function (el) { el.classList.add("to-draw"); (el.parentNode.watched = el.parentNode.watched || []).push(el); io.observe(el.parentNode); });
  }

  /* The stylesheet decides when the nav folds (--nav-collapse: 1 on .topnav inside a media query). Without that rule the
     button stays hidden and the nav is the plain row of links. */
  function foldingNav(host) {
    var btn = host.querySelector(".nav-toggle"), links = host.querySelector(".links");
    function isOpen() { return btn.getAttribute("aria-expanded") === "true"; }
    function setOpen(open) {
      btn.setAttribute("aria-expanded", open ? "true" : "false");
      host.classList.toggle("nav-open", open);
    }
    function measure() {
      var fold = parseInt(window.getComputedStyle(host).getPropertyValue("--nav-collapse"), 10) === 1;
      if (fold === host.classList.contains("nav-fold")) return;
      host.classList.toggle("nav-fold", fold);
      btn.hidden = !fold;
      setOpen(false);
    }
    btn.addEventListener("click", function () { setOpen(!isOpen()); });
    links.addEventListener("click", function (e) { if (e.target.closest("a")) setOpen(false); });
    document.addEventListener("keydown", function (e) {
      if (e.key === "Escape" && isOpen()) { setOpen(false); btn.focus(); }
    });
    document.addEventListener("click", function (e) { if (isOpen() && !host.contains(e.target)) setOpen(false); });
    host.addEventListener("focusout", function (e) { if (isOpen() && e.relatedTarget && !host.contains(e.relatedTarget)) setOpen(false); });
    window.addEventListener("resize", measure);
    window.addEventListener("load", measure);   // in case the stylesheet arrives after this script
    window.addEventListener("pageshow", function () { setOpen(false); });   // back button: never return to an open menu
    measure();
  }

  function buildTiles() {
    var r = root();
    var pages = SITE.sections.filter(function (s) { return s.tile !== false && s.id !== "home"; });
    all("[data-section-tiles]").forEach(function (host) {
      host.innerHTML = pages.filter(function (s) { return s.status !== "soon"; }).map(function (s) {
        var thumb = s.thumb ? '<img src="' + r + s.thumb + '" alt="" loading="lazy">' : '<div class="tile-ph" aria-hidden="true"></div>';
        return '<a class="tile" href="' + r + s.href + '">' + thumb + '<div class="body">' +
          '<h3><span data-i18n="nav.' + s.id + '"></span> <span class="badge ' + s.status + '" data-i18n="status.' + s.status + '"></span></h3>' +
          '<p data-i18n="tile.' + s.id + '"></p></div></a>';
      }).join("");
    });
    /* pages without content yet: a compact list instead of empty tiles */
    all("[data-section-planned]").forEach(function (host) {
      host.innerHTML = pages.filter(function (s) { return s.status === "soon"; }).map(function (s) {
        return '<li><a href="' + r + s.href + '" data-i18n="nav.' + s.id + '"></a> <span class="muted">— </span>' +
          '<span class="muted" data-i18n="tile.' + s.id + '"></span></li>';
      }).join("");
    });
  }

  /* ---------- language: text ---------- */
  function plain(v) {   // tags dropped, entities decoded: for <title> and <desc>, which hold text only
    var t = document.createElement("textarea"); t.innerHTML = v.replace(/<\/?[a-z][^>]*>/gi, ""); return t.value;
  }
  function svgMarkup(v) {   // HTML inline tags do not render inside SVG text: map the common ones to <tspan>, drop the rest
    return v.replace(/<(b|strong)(\s[^>]*)?>/gi, '<tspan font-weight="700">').replace(/<(i|em)(\s[^>]*)?>/gi, '<tspan font-style="italic">')
      .replace(/<\/(b|strong|i|em)>/gi, "</tspan>").replace(/<(?!\/?tspan[\s>])\/?[a-z][^>]*>/gi, "");
  }
  function setText(el, v) {
    var tag = el.tagName.toLowerCase();
    if (tag === "title" || tag === "desc") el.textContent = plain(v);
    else el.innerHTML = el.namespaceURI === SVG_NS ? svgMarkup(v) : v;
  }

  /* ---------- language: images and videos ---------- */
  var closedDetails = "details:not([open])";
  function tucked(el) { var p = el.parentElement; return !!(p && p.closest(closedDetails)); }   // inside a closed <details>

  /* Set attr from data-<attr>-<lang>. If only the other language is given, go back to what the HTML had. True if it changed. */
  function swapAttr(el, attr, lang) {
    var en = el.getAttribute("data-" + attr + "-en"), zh = el.getAttribute("data-" + attr + "-zh");
    if (en == null && zh == null) return false;
    var memo = "_html_" + attr;
    if (!(memo in el)) el[memo] = el.getAttribute(attr);
    var want = lang === "zh" ? zh : en;
    if (want == null) want = el[memo];
    if (want == null || want === el.getAttribute(attr)) return false;
    el.setAttribute(attr, want);
    return true;
  }

  function swapVideo(v, lang) {
    if (!(tucked(v) && !v.hasAttribute("poster"))) swapAttr(v, "poster", lang);   // a poster left out on purpose waits for opening
    var state = { t: v.currentTime, playing: !v.paused && !v.ended };   // read first: a new src resets both
    var changed = swapAttr(v, "src", lang), fromSource = false;
    all("source", v).forEach(function (s) { if (swapAttr(s, "src", lang)) fromSource = true; });
    if (!changed && !fromSource) return;
    if (fromSource) {
      /* Put the new address on the <video> itself: unlike load(), that respects preload="none". */
      var pick = all("source", v).filter(function (s) { return !s.type || v.canPlayType(s.type); })[0];
      if (pick) v.setAttribute("src", pick.getAttribute("src"));
    }
    if ((state.playing || state.t > 0) && v.preload === "none") v.preload = "metadata";
    if (v._keep) return;   // switched again before the last source had loaded: the first remembered state still holds
    v._keep = state;
    v.addEventListener("loadedmetadata", function back() {
      v.removeEventListener("loadedmetadata", back);
      v._keep = null;
      if (state.t > 0) v.currentTime = isFinite(v.duration) ? Math.min(state.t, v.duration) : state.t;
      if (state.playing && v.paused) play(v);
    });
    /* the speed survives because the button sets defaultPlaybackRate too */
  }

  function apply(lang) {
    html.setAttribute("data-lang", lang);
    html.setAttribute("lang", LANG_TAG[lang] || lang);
    try { localStorage.setItem(KEY, lang); } catch (e) {}
    all("[data-i18n]").forEach(function (el) {
      var v = SITE.t(el.getAttribute("data-i18n"), lang);
      if (v != null) setText(el, v);
    });
    [["data-i18n-alt", "alt"], ["data-i18n-title", "title"], ["data-i18n-aria", "aria-label"], ["data-i18n-content", "content"]].forEach(function (p) {
      all("[" + p[0] + "]").forEach(function (el) {
        var v = SITE.t(el.getAttribute(p[0]), lang); if (v != null) el.setAttribute(p[1], plain(v));
      });
    });
    all("video").forEach(function (v) { swapVideo(v, lang); });
    all("[data-src-en], [data-src-zh]").forEach(function (el) {
      if (!el.closest("video")) swapAttr(el, "src", lang);   // e.g. charts with Chinese axis labels
    });
    all(".lang-toggle").forEach(function (b) { b.setAttribute("aria-pressed", lang === "zh" ? "true" : "false"); });
    /* A link to another page of this site carries the language, so that a copied address keeps it. */
    all('a[href*=".html"]').forEach(function (link) {
      var to = link.getAttribute("href"); if (/^[a-z]+:/i.test(to)) return;
      var part = to.split("#"), path = part[0].split("?")[0];
      link.setAttribute("href", path + (lang === "zh" ? "?lang=zh" : "") + (part[1] ? "#" + part[1] : ""));
    });
  }
  SITE.setLang = apply;

  function initial() {
    var q = new URLSearchParams(location.search).get("lang"); if (q === "zh" || q === "en") return q;
    try { if (localStorage.getItem(KEY) === "zh") return "zh"; } catch (e) {}
    return "en";
  }

  /* ---------- small controls ---------- */
  function copyButtons() {
    all("[data-copy]").forEach(function (b) {
      b.addEventListener("click", function () {
        var t = document.getElementById(b.getAttribute("data-copy"));
        if (t && navigator.clipboard) navigator.clipboard.writeText(t.textContent);
      });
    });
  }

  /* 1x / 0.5x button under every video that has player controls (the landing-page clips have none). */
  function speedButtons() {
    all("video[controls]").forEach(function (v) {
      if (v.closest("[data-no-speed], .tgrid")) return;
      var bar = document.createElement("div"); bar.className = "video-tools";
      bar.innerHTML = '<button class="speed-toggle" type="button" aria-pressed="false" data-i18n-aria="ui.speed_aria">' +
        '<span class="speed-label" data-i18n="ui.speed"></span><span class="r1">1×</span> <span class="r05">0.5×</span></button>';
      var btn = bar.firstChild;
      btn.addEventListener("click", function () {
        var slow = btn.getAttribute("aria-pressed") !== "true";
        v.defaultPlaybackRate = v.playbackRate = slow ? 0.5 : 1;
      });
      /* also follows the speed menu of the browser's own player */
      v.addEventListener("ratechange", function () { btn.setAttribute("aria-pressed", v.playbackRate === 0.5 ? "true" : "false"); });
      v.parentNode.insertBefore(bar, v.nextSibling);
    });
  }

  /* ---------- video loading and autoplay ---------- */
  /* Videos in a closed <details> load on opening. The HTML should say preload="none"; this is the safety net. */
  function lazyDetails() {
    var held = all("details video").filter(tucked);
    held.forEach(function (v) { v._preload = v.preload && v.preload !== "none" ? v.preload : "metadata"; v.preload = "none"; });
    if (!held.length) return;
    document.addEventListener("toggle", function (e) {   // toggle does not bubble: listen in the capture phase
      if (!e.target.open) return;
      all("video", e.target).forEach(function (v) {
        if (!v._preload || tucked(v)) return;
        v.preload = v._preload; v._preload = null;
        swapVideo(v, html.getAttribute("data-lang"));   // brings in a poster that was left out
        if (v.readyState === 0) v.load();
      });
    }, true);
  }

  /* Hand a clip to the player as one whole file. Some hosts do not serve parts of a file, and then a seek jumps back
     to the start. data-clip keeps the real address. Opened from a folder, or if the fetch fails, the address stays. */
  SITE.whole = function (v) {
    var url = /^blob:/.test(v.src) ? v.dataset.clip : v.src || v.dataset.clip;
    if (!url || !/^http/.test(url) || (v.dataset.clip === url && !v.getAttribute("src"))) return;
    if (/^blob:/.test(v.src) && v.dataset.clip === url) return;
    v.dataset.clip = url;
    v.removeAttribute("src"); v.load();
    fetch(url).then(function (r) { if (!r.ok) throw r; return r.blob(); }).then(function (b) {
      if (v.dataset.clip === url) v.src = URL.createObjectURL(b);
    }).catch(function () { if (v.dataset.clip === url) v.src = url; });
  };

  /* Autoplaying clips play only while on screen (a page can hold a dozen); a clip the reader paused stays paused.
     The autoplay attribute is taken off so that only this code starts clips; otherwise the browser would restart a paused
     clip when its source is swapped, and load clips that sit in a closed <details>. */
  function autoplayOnScreen() {
    var vids = all("video[autoplay]");
    if (window.matchMedia) window.matchMedia("(prefers-reduced-motion: reduce)").addEventListener("change", function (e) {
      if (e.matches) vids.forEach(function (v) { if (!v.paused) v.pause(); v._userPaused = true; });
    });
    if (reduceMotion) { vids.forEach(function (v) { v.removeAttribute("autoplay"); v.pause(); if (!v.closest(".tgrid")) v.setAttribute("controls", ""); }); return; }
    if (!vids.length || !("IntersectionObserver" in window)) return;
    var io = new IntersectionObserver(function (entries) {
      entries.forEach(function (e) {
        var v = e.target;
        if (e.isIntersecting) { if (!v._userPaused && v.paused) play(v); }
        else if (!v.paused) { v._autoPausing = true; v.pause(); }
      });
    }, { threshold: 0.15 });
    vids.forEach(function (v) {
      v.removeAttribute("autoplay");
      /* "pause" arrives after pause() has returned, so the handler is what clears the flag */
      v.addEventListener("pause", function () { if (v._autoPausing) v._autoPausing = false; else v._userPaused = true; });
      v.addEventListener("play", function () { v._userPaused = false; v._autoPausing = false; });
      io.observe(v);
    });
  }

  /* Home teaser: click a clip to pause/resume it; one button pauses or plays all. */
  function teaserGrid() {
    var grid = document.querySelector(".tgrid"); if (!grid) return;
    var vids = all("video", grid), btn = document.createElement("button");
    btn.type = "button"; btn.className = "tgrid-toggle";
    function label(paused) {
      btn.innerHTML = paused ? '<span lang="en">▶ Play all clips</span><span lang="zh">▶ 播放全部</span>'
                             : '<span lang="en">❚❚ Pause all clips</span><span lang="zh">❚❚ 暂停全部</span>';
    }
    function setAll(on) { vids.forEach(function (v) { if (on) play(v); else { v.pause(); v._userPaused = true; } }); label(!on); }
    vids.forEach(function (v) {
      v.style.cursor = "pointer"; v.setAttribute("data-i18n-title", "ui.clip_title");
      v.addEventListener("click", function () { if (v.paused) play(v); else v.pause(); });
    });
    btn.addEventListener("click", function () { setAll(vids.every(function (v) { return v.paused; })); });
    grid.parentNode.insertBefore(btn, grid.nextSibling);
    label(reduceMotion);
  }

  /* Long pages: a button back to the top (and to the on-page contents). */
  function toTop() {
    if (document.documentElement.scrollHeight < 4 * window.innerHeight) return;
    var a = document.createElement("a"); a.className = "to-top"; a.href = "#main";
    a.setAttribute("data-i18n-aria", "ui.to_top"); document.body.appendChild(a);
    a.setAttribute("aria-label", SITE.t("ui.to_top", html.getAttribute("data-lang")) || "Back to top");
    var waiting = false, last = window.scrollY, rest;
    /* Only while the reader moves up: going down it would cover the end of a caption. */
    function show() {
      var y = window.scrollY;
      if (Math.abs(y - last) > 4) { a.classList.toggle("is-on", y < last && y > 1.5 * window.innerHeight); last = y; }
      clearTimeout(rest); rest = setTimeout(function () { if (!a.matches(":hover, :focus")) a.classList.remove("is-on"); }, 2500);
      waiting = false;
    }
    window.addEventListener("scroll", function () { if (!waiting) { waiting = true; requestAnimationFrame(show); } }, { passive: true });
  }

  function init() {
    buildNav(); buildTiles(); drawOnce(); speedButtons(); teaserGrid();
    autoplayOnScreen(); lazyDetails();
    apply(initial()); copyButtons(); window.addEventListener("load", toTop);
    all(".lang-toggle").forEach(function (b) {
      b.addEventListener("click", function () {
        var lang = html.getAttribute("data-lang") === "en" ? "zh" : "en", url = new URL(location.href);
        apply(lang);
        url.searchParams.set("lang", lang);   // a reload or a copied address keeps the language and the place
        try { history.replaceState(history.state, "", url); } catch (e) {}
      });
    });
  }
  html.setAttribute("data-lang", initial());
  html.setAttribute("lang", LANG_TAG[initial()]);
  ready(init);
})();
