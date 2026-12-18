/* PO-JEPA project site: shared runtime.
   - SITE.sections (assets/sections.js) is the single registry of pages; the top nav and the landing-page tiles are built from it.
   - SITE.add({...}) registers translation strings (assets/i18n/*.js). Elements carry data-i18n="key" (innerHTML),
     data-i18n-alt / data-i18n-title / data-i18n-aria (attributes). The HTML keeps the English text as no-JS fallback.
   - Language: default English; the toggle switches to Chinese; remembered in localStorage; ?lang=zh|en overrides.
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
  var KEY = "pojepa-site-lang", html = document.documentElement;

  function root() { return document.body.getAttribute("data-root") || "./"; }

  function buildNav() {
    var host = document.getElementById("site-nav"); if (!host) return;
    var here = document.body.getAttribute("data-page"), r = root();
    var links = SITE.sections.filter(function (s) { return s.nav !== false; }).map(function (s) {
      var cls = (s.id === here ? "active" : "") + (s.status === "soon" ? " soon" : "");
      var cur = (cls.trim() ? ' class="' + cls.trim() + '"' : "") + (s.id === here ? ' aria-current="page"' : "");
      return '<a' + cur + ' href="' + r + s.href + '" data-i18n="nav.' + s.id + '">' + (SITE.t("nav." + s.id, "en") || s.id) + "</a>";
    }).join("");
    host.className = "topnav";
    host.setAttribute("aria-label", "Site");
    host.innerHTML = '<div class="inner"><a class="brand" href="' + r + 'index.html">PO-JEPA</a>' +
      '<div class="links">' + links + "</div>" +
      '<button class="lang-toggle" type="button" aria-pressed="false" data-i18n-aria="ui.lang_aria" aria-label="Switch language to Chinese">' +
      '<span class="t-en">EN</span><span class="t-zh">中文</span></button></div>';
  }

  function buildTiles() {
    var r = root();
    var all = SITE.sections.filter(function (s) { return s.tile !== false && s.id !== "home"; });
    document.querySelectorAll("[data-section-tiles]").forEach(function (host) {
      host.innerHTML = all.filter(function (s) { return s.status !== "soon"; }).map(function (s) {
        var thumb = s.thumb ? '<img src="' + r + s.thumb + '" alt="" loading="lazy">' : '<div class="tile-ph" aria-hidden="true"></div>';
        return '<a class="tile" href="' + r + s.href + '">' + thumb + '<div class="body">' +
          '<h3><span data-i18n="nav.' + s.id + '"></span> <span class="badge ' + s.status + '" data-i18n="status.' + s.status + '"></span></h3>' +
          '<p data-i18n="tile.' + s.id + '"></p></div></a>';
      }).join("");
    });
    /* placeholder pages: a compact list instead of empty tiles */
    document.querySelectorAll("[data-section-planned]").forEach(function (host) {
      host.innerHTML = all.filter(function (s) { return s.status === "soon"; }).map(function (s) {
        return '<li><a href="' + r + s.href + '" data-i18n="nav.' + s.id + '"></a> <span class="muted">— </span>' +
          '<span class="muted" data-i18n="tile.' + s.id + '"></span></li>';
      }).join("");
    });
  }

  function apply(lang) {
    html.setAttribute("data-lang", lang);
    html.setAttribute("lang", lang === "zh" ? "zh-CN" : "en");
    try { localStorage.setItem(KEY, lang); } catch (e) {}
    document.querySelectorAll("[data-i18n]").forEach(function (el) {
      var v = SITE.t(el.getAttribute("data-i18n"), lang);
      if (v == null) return;
      if (el.tagName === "TITLE") el.textContent = v; else el.innerHTML = v;
    });
    [["data-i18n-alt", "alt"], ["data-i18n-title", "title"], ["data-i18n-aria", "aria-label"]].forEach(function (p) {
      document.querySelectorAll("[" + p[0] + "]").forEach(function (el) {
        var v = SITE.t(el.getAttribute(p[0]), lang); if (v != null) el.setAttribute(p[1], v);
      });
    });
    // language-specific images (e.g. charts with Chinese axis labels): data-src-en / data-src-zh
    document.querySelectorAll("[data-src-" + lang + "]").forEach(function (el) {
      el.setAttribute("src", el.getAttribute("data-src-" + lang));
    });
    document.querySelectorAll(".lang-toggle").forEach(function (b) { b.setAttribute("aria-pressed", lang === "zh" ? "true" : "false"); });
  }
  SITE.setLang = apply;

  function initial() {
    var q = new URLSearchParams(location.search).get("lang"); if (q === "zh" || q === "en") return q;
    try { if (localStorage.getItem(KEY) === "zh") return "zh"; } catch (e) {}
    return "en";
  }

  function copyButtons() {
    document.querySelectorAll("[data-copy]").forEach(function (b) {
      b.addEventListener("click", function () {
        var t = document.getElementById(b.getAttribute("data-copy"));
        if (t && navigator.clipboard) navigator.clipboard.writeText(t.textContent);
      });
    });
  }

  function init() {
    buildNav(); buildTiles(); apply(initial()); copyButtons();
    document.querySelectorAll(".lang-toggle").forEach(function (b) {
      b.addEventListener("click", function () { apply(html.getAttribute("data-lang") === "en" ? "zh" : "en"); });
    });
  }
  html.setAttribute("data-lang", initial());
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init); else init();
})();
