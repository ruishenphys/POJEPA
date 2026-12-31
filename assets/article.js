/* The contents of the article page: open beside the text, folded above it on narrow screens; the section being read is marked. */
(function () {
  var box = document.querySelector(".contents details"); if (!box) return;
  var narrow = window.matchMedia("(max-width: 72rem)");
  function fold() { box.open = !narrow.matches; }
  fold(); narrow.addEventListener("change", fold);
  var links = [].slice.call(box.querySelectorAll("a")), parts = links.map(function (a) { return document.getElementById(a.hash.slice(1)); });
  links.forEach(function (a) { a.addEventListener("click", function () { if (narrow.matches) box.open = false; }); });
  var waiting = false;
  function mark() {
    waiting = false;
    var at = 0, end = window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 4;
    parts.forEach(function (p, i) { if (end || p.getBoundingClientRect().top < window.innerHeight * .3) at = i; });
    links.forEach(function (a, i) { if (i === at) a.setAttribute("aria-current", "true"); else a.removeAttribute("aria-current"); });
  }
  window.addEventListener("scroll", function () { if (!waiting) { waiting = true; window.requestAnimationFrame(mark); } }, { passive: true });
  mark();
})();
