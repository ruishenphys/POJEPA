/* Default clip order. The laboratory, the key under each film and the path plots
   share both the paper palette and the marks used in monochrome. */
(() => {
  const site = window.SITE = window.SITE || {};
  const css = getComputedStyle(document.documentElement);
  const paper = css.getPropertyValue("--paper").trim();

  function law(token, dash, shape) {
    const color = css.getPropertyValue(token).trim();
    function stroke(ctx, points, width = 2.5) {
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.lineCap = ctx.lineJoin = "round";
      ctx.setLineDash(dash);
      ctx.beginPath();
      for (const [x, y] of points) ctx.lineTo(x, y);
      ctx.stroke();
      ctx.restore();
    }

    function marker(ctx, x, y, r = 5) {
      ctx.save();
      ctx.fillStyle = color;
      ctx.strokeStyle = paper;
      ctx.lineWidth = 1.5;
      ctx.setLineDash([]);
      ctx.beginPath();
      if (shape === "circle") ctx.arc(x, y, r, 0, 2 * Math.PI);
      if (shape === "square") ctx.rect(x - r, y - r, 2 * r, 2 * r);
      if (shape === "triangle") {
        ctx.moveTo(x, y - 1.3 * r);
        ctx.lineTo(x + 1.2 * r, y + r);
        ctx.lineTo(x - 1.2 * r, y + r);
        ctx.closePath();
      }
      ctx.fill();
      ctx.stroke();
      ctx.restore();
    }
    // The caller chooses where the key lives. Keep it outside any element
    // whose translated contents are replaced when the language changes.
    function createKey() {
      const key = document.createElement("canvas");
      key.className = "law-key";
      key.width = 104;
      key.height = 32;
      key.style.width = "52px";
      key.style.height = "16px";
      key.setAttribute("aria-hidden", "true");
      const ctx = key.getContext("2d");
      ctx.scale(2, 2);
      stroke(ctx, [[3, 8], [49, 8]]);
      marker(ctx, 26, 8);
      return key;
    }

    return Object.freeze({token, color, dash: Object.freeze(dash), shape, stroke, marker, createKey});
  }

  site.lawStyles = Object.freeze([
    law("--accent", [], "circle"),
    law("--baseline", [8, 5], "square"),
    law("--action", [1, 5], "triangle")
  ]);

  // One kind of law keeps one colour in every scene, as in the paper's figures. The order of the clips is no loss,
  // loss in proportion to the speed, the other law; for the spring: ordinary, with drag, stiffening.
  const [linear, square, free] = site.lawStyles;
  const usual = Object.freeze([free, linear, square]), spring = Object.freeze([square, free, linear]);
  site.stylesForScene = name => name === "spring" ? spring : usual;

  if (document.body?.dataset.page !== "systems") return;
  for (const row of document.querySelectorAll("[data-triple]")) {
    row.querySelectorAll("[data-law] figcaption").forEach((caption, i) => {
      const style = site.stylesForScene(row.dataset.triple)[i];
      caption.prepend(style.createKey());
      caption.querySelector("b").style.color = style.color;
      if (row.dataset.triple === "wheel") caption.querySelector(".equation").style.color = style.color;
    });
  }
})();
