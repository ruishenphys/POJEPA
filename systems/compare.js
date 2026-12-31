(() => {
  // Switch on when the complete set of annotated films ships with this folder.
  const HELP_AVAILABLE = true;
  for (const row of document.querySelectorAll("[data-triple]")) {
    const section = row.closest("section");
    const toggle = section.querySelector(".guides input");
    if (HELP_AVAILABLE) {
      toggle.parentElement.hidden = false;
      toggle.addEventListener("change", () => {
        section.querySelector(".guide-note").hidden = !toggle.checked;
        for (const v of row.querySelectorAll("video")) {
          v.src = (v.dataset.clip || v.src).replace(/(_help)?\.mp4$/, toggle.checked ? "_help.mp4" : ".mp4");
        }
        SITE.triple.refresh(row);
      });
    }

    for (const [i,figure] of row.querySelectorAll("figure").entries()) {
      const video = figure.querySelector("video");
      const button = document.createElement("button");
      button.type = "button";
      button.className = "enlarge";
      video.before(button);
      // On narrow screens the caption becomes a full row. Repeat its key
      // directly under the picture so the correspondence stays visible.
      button.append(video, SITE.stylesForScene(row.dataset.triple)[i].createKey());
      button.setAttribute("aria-describedby", figure.querySelector("figcaption").id);
      function expand(open) {
        row.classList.toggle("expanded", open);
        figure.classList.toggle("selected", open);
        button.setAttribute("aria-expanded", String(open));
        const key = open ? "compare.close" : "compare.open";
        button.dataset.i18nAria = button.dataset.i18nTitle = key;
        button.setAttribute("aria-label", button.title = SITE.t(key, document.documentElement.dataset.lang));
      }
      expand(false);
      button.onclick = () => expand(!figure.classList.contains("selected"));
      button.onkeydown = event => { if (event.key === "Escape") expand(false); };
    }
  }
})();
