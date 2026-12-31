/* compare.js owns the enlarged state. Use its own button for every way out
   so its selected figure and aria-expanded state always agree. */
(() => {
  const zh = () => document.documentElement.dataset.lang === "zh";
  const text = key => SITE.t(key, zh() ? "zh" : "en");
  const phrase = (...parts) => parts.join(zh() ? "，" : ", ");

  function close(row) {
    const opener = row.querySelector(".selected .enlarge");
    opener.click();
    opener.focus();
  }

  for (const section of document.querySelectorAll(".system-panel")) {
    // Capture before the original Escape handler, including on the opener itself.
    section.addEventListener("keydown", event => {
      if (event.key !== "Escape") return;
      const row = event.target.closest("[data-triple]") ||
        (event.target.closest(".guides") && section.querySelector(".expanded"));
      if (!row?.classList.contains("expanded")) return;
      event.preventDefault();
      event.stopPropagation();
      close(row);
    }, true);
  }

  for (const row of document.querySelectorAll("[data-triple]")) {
    const name = row.dataset.triple;
    const scene = () => text(name === "push_off" ? "compare.pushOff" : "scene." + name);
    const guide = row.closest("section").querySelector(".guides input");
    const all = document.createElement("button");
    all.type = "button";
    all.className = "show-all";
    all.hidden = true;
    all.onclick = () => close(row);
    row.querySelector(".path-plot").before(all);

    function labels() {
      row.setAttribute("aria-label", phrase(scene(), text("scenes.lab_law")));
      if (name !== "push_off") guide.setAttribute("aria-label", phrase(scene(), text("compare.help")));
      all.hidden = !row.classList.contains("expanded");
      all.textContent = text("compare.close");
      all.setAttribute("aria-label", phrase(scene(), all.textContent));
      for (const button of row.querySelectorAll(".enlarge")) {
        const action = text(button.getAttribute("aria-expanded") === "true" ? "compare.close" : "compare.open");
        const caption = button.closest("figure").querySelector("figcaption");
        button.setAttribute("aria-label", phrase(scene(), action, caption.querySelector("b").textContent));
        // The law is already in the name. Keep just its equation as the description.
        const equation = caption.querySelector(".equation");
        equation.id = caption.id + "-equation";
        button.setAttribute("aria-describedby", equation.id);
      }
    }
    row.addEventListener("click", event => {
      if (event.target.closest(".enlarge")) labels();
    });
    new MutationObserver(labels).observe(document.documentElement, {attributeFilter: ["data-lang"]});
    labels();

    const status = document.createElement("span");
    status.className = "visually-hidden";
    status.setAttribute("role", "status");
    status.setAttribute("aria-live", "polite");
    status.setAttribute("aria-atomic", "true");
    row.append(status);
    let timer;
    row.addEventListener("clipchange", ({detail: {running, step}}) => {
      clearTimeout(timer);
      if (running) return;
      timer = setTimeout(() => {
        if (!row.clientWidth || document.hidden) return;
        const at = zh() ? step + text("player.step") : text("player.step") + " " + step;
        const output = row.querySelector(".path-plot output");
        const gap = output.getAttribute("aria-label") + (zh() ? "" : " ") + output.value;
        status.textContent = phrase(scene(), at, gap);
      }, 250);
    });
  }
})();
