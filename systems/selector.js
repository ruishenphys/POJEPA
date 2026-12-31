/* Keep each scene's anchor, including links from the home page. Without
   script every section and all its native video controls stay available. */
(() => {
  const picker = document.getElementById("system-picker");
  const compare = document.getElementById("see-clips");
  const choice = document.getElementById("choice");
  const panels = Array.from(document.querySelectorAll(".system-panel"));
  const links = Array.from(document.querySelectorAll(".scene-links > a"));
  const destinations = document.getElementById("destinations");
  let current, guided = false;

  const fromHash = hash => panels.find(panel => "#" + panel.id === hash);

  function select(panel) {
    choice.value = panel.id;
    if (current === panel) return;
    current = panel;
    panel.querySelector(".scene-name").after(picker);
    picker.hidden = false;
    compare.setAttribute("href", "#" + panel.id);
    for (const scene of [compare.firstElementChild, destinations.firstElementChild]) {
      scene.dataset.i18n = "scene." + panel.id;
      scene.textContent = SITE.t(scene.dataset.i18n, document.documentElement.dataset.lang);
    }
    destinations.hidden = false;
    for (const item of panels) item.hidden = item !== panel;
    for (const button of links) {
      if (button.hash !== "#" + panel.id) {
        button.removeAttribute("aria-current");
        continue;
      }
      button.setAttribute("aria-current", "location");
    }
    const toggle = panel.querySelector(".guides input");
    if (toggle.checked !== guided) {
      toggle.checked = guided;
      toggle.dispatchEvent(new Event("change"));
    }
    choice.dispatchEvent(new Event("scenechange"));
  }

  for (const panel of panels) {
    const toggle = panel.querySelector(".guides input");
    toggle.addEventListener("change", () => { guided = toggle.checked; });
  }

  // Picking the scene changes both views without jumping to either one.
  // Preserve the native scene anchors for incoming and no-script links.
  function choose(id) {
    if (current.id === id) return;
    history.pushState({system:id}, "", "#" + id);
    select(fromHash(location.hash));
  }
  // The menu belongs to the laboratory, so the address it leaves opens the laboratory.
  choice.addEventListener("change", () => {
    if (current.id === choice.value) return;
    const url = new URL(location.href);
    url.searchParams.set("scene", choice.value);
    url.hash = "lab";
    history.pushState({system:choice.value}, "", url);
    select(panels.find(panel => panel.id === choice.value));
  });
  for (const link of links) {
    link.addEventListener("click", event => {
      if (event.button || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
      event.preventDefault();
      choose(link.hash.slice(1));
      // Keep the six pictures together in reading order. After Enter,
      // the next Tab should lead straight to the first destination.
      if (event.detail === 0) destinations.focus({preventScroll:true});
      destinations.scrollIntoView({block:"nearest"});
    });
  }
  // An address such as ?scene=spring#lab opens the laboratory on that scene elsewhere too.
  function address(scene) {
    const url = new URL(location.href);
    if (scene) url.searchParams.set("scene", scene);
    else url.searchParams.delete("scene");
    return url.search === location.search ? "" : url.href;
  }
  const asked = panels.find(item => item.id === new URLSearchParams(location.search).get("scene"));
  function restore() {
    const panel = fromHash(location.hash);
    const previous = panels.find(item => item.id === history.state?.system);
    const target = location.hash === "#hit-controls" ? fromHash("#collision") : panel;
    select(target || previous || (location.hash && current) || asked || panels[0]);
    // Anchors such as #experiment carry no scene name. Store it on this
    // history entry so returning to the laboratory restores the right scene.
    const wanted = address(panel || !location.hash ? "" : current.id);
    if ((!panel && !previous) || wanted) {
      history.replaceState({...history.state, system:current.id}, "", wanted || location.href);
    }
    // Back and Forward can restore an old pixel offset after popstate.
    // Align the named scene once its laboratory and clips have been laid out.
    if (panel) requestAnimationFrame(() => {
      if (location.hash === "#" + panel.id) {
        panel.scrollIntoView({block:"start", behavior:"instant"});
      }
    });
  }
  restore();
  window.addEventListener("pageshow", event => { if (event.persisted) restore(); });
  window.addEventListener("popstate", restore);
  window.addEventListener("hashchange", restore);
})();
