/* Each row contains three laws, then bodies, then one sample per half step.
   Use the original starts and scheduled pushes, independent of the lab controls. */
(() => {
  const site = window.SITE;
  const rows = site.sceneTracks = {};
  const names = ["wheel", "spring", "incline", "thrown_ball", "two_pucks", "push_off", "collision"];

  function paths(name, law) {
    const pictures = site.simulate(name, law);
    if (name === "spring" || name === "incline") return [pictures.map(p => p.value)];
    return pictures[0].places.map((_, body) => {
      let angle = 0;
      return pictures.map(({places}) => {
        const [x, y] = places[body];
        // In the clips the centre is (128,128), y runs down and one unit spans 40 pixels.
        const dx = x - 128, dy = 128 - y;
        if (name !== "wheel" && name !== "collision") return [dx / 40, dy / 40];
        // Choose the nearest turn so crossing the negative x axis makes no jump.
        const degrees = Math.atan2(dy, dx) * 180 / Math.PI;
        angle = degrees + 360 * Math.round((angle - degrees) / 360);
        return angle;
      });
    });
  }

  for (const name of names) {
    let cached;
    Object.defineProperty(rows, name, {
      enumerable: true,
      get() { return cached ??= [0, 1, 2].map(law => paths(name, law)); }
    });
  }
})();
