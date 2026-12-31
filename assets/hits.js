/* The laboratory records the relative speed on either side of each impulse.
   Keep both preset runs on the same axes as the selected run. */
SITE.hitPlot = function ({setSpeed, jump, beadSpeed}) {
  const byId = id => document.getElementById(id);
  const chart = byId("hit-chart"), controls = byId("hit-controls"), panel = byId("hit-panel");
  const presets = [{id:"slow", speed:.05}, {id:"fast", speed:.24}];
  const laws = SITE.stylesForScene("collision");
  const css = getComputedStyle(document.documentElement);
  const token = key => css.getPropertyValue("--"+key).trim();
  const ink = token("ink"), muted = token("muted"), grid = token("line"), font = token("sans");
  let current, runs, language, previous;
  const text = key => SITE.t(key,language);
  const law = i => text(["lab.none","lab.fixed","lab.variable"][i]);
  const speed = value => beadSpeed(value).toFixed(2);
  const pair = hit => speed(hit.before)+" → "+speed(hit.after);

  for (const preset of presets) {
    byId("hit-"+preset.id).onclick = () => setSpeed(preset.speed);
  }
  // The first meeting is common to all three laws for a given start.
  byId("hit-jump").onclick = () => jump(current.hits[0][0].step);

  function describe() {
    const zh = language === "zh";
    const separate = zh ? "，" : ", ";
    const scene = text("scene.collision");
    for (const id of ["slow","fast","jump"]) {
      byId("hit-"+id).setAttribute("aria-label",scene+separate+text("hit."+id));
    }
    chart.setAttribute("aria-label",[scene,text("hit.before"),text("hit.after")].join(separate));
    const rows = [];
    for (const run of runs) {
      const name = run === current ? text("hit.current") : text("hit."+run.id);
      run.hits.forEach((events,i) => {
        for (const {step,before,after} of events) {
          const at = zh ? step.toFixed(2)+text("player.step") : text("player.step")+" "+step.toFixed(2);
          rows.push([name,law(i),at,text("hit.before")+" "+speed(before),
            text("hit.after")+" "+speed(after)].join(separate));
        }
      });
    }
    byId("hit-data").textContent = rows.join(zh ? "。" : ". ");
  }

  function draw() {
    if (panel.hidden || !current) return;
    const w = chart.clientWidth, h = chart.clientHeight;
    if (!w || !h) return;
    const dpr = window.devicePixelRatio || 1;
    chart.width = Math.round(w*dpr);
    chart.height = Math.round(h*dpr);
    const ctx = chart.getContext("2d");
    ctx.scale(dpr,dpr);
    ctx.font = "13px "+font;
    const keyWidth = Math.max(94,...laws.map((_,i) => ctx.measureText(law(i)).width+32));
    const side = Math.floor(Math.min(h-68,w-keyWidth-48));
    if (side <= 0) return;
    const left = 26+(w-keyWidth-48-side)/2, top = (h-side-16)/2;
    const bottom = top+side, legend = left+side+18;
    // A square domain with the same origin and units on both axes.
    const x = v => left+side*v/13, y = v => bottom-side*v/13;
    ctx.fillStyle = muted;
    for (let n=0; n<=4; n++) {
      const v = n*3;
      ctx.strokeStyle = n ? grid : muted;
      ctx.beginPath();
      ctx.moveTo(x(v),top);
      ctx.lineTo(x(v),bottom);
      ctx.moveTo(left,y(v));
      ctx.lineTo(left+side,y(v));
      ctx.stroke();
      if (side < 115 && n%2) continue;
      ctx.textAlign = "right";
      ctx.fillText(v,left-6,y(v)+4);
      ctx.textAlign = "center";
      ctx.fillText(v,x(v),bottom+17);
    }
    ctx.font = "600 14px "+font;
    ctx.fillStyle = ink;
    ctx.textAlign = "left";
    ctx.fillText(text("hit.after")+" ↑",left,top-10,side+8);
    ctx.textAlign = "right";
    ctx.fillText(text("hit.before")+" →",left+side,bottom+38,side+20);
    // The square and triangle nearly coincide for a slow hit. A larger
    // square keeps both outlines visible without shifting either point.
    for (const run of runs) {
      const sizes = run === current ? [5.5,7,4.5] : [3.75,5,3];
      run.hits.forEach((events,i) => {
        // Later hits stay pale, so the first ones can be compared.
        events.forEach((hit,n) => {
          ctx.globalAlpha = n ? .3 : 1;
          laws[i].marker(ctx,x(beadSpeed(hit.before)),y(beadSpeed(hit.after)),sizes[i]);
        });
      });
    }
    ctx.globalAlpha = 1;
    // Name the first hit of each preset start above its highest mark. All
    // three laws share its closing speed.
    ctx.font = "600 13px "+font;
    ctx.fillStyle = ink;
    for (const preset of presets) {
      const first = (runs.find(run => run.id === preset.id) || current).hits[0][0];
      ctx.textAlign = "right";
      ctx.fillText(text("hit."+preset.id),x(beadSpeed(first.before))-9,y(beadSpeed(first.after))-3,side*.6);
    }
    ctx.textAlign = "left";
    ctx.fillText(text("hit.first"),legend,top-10);
    ctx.font = "13px "+font;
    laws.forEach((style,i) => {
      const row = top+22+i*(h-82)/3;
      style.stroke(ctx,[[legend,row],[legend+24,row]]);
      style.marker(ctx,legend+12,row,4.5);
      ctx.fillText(law(i),legend+30,row+4);
      ctx.fillText(pair(current.hits[i][0]),legend,row+23);
    });
  }
  new ResizeObserver(draw).observe(chart);

  function update(scene,speed,traces) {
    if (scene !== "collision") {
      if (!panel.hidden) panel.hidden = controls.hidden = true;
      previous = null;
      return;
    }
    if (previous === traces && language === document.documentElement.dataset.lang) return;
    previous = traces;
    language = document.documentElement.dataset.lang;
    panel.hidden = controls.hidden = false;
    current = {hits:traces.map(trace => trace.hits)};
    runs = [];
    for (const preset of presets) {
      const selected = preset.speed === speed;
      byId("hit-"+preset.id).setAttribute("aria-pressed",String(selected));
      if (selected) continue;
      preset.hits ??= laws.map((_,i) => SITE.simulate("collision",i,{speed:preset.speed}).hits);
      runs.push(preset);
    }
    runs.push(current);
    describe();
    draw();
  }
  return {update};
};
