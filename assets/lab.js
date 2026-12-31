/* Display mechanics in step units. The browser and the numerical test use
   the same half-step samples, including the scheduled pushes. */
(() => {
  const rad = Math.PI / 180;
  const percent = 100 * 40 / 256; // 40 drawing pixels per unit on a 256-pixel square.
  const starts = {
    wheel:       { speed: [.03, -.1, .12, .005], angle: [.6, 0, 6.28, .01] },
    spring:      { stretch: [1.25, -1.5, 1.5, .05] },
    incline:     { slope: [25, 5, 45, 1], speed: [.125 * Math.sin(25*rad) * 1.55, .04, .12, .001] },
    thrown_ball: { horizontal: [.074, .02, .09, .002], vertical: [.16, .12, .19, .005] },
    two_pucks:   { ratio: [1.9, 1, 4, .1] },
    collision:   { speed: [.165, .05, .24, .005] },
    push_off:    {}
  };
  const steps = name => ({spring:96, thrown_ball:60, push_off:32})[name] || 64;
  const defaults = name => Object.fromEntries(Object.entries(starts[name]).map(([k,[v]]) => [k,v]));
  const pulses = {
    wheel: [[4,12,.021], [30,36,-.013]],
    spring: [[20,26,.016], [54,60,-.012]],
    two_pucks: [[3,8,.0165], [25,32,-.0225], [47,51,.017]],
    push_off: [[0,4,.0125]],
    collision: [[14,19,.008], [36,41,-.010]]
  };

  // In a dry interval, integrate up to the exact stop, then compare the
  // remaining drive with static friction before starting in either direction.
  function friction(body, force, loss, dt) {
    const {q,v} = body;
    const slide = Math.sign(force) * Math.max(0, Math.abs(force) - loss);
    const a = v ? force - Math.sign(v) * loss : slide;
    const stop = v && v * (v + a * dt) < 0;
    const t = stop ? -v/a : dt;
    body.q = q + v*t + a*t*t/2 + slide*(dt-t)**2/2;
    body.v = stop ? slide*(dt-t) : v + a*t;
  }

  function initial(name, start) {
    switch (name) {
      case "wheel": return [[start.angle, start.speed]];
      case "spring": return [[start.stretch, 0]];
      case "incline": return [[-1.75, start.speed]];
      case "thrown_ball": return [[-2.35, start.horizontal], [-1.45, start.vertical]];
      case "collision": return [[0, start.speed], [3.1, -.155]];
      case "two_pucks": return [[-1.4, 0], [-1.4, 0]];
      case "push_off": return [[0, 0], [0, 0]];
    }
  }

  // The ring coordinate runs clockwise. Measure angles from three o’clock
  // in the drawing's anticlockwise direction, without discarding full turns.
  const beadAngle = q => 2.2 - q*40/78;
  const beadSpeed = speed => speed*40/78/rad;
  const ring = 2*Math.PI*78/40;
  const touch = 2*78/40*Math.asin(15/78);
  function collide([a,b], law, step, hits) {
    const dt = 1/400;
    // One programmed push per bead, in the same order as the two bodies.
    const [f,g] = pulses.collision.map(([from,to,force]) => step>=from && step<to ? force : 0);
    for (let j = 0; j < 200; j++) {
      a.q += dt*a.v + dt*dt*f/2;
      b.q += dt*b.v + dt*dt*g/2;
      a.v += dt*f;
      b.v += dt*g;
      const gap = b.q - a.q, w = b.v - a.v;
      if ((gap < touch && w < 0) || (gap > ring-touch && w > 0)) {
        const e = [1, .62, 1 - Math.min(.9, 1.9*Math.abs(w))][law];
        const impulse = (1+e)*w;
        a.v += .6 * impulse;
        b.v -= .4 * impulse;
        hits.push({step: step+(j+1)*dt, before: Math.abs(w), after: Math.abs(b.v-a.v)});
      }
    }
  }

  function positions(name, state, angle) {
    const q = state[0].q;
    const orbit = (a,r) => [128+r*Math.cos(a), 128-r*Math.sin(a)];
    if (name === "wheel") return [orbit(q,60)];
    if (name === "collision") return state.map(b => orbit(beadAngle(b.q),78));
    if (name === "thrown_ball") return [[128+40*q,128-40*state[1].q]];
    const c = Math.cos(angle), s = Math.sin(angle);
    return state.map((b,i) => {
      const side = i ? -1 : 1;
      const x = name === "push_off" ? (15+40*b.q)*side : 40*b.q;
      const y = name === "two_pucks" ? .62*40*side : 0;
      const [cx,cy] = name === "spring" ? [150,122] : [128,128];
      return [cx+x*c+y*s, cy-x*s+y*c];
    });
  }

  function simulate(name, law, start = defaults(name), extra = []) {
    const state = initial(name,start).map(([q,v]) => ({q,v}));
    const angle = (name === "spring" ? 14 : start.slope ?? -12)*rad;
    const gravity = -.0045*Math.sin(angle);
    const samples = [];
    if (name === "collision") samples.hits = [];
    // The lower puck keeps its mass. The upper one receives the same
    // force and its acceleration is divided by the selected mass ratio.
    const gains = [3.8/2.9, (3.8/2.9)/(start.ratio ?? 1.9)];
    const distances = name === "two_pucks" ? [0,0] : null;
    const dt = 1/32;
    for (let i=0; i<=steps(name)*2; i++) {
      const t = i/2;
      samples.push({
        places: positions(name,state,angle),
        value: name === "collision" ? beadAngle(state[0].q)/rad :
          state[name === "thrown_ball" ? 1 : 0].q
      });
      // Sample velocity directly so a stop between samples stays exactly at zero.
      if (name === "incline") samples.at(-1).velocity = state[0].v;
      if (distances) samples.at(-1).distances = distances.slice();
      if (t === steps(name)) break;
      if (name === "collision") {
        collide(state,law,t,samples.hits);
        continue;
      }
      const push = (pulses[name]?.find(([a,b]) => t>=a && t<b)?.[2] || 0) + (extra[i] || 0);
      // Explicit midpoint for smooth forces. Both components of air drag
      // use the same velocity vector at each evaluation.
      function acceleration(q,v,j,speed) {
        switch (name) {
          case "wheel": return push - [0, .05*v, .30*v*Math.abs(v)][law];
          case "spring": return push - (law === 2 ? .012*q**3 : .13**2*q + (law ? .025*v : 0));
          case "incline": return gravity - (law === 1 ? .035*v : 0);
          case "thrown_ball": return (j ? -.0044 : 0) - [0, .035, .30*speed][law]*v;
          default: return gains[j]*(push - (law === 1 ? .04*v : 0));
        }
      }
      for (let n=0; n<16; n++) {
        if (distances) for (const b of state) b.lastQ = b.q;
        if (law === 2 && name === "incline") {
          friction(state[0], gravity, .2*.0045*Math.cos(angle), dt);
        } else if (law === 2 && state.length === 2 && name !== "thrown_ball") {
          state.forEach((b,j) => friction(b, push*gains[j], .0016, dt));
        } else {
          const ball = name === "thrown_ball";
          const speed = ball ? Math.hypot(state[0].v,state[1].v) : 0;
          state.forEach((b,j) => {
            b.mid = b.v + dt/2*acceleration(b.q,b.v,j,speed);
          });
          const middle = ball ? Math.hypot(state[0].mid,state[1].mid) : 0;
          state.forEach((b,j) => {
            const a = acceleration(b.q+dt*b.v/2,b.mid,j,middle);
            b.q += dt*b.mid;
            b.v += dt*a;
          });
        }
        // Count the return journey too. Accumulate at the integration
        // rate so reversing between two displayed steps costs no half-step.
        if (distances) state.forEach((b,j) => distances[j] += Math.abs(b.q-b.lastQ)*percent);
      }
    }
    return samples;
  }

  if (typeof module !== "undefined") {
    module.exports = {simulate, friction};
    return;
  }
  SITE.simulate = simulate;
  const byId = id => document.getElementById(id);
  const text = key => SITE.t(key, document.documentElement.dataset.lang);
  let laws;
  const theme = getComputedStyle(document.documentElement);
  const token = key => theme.getPropertyValue("--"+key).trim();
  const ink = token("ink"), muted = token("muted"), grid = token("line"), font = token("sans");
  const drag = ["free","linear","square"];
  const dry = ["free","linear","dry"];
  const labels = {
    wheel:drag, spring:["elastic","damped","cubic"], thrown_ball:drag,
    incline:dry, two_pucks:dry, collision:["none","fixed","variable"]
  };
  const choice = byId("choice"), time = byId("time"), push = byId("push");
  const run = byId("run"), slow = byId("slow");
  const motion = matchMedia("(prefers-reduced-motion: reduce)");
  const experiments = new Map();
  let name, start, traces, extra, sample = 0, playing = !motion.matches;
  let held = false, visible = false, request, last, elapsed = 0;
  const lawName = j => text("lab."+labels[name][j]);
  const slopeView = byId("slope-view");
  const slopeSpeed = slopeView.querySelector('[value="speed"]');
  const velocity = () => name === "incline" && slopeSpeed.checked;
  const axis = () => text(velocity() ? "lab.incline.speed" : "lab."+name+".y");
  const zh = () => document.documentElement.dataset.lang === "zh";
  const phrase = (...parts) => parts.filter(Boolean).join(zh() ? "，" : ", ");
  const scene = () => text("scene."+name);
  const at = step => zh() ? step+text("player.step") : text("player.step")+" "+step;
  function label(element, action) {
    element.setAttribute("aria-label",phrase(scene(),action));
  }

  // Keep detailed values available to read on demand. Only an intentional
  // change writes to the live region, once after the last input in a burst.
  let announcement;
  function settled(detail) {
    clearTimeout(announcement);
    const message = phrase(scene(),detail,at(sample/2));
    announcement = setTimeout(() => {
      if (!document.hidden) byId("lab-status").textContent = message;
    },250);
  }

  function canvas(id) {
    const element = byId(id), w = element.clientWidth, h = element.clientHeight;
    const scale = window.devicePixelRatio || 1;
    if (element.width !== Math.round(w*scale) || element.height !== Math.round(h*scale)) {
      element.width = Math.round(w*scale);
      element.height = Math.round(h*scale);
    }
    const c = element.getContext("2d");
    c.setTransform(scale,0,0,scale,0,0);
    c.clearRect(0,0,w,h);
    c.font = "13px " + font;
    c.fillStyle = ink;
    return {c,w,h};
  }
  function disc(c,x,y,r,color) {
    c.beginPath();
    c.arc(x,y,r,0,Math.PI*2);
    c.fillStyle = color;
    c.fill();
  }
  function line(c,color,width,...points) {
    c.beginPath();
    points.forEach(([x,y]) => c.lineTo(x,y));
    c.lineWidth = width;
    c.strokeStyle = color;
    c.stroke();
  }

  function drawWorld(c,points,scale) {
    const [[x,y]] = points, steel = "#989ba2";
    c.translate(128,128);
    c.scale(scale,scale);
    c.translate(-128,-128);
    if (name !== "incline" && name !== "collision") {
      for (let i=-256; i<=512; i+=32) {
        line(c,"#353535",1,[i,-256],[i,512]);
        line(c,"#353535",1,[-256,i],[512,i]);
      }
    }
    if (name === "wheel") {
      disc(c,128,128,76,steel);
      disc(c,128,128,73,"#285c96");
      c.save();
      c.translate(128,128);
      c.rotate(Math.atan2(y-128,x-128)+Math.PI/4);
      line(c,steel,2,[0,-73],[0,73]);
      line(c,steel,2,[-73,0],[73,0]);
      c.restore();
      disc(c,128,128,7,"#bbb");
      disc(c,x,y,8,"#e8f2ff");
    } else if (name === "collision") {
      disc(c,128,128,80,steel);
      disc(c,128,128,76,"#1a1e24");
      points.forEach(([a,b],i) => {
        disc(c,a,b,15,i ? "#3f6fb8" : "#98a4ba");
        disc(c,a,b,12,i ? "#1b2c46" : "#363d4a");
        disc(c,a,b,6,i ? "#60a0ff" : "#e8f0ff");
      });
    } else if (name === "incline") {
      c.translate(128,128);
      c.rotate(-start.slope*rad);
      c.fillStyle="#34373c";
      c.fillRect(-512,8,1024,512);
      line(c,steel,3,[-512,9],[512,9]);
      c.translate((x-128)/Math.cos(start.slope*rad),0);
      c.fillStyle="#5670b0";
      c.fillRect(-12,-8,24,16);
      disc(c,0,0,5.5,"#deecff");
    } else if (name === "spring") {
      c.translate(150,122);
      c.rotate(-14*rad);
      const end = (x-150)/Math.cos(14*rad);
      line(c,"#686868",1,[-128,0],[500,0]);
      disc(c,-128,0,7,steel);
      const coil = Array.from({length:28},(_,i) => [-128+(128+end)*(i+1)/29,i%2 ? 8 : -8]);
      line(c,steel,1.6,[-128,0],...coil,[end,0]);
      disc(c,end,0,14,steel);
      disc(c,end,0,12,"#544eb0");
      disc(c,end,0,5.5,"white");
    } else if (name === "thrown_ball") {
      line(c,"#8c96ac",2,[18,203],[48,203]);
      line(c,"#666e80",2,[34,203],[34,300]);
      disc(c,x,y,13,"#703a8a");
      disc(c,x,y,5.5,"#e8b8ff");
    } else {
      for (const [a,b] of points) {
        disc(c,a,b,14,"#285c96");
        disc(c,a,b,6,"#c4e2ff");
      }
    }
  }

  let scale, low, high, ticks;
  // Keep the integrator in drawing units. Convert only at the display boundary.
  const angular = () => name === "wheel" || name === "collision";
  function plotValue(point) {
    if (name === "wheel") return point.value/rad;
    if (name === "collision") return point.value;
    return (velocity() ? point.velocity : point.value)*percent;
  }
  // Do not round a slow cart to a stop. A zero reading means actual rest.
  function speedReading(point) {
    const speed = point.velocity*percent;
    const value = speed && Math.abs(speed) < .001 ? speed.toPrecision(1) : +speed.toFixed(3);
    return (speed > 0 ? "+" : "") + value + text("lab.percentStep");
  }
  function setting(key,value) {
    if (key === "ratio") return value.toFixed(1);
    if (key === "slope") return value+"°";
    if (key === "angle") return +(value/rad).toFixed(2)+"°";
    if (key === "stretch") return +(value*percent).toFixed(2)+"%";
    const speed = name === "wheel" ? value/rad : name === "collision" ? beadSpeed(value) : value*percent;
    return +speed.toFixed(angular() ? 2 : 3) + text(angular() ? "lab.degreesStep" : "lab.percentStep");
  }
  function compute() {
    traces = laws.map((_,i) => simulate(name,i,start,extra));
    setScale();
  }
  function setScale() {
    // Keep the same scale for all three views, even for a stronger throw.
    let radius = 128;
    low = Infinity;
    high = -Infinity;
    for (const trace of traces) for (const point of trace) {
      const {places} = point, value = plotValue(point);
      low = Math.min(value,low);
      high = Math.max(value,high);
      for (const point of places) for (const a of point) radius = Math.max(radius,Math.abs(a-128)+16);
    }
    scale = 128/radius;
    if (name === "two_pucks") {
      low = 0;
      high = 75;
      ticks = [0,25,50,75];
      return;
    }
    if (name === "thrown_ball") return;
    if (name === "spring" || name === "incline") {
      low = Math.min(0,low);
      high = Math.max(0,high);
    }
    if (velocity()) {
      // Use integer tick indices so fractional steps include an exact zero.
      const interval = [.2,.25,.5,1].find(v => 5*v >= high-low) ?? 2;
      const first = Math.min(-1, Math.floor(low/interval)), last = Math.ceil(high/interval);
      ticks = Array.from({length:last-first+1}, (_,i) => +((first+i)*interval).toFixed(2));
      low = ticks[0];
      high = ticks.at(-1);
      return;
    }
    const span = Math.max(1,Math.ceil(high)-Math.floor(low));
    const intervals = angular() ? [15,30,45,90,120,180,360,540,720] : [1,2,5,10,15,20,25,30,40,50,75,100];
    const interval = intervals.find(n => 5*n >= span) || Math.ceil(span/5);
    low = Math.floor(low/interval)*interval;
    high = Math.max(low+interval,Math.ceil(high/interval)*interval);
    ticks = Array.from({length:1+(high-low)/interval},(_,i) => low+i*interval);
  }
  function bodies() {
    const {c,w,h} = canvas("bodies");
    const side = Math.min((w-12)/3,h-36);
    if (side <= 0) return;
    c.textAlign = "center";
    c.font = "600 14px " + font;
    traces.forEach((trace,i) => {
      const x = (w+6)/3*i + ((w-12)/3-side)/2;
      c.save();
      c.beginPath();
      c.roundRect(x,0,side,side,6);
      c.clip();
      c.translate(x,0);
      c.scale(side/256,side/256);
      c.fillStyle = name === "collision" ? "#1a1e24" : "#1e1e1e";
      c.fillRect(0,0,256,256);
      drawWorld(c,trace[sample].places,scale);
      c.restore();
      const middle = x + side/2, y = side + 11;
      if (velocity()) {
        c.save();
        c.fillStyle = token("paper");
        c.font = "600 13px " + font;
        c.fillText(speedReading(trace[sample]),middle,18,side-6);
        c.restore();
      }
      laws[i].stroke(c,[[middle-23,y],[middle+23,y]]);
      laws[i].marker(c,middle,y,5);
      c.fillStyle = laws[i].color;
      c.fillText(lawName(i),middle,side+32,side);
    });
  }

  // extra[i] drives the interval from half-step i up to i+1. Join adjacent
  // intervals so even a brief tap is visible and overlapping pushes stay distinct.
  function manualPushes() {
    const spans = [];
    for (let i=0; i<extra.length; i++) {
      if (!extra[i]) continue;
      if (extra[i-1]) spans.at(-1)[1] = (i+1)/2;
      else spans.push([i/2,(i+1)/2]);
    }
    return spans;
  }
  function graph() {
    const {c,w,h} = canvas("curves");
    if (!w || !h) return;
    if (name === "thrown_ball") return ballPath(c,w,h);
    if (name === "two_pucks") {
      // The upper lane stays above the lower one. Both have the same axes.
      for (const j of [1,0]) {
        c.save();
        if (!j) c.translate(0,h/2);
        timePlot(c,w,h/2,j);
        c.restore();
      }
    } else timePlot(c,w,h);
  }
  // The picture is square. Convert its downward pixel coordinates just
  // once, then use the same number of pixels per percent on both axes.
  function ballPoint({places:[[x,y]]}) {
    return [x * 100/256, 100 - y * 100/256];
  }
  function ballPath(c,w,h) {
    const side = Math.min(w-68,h-78);
    const left = (w-side)/2 + 13, bottom = side+32;
    const x = v => left + v*side/100, y = v => bottom - v*side/100;
    c.fillStyle = muted;
    for (let v=0; v<=100; v+=25) {
      line(c,grid,1,[left,y(v)],[x(100),y(v)]);
      line(c,grid,1,[x(v),bottom],[x(v),y(100)]);
      c.textAlign = "right";
      c.fillText(v+"%",left-9,y(v)+4);
      c.textAlign = "center";
      c.fillText(v+"%",x(v),bottom+18);
    }
    c.fillStyle = ink;
    c.font = "600 14px "+font;
    c.textAlign = "left";
    c.fillText(text("lab.up")+" ↑",left,15);
    c.textAlign = "right";
    c.fillText(text("lab.across")+" →",x(100),h-4);
    const marks = traces.map((trace,i) => {
      const points = trace.map(point => {
        const [a,b] = ballPoint(point);
        return [x(a),y(b)];
      });
      laws[i].stroke(c,points);
      return points[sample];
    });
    plotMarks(c,marks);
  }
  function plotMarks(c,marks) {
    // Nest coincident marks without shifting their centres.
    const [[a,b]] = marks;
    const together = marks.every(([x,y]) => Math.hypot(x-a,y-b)<1);
    marks.forEach(([x,y],i) => laws[i].marker(c,x,y,together ? [9,5.5,3][i] : 5));
  }
  const lane = j => text(j ? "lab.upper" : "lab.lower");
  function timePlot(c,w,h,body) {
    const pair = name === "two_pucks";
    const value = p => pair ? p.distances[body] : plotValue(p);
    c.textAlign = "left";
    c.font = "600 14px " + font;
    // The cart's axis chooser and unit take the place of the canvas title.
    if (name !== "incline") c.fillText(pair ? lane(body) : axis(),0,15,w);
    if (pair) {
      c.textAlign = "right";
      c.fillStyle = laws[0].color;
      c.fillText(lawName(0)+"  "+value(traces[0][sample]).toFixed(2)+"%",w,15);
    }
    c.font = "13px " + font;
    const labelEnds = w >= 470;
    const tick = v => name === "spring" && v === 0 ? text("path.rest")+"  0%" : v+(angular() ? "°" : "%");
    const left = Math.ceil(Math.max(...ticks.map(v => c.measureText(tick(v)).width)))+10;
    const names = laws.map((_,i) => lawName(i));
    const stepWidth = c.measureText(text("player.step")).width;
    const right = w - (labelEnds ? 24 + Math.max(...names.map(v => c.measureText(v).width)) : stepWidth + 22);
    const bottom = h-26, top = name === "incline" ? 14 : pulses[name] ? 40 : 30;
    const x = n => left+(right-left)*n/(2*steps(name));
    const y = v => bottom-(bottom-top)*(v-low)/(high-low);
    c.textAlign = "right";
    c.fillStyle = muted;
    for (const v of ticks) {
      const zero = velocity() && v === 0;
      const color = zero ? token("line-strong") : name === "spring" && v === 0 ? muted : grid;
      line(c,color,zero ? 3 : 1,[left,y(v)],[right,y(v)]);
      c.fillText(tick(v),left-9,y(v)+4);
    }
    c.textAlign = "center";
    for (let t=0; t<=steps(name); t+=steps(name)/4) c.fillText(t,x(t*2),h-6);
    c.textAlign = "left";
    c.fillText(text("player.step"),right+20,h-6);
    if (pulses[name]) {
      c.fillStyle = muted;
      for (const [from,to] of pulses[name]) c.fillRect(x(2*from),22,x(2*to)-x(2*from),4);
      c.fillStyle = token("warn");
      for (const [from,to] of manualPushes()) c.fillRect(x(2*from),29,Math.max(2,x(2*to)-x(2*from)),5);
    }
    line(c,ink,1.25,[x(sample),top-5],[x(sample),bottom+4]);
    const ends = traces.map((trace,i) => {
      const points = trace.map((p,n) => [x(n),y(value(p))]);
      laws[i].stroke(c,points);
      return {i,end:points.at(-1)[1]};
    }).sort((a,b) => a.end-b.end);
    plotMarks(c,traces.map(trace => [x(sample),y(value(trace[sample]))]));
    if (!labelEnds) return;
    let previous = top-20;
    for (const [j,{i,end}] of ends.entries()) {
      const labelY = Math.min(bottom-20*(2-j), Math.max(previous+20,end));
      laws[i].stroke(c,[[right,end],[right+12,labelY],[right+18,labelY]],1.5);
      c.fillStyle = laws[i].color;
      c.fillText(names[i],right+22,labelY+4);
      previous = labelY;
    }
  }

  function render(announce = false) {
    bodies();
    graph();
    hits.update(name,start.speed,traces);
    const step = sample/2;
    time.value = step;
    byId("position").value = step + " / " + steps(name);
    time.setAttribute("aria-valuetext",byId("position").value);
    if (name === "two_pucks") {
      const [lower,upper] = traces[0][sample].distances;
      byId("ratio-value").textContent = upper ? (lower/upper).toFixed(2) : text("lab.atRest");
    }
    if (announce) {
      const values = traces.map((trace,i) => {
        const point = trace[sample];
        if (name === "thrown_ball") {
          const [x,y] = ballPoint(point);
          return phrase(lawName(i),text("lab.across")+" "+x.toFixed(2)+"%",text("lab.up")+" "+y.toFixed(2)+"%");
        }
        if (velocity()) return lawName(i)+" "+speedReading(point);
        const value = point.distances ? phrase(...point.distances.map((v,j) => lane(j)+" "+v.toFixed(2)+"%"))
          : plotValue(point).toFixed(2)+(angular() ? "°" : "%");
        return lawName(i)+" "+value;
      });
      byId("describe").textContent = phrase(scene(),at(step),axis(),...values);
      const ranges = (key,spans) => spans?.length && phrase(text(key),
        ...spans.map(([a,b]) => zh() ? "第 "+a+" 至 "+b+" 步" : at(a)+" to "+at(b)));
      byId("push-times").textContent = phrase(ranges("lab.scheduled",pulses[name]),
        ranges("lab.manual",manualPushes()));
    }
  }
  function schedule() {
    if (!request && visible && playing && !document.hidden) request = requestAnimationFrame(advance);
  }
  function addPush() {
    extra[sample] = name === "wheel" ? .015 : .012;
  }
  function advance(now) {
    request = null;
    if (!playing || !visible || document.hidden) return;
    elapsed += last ? now-last : 0;
    last = now;
    const period = 1000/32 * (slow.getAttribute("aria-pressed")==="true" ? 2 : 1);
    let changed = false, recalculate = false;
    while (elapsed >= period) {
      elapsed -= period;
      if (sample === steps(name)*2) {
        if (elapsed < 12*period) { elapsed += period; break; }
        elapsed -= 12*period;
        sample = 0;
        extra = [];
        recalculate = true;
      } else {
        if (held) {
          addPush();
          recalculate = true;
        }
        sample++;
      }
      changed = true;
    }
    if (recalculate) compute();
    if (changed) render(sample % 32 === 0);
    schedule();
  }
  function play(on) {
    playing = on;
    last = null;
    run.dataset.i18n = on ? "player.pause" : "player.play";
    run.textContent = text(run.dataset.i18n);
    label(run,run.textContent);
    if (!on) render(true);
    schedule();
  }
  function restart(saved) {
    sample = saved?.sample ?? 0;
    elapsed = saved?.elapsed ?? 0;
    extra = saved?.extra ?? [];
    hold(false);
    last = null;
    compute();
    render(true);
    schedule();
  }
  function showSetting(control) {
    const key = control.dataset.parameter;
    const value = setting(key,start[key]);
    control.labels[0].querySelector("output").value = value;
    control.setAttribute("aria-valuetext",value);
  }
  function language() {
    clearTimeout(announcement);
    label(choice,text("lab.scene"));
    label(time,text("player.step"));
    for (const button of [run,slow,push,byId("reset")]) label(button,text(button.dataset.i18n));
    for (const slider of byId("parameters").querySelectorAll("input")) {
      label(slider,slider.labels[0].querySelector("span").textContent);
      showSetting(slider);
    }
    label(byId("first-push"),text("lab.firstPush"));
    label(byId("bodies"),text("scenes.lab_law"));
    if (name === "incline") {
      byId("slope-unit").textContent = text(velocity() ? "lab.slopeSpeedUnit" : "lab.slopePositionUnit");
    }
    label(byId("curves"),phrase(axis(),name === "spring" && text("path.rest")+" 0",
      ...laws.map((_,i) => lawName(i)),pulses[name] && text("lab.scheduled"),!push.hidden && text("lab.manual")));
    render(true);
  }
  function setup(saved) {
    name = choice.value;
    laws = SITE.stylesForScene(name);
    start = saved?.start ?? defaults(name);
    slow.setAttribute("aria-pressed",saved?.slow ?? "false");
    time.max = steps(name);
    push.hidden = !["wheel","spring"].includes(name);
    slopeView.hidden = name !== "incline";
    byId("curves").dataset.scene = name;
    byId("puck-check").hidden = name !== "two_pucks";
    byId("push-key").hidden = !pulses[name];
    byId("manual-key").hidden = push.hidden;
    const task = byId("lab-task");
    task.dataset.i18n = "task." + name;
    task.textContent = text(task.dataset.i18n);
    const note = byId("lab-scene-note");
    note.hidden = name === "collision";
    byId("hit-terms").hidden = !note.hidden;
    if (!note.hidden) {
      note.dataset.i18n = "meaning." + name;
      note.textContent = text(note.dataset.i18n);
    }
    byId("turn-note").hidden = name !== "wheel";
    byId("length-note").hidden = angular();
    byId("ring-note").hidden = name !== "collision";
    const parameters = byId("parameters");
    parameters.replaceChildren();
    for (const [key,[,min,max,increment]] of Object.entries(starts[name])) {
      const value = start[key];
      const label = document.createElement("label"), title = document.createElement("span");
      const speedKey = {wheel:"turn", collision:"bead"}[name] || "speed";
      title.dataset.i18n = "lab."+(key === "speed" ? speedKey : key);
      title.textContent = text(title.dataset.i18n);
      const control = document.createElement("input"), number = document.createElement("output");
      Object.assign(control,{id:"start-"+key,type:"range",min,max,step:increment,value});
      if (name === "wheel") control.setAttribute("aria-describedby","turn-note");
      label.htmlFor = control.id;
      number.setAttribute("for",control.id);
      number.setAttribute("aria-live","off");
      control.dataset.parameter = key;
      control.oninput = () => {
        start[key] = +control.value;
        showSetting(control);
        // Let the reader vary the mass at the first push endpoint
        // without having to seek back after each adjustment.
        const compare = key === "ratio" && !playing && sample === 2*pulses.two_pucks[0][1];
        restart(compare ? {sample} : undefined);
        settled(phrase(title.textContent+" "+number.value,
          compare && text("lab.distanceRatio")+" "+byId("ratio-value").textContent));
      };
      label.append(title,number,control);
      parameters.append(label);
    }
    restart(saved);
    if (saved) play(saved.playing);
    language();
  }

  slopeView.addEventListener("change", () => {
    setScale();
    language();
    settled(axis());
  });

  const hits = SITE.hitPlot({
    beadSpeed,
    setSpeed(speed) {
      const slider = byId("start-speed");
      slider.value = speed;
      playing = false;
      slider.oninput();
      play(false);
    },
    jump(step) {
      // Display the first half-step that includes the impulse.
      sample = Math.ceil(2*step);
      elapsed = 0;
      play(false);
      settled(text("hit.first"));
    }
  });
  // Both links are navigation. Only laboratory controls change a start.
  for (const link of document.querySelectorAll(".try-lab")) link.hidden = false;
  // The clip players stay mounted. Only the laboratory shares a canvas
  // across scenes, so retain each experiment's settings and half-step here.
  choice.addEventListener("scenechange", () => {
    experiments.set(name,{start, sample, elapsed, extra, playing, slow:slow.getAttribute("aria-pressed")});
    setup(experiments.get(choice.value));
    settled();
  });
  byId("reset").onclick = () => {
    setup();
    settled();
  };
  run.onclick = () => {
    play(!playing);
    clearTimeout(announcement);
    if (!playing) settled();
  };
  slow.onclick = () => slow.setAttribute("aria-pressed",String(slow.getAttribute("aria-pressed") !== "true"));
  // Like the clip timeline, show half-steps and keep whole-step arrow keys.
  time.onkeydown = event => {
    const delta = {ArrowRight:1, ArrowUp:1, ArrowLeft:-1, ArrowDown:-1}[event.key];
    if (!delta) return;
    event.preventDefault();
    time.valueAsNumber += delta;
    time.oninput();
  };
  time.oninput = () => {
    sample = 2*time.value;
    elapsed = 0;
    play(false);
    settled();
  };
  byId("first-push").onclick = () => {
    time.value = pulses.two_pucks[0][1];
    time.oninput();
    settled(phrase(text("lab.distanceRatio"),byId("ratio-value").textContent));
  };
  function hold(on) {
    if (held && !on) settled(text("lab.manual"));
    held = on;
    push.setAttribute("aria-pressed", String(on));
    if (!on) return;
    // A quick tap can end before the next animation callback.
    if (sample === steps(name)*2) {
      sample = elapsed = 0;
      extra = [];
    }
    addPush();
    compute();
    render(true);
    play(true);
  }
  push.onpointerdown = event => {
    push.setPointerCapture(event.pointerId);
    hold(true);
  };
  push.onlostpointercapture = push.onpointercancel = push.onpointerup = push.onblur = () => hold(false);
  push.onkeydown = push.onkeyup = event => {
    if ([" ","Enter"].includes(event.key)) {
      event.preventDefault();
      if (!event.repeat) hold(event.type === "keydown");
    }
  };
  push.onclick = event => {
    if (event.detail === 0) { hold(true); hold(false); }
  };
  byId("experiment").hidden = false;
  setup();
  play(playing);
  motion.addEventListener("change", () => {
    if (motion.matches) for (const saved of experiments.values()) saved.playing = false;
    play(!motion.matches);
  });
  new MutationObserver(language).observe(document.documentElement,{attributeFilter:["data-lang"]});
  const resize = new ResizeObserver(() => render());
  resize.observe(byId("curves"));
  resize.observe(byId("bodies"));
  function resume() {
    last = null;
    if (!visible || document.hidden) hold(false);
    schedule();
  }
  document.addEventListener("visibilitychange",resume);
  new IntersectionObserver(entries => {
    visible = entries.at(-1).isIntersecting;
    resume();
  }).observe(byId("bodies").parentElement);
})();
