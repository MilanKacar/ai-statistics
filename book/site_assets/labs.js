// =====================================================================
// labs.js: library of animated, interactive labs.
// Usage in a chapter:   <div class="lab" data-lab="monty-hall"></div>
// Every lab renders a .labcard (canvas(es), sliders, Play/Pause/Reset,
// live stats, one-sentence note). Animation runs only while the lab is on
// screen and the tab is visible. No external libraries.
// =====================================================================
(function () {
  "use strict";
  var SL = window.StatsLab;
  var LABS = {};
  var uid = 0, ALL = [];

  // ---------------------------------------------------------------- utils
  function C(n) { return getComputedStyle(document.documentElement).getPropertyValue(n).trim(); }
  function pal() {
    return {
      ink: C("--ink") || "#222", soft: C("--ink-soft") || "#666", muted: C("--ink-muted") || "#888",
      border: C("--border") || "#ccc", panel: C("--panel") || "#fff", panel2: C("--panel-2") || "#f5f5f5",
      a: C("--accent") || "#4c78a8", b: "#e8891d", g: "#2f9e6a",
      r: C("--accent4") || "#e45756", v: "#b279a2", t: "#72b7b2"
    };
  }
  function h(tag, cls, html) { var e = document.createElement(tag); if (cls) e.className = cls; if (html != null) e.innerHTML = html; return e; }
  function ri(n) { return Math.floor(Math.random() * n); }
  function clamp(x, a, b) { return Math.max(a, Math.min(b, x)); }
  function fix(x, d) { return (isFinite(x) ? x : 0).toFixed(d); }
  function pct(x) { return (100 * x).toFixed(1) + "%"; }
  function randn() { return SL.randNormal(0, 1); }
  function T(ctx, s, x, y, col, al, sz, wt) {
    ctx.fillStyle = col; ctx.textAlign = al || "left";
    ctx.font = (wt || "") + " " + (sz || 11) + "px -apple-system,Segoe UI,Helvetica,Arial,sans-serif";
    ctx.fillText(s, x, y);
  }
  function clip(pl) { var m = pl.p.margin, c = pl.ctx; c.save(); c.beginPath(); c.rect(m.l, m.t, pl.W - m.l - m.r, pl.H - m.t - m.b); c.clip(); }
  function unclip(pl) { pl.ctx.restore(); }
  function fillPoly(pl, pts, col, a) {
    var c = pl.ctx, p = pl.p; if (pts.length < 3) return;
    c.save(); c.globalAlpha = a == null ? 0.3 : a; c.fillStyle = col; c.beginPath();
    pts.forEach(function (q, i) { var x = p.px(q[0]), y = p.py(q[1]); i ? c.lineTo(x, y) : c.moveTo(x, y); });
    c.closePath(); c.fill(); c.restore();
  }
  function stroke(pl, pts, col, w, a, dash) {
    var c = pl.ctx, p = pl.p; if (pts.length < 2) return;
    c.save(); c.globalAlpha = a == null ? 1 : a; c.strokeStyle = col; c.lineWidth = w || 2; c.setLineDash(dash || []);
    c.lineJoin = "round"; c.beginPath();
    pts.forEach(function (q, i) { var x = p.px(q[0]), y = p.py(q[1]); i ? c.lineTo(x, y) : c.moveTo(x, y); });
    c.stroke(); c.restore();
  }
  function dot(pl, x, y, r, col, a) {
    var c = pl.ctx; c.save(); c.globalAlpha = a == null ? 1 : a; c.fillStyle = col; c.beginPath();
    c.arc(x, y, r, 0, 6.2832); c.fill(); c.restore();
  }
  function niceTicks(lo, hi, n) {
    var raw = (hi - lo) / Math.max(1, n), mag = Math.pow(10, Math.floor(Math.log10(raw))), r = raw / mag;
    var st = (r < 1.5 ? 1 : r < 3 ? 2 : r < 7 ? 5 : 10) * mag, out = [];
    for (var v = Math.ceil(lo / st - 1e-9) * st; v <= hi + st * 1e-9; v += st) out.push(+v.toFixed(10));
    return { t: out, st: st };
  }
  function tl(v, st) { var d = Math.max(0, -Math.floor(Math.log10(st) + 1e-9)); return v.toFixed(Math.min(d, 4)); }
  // axes with light grid; opt: xl, yl, xt:[[v,label]], yt, noX, noY
  function ax(pl, c, opt) {
    opt = opt || {};
    var p = pl.p, x = pl.ctx, m = p.margin, W = pl.W, H = pl.H;
    var xd = p.xDomain, yd = p.yDomain;
    var xt = opt.xt || (function () { var n = niceTicks(xd[0], xd[1], Math.max(3, Math.floor((W - m.l - m.r) / 75))); return n.t.map(function (v) { return [v, tl(v, n.st)]; }); })();
    var yt = opt.yt || (function () { var n = niceTicks(yd[0], yd[1], Math.max(2, Math.floor((H - m.t - m.b) / 45))); return n.t.map(function (v) { return [v, tl(v, n.st)]; }); })();
    x.save(); x.lineWidth = 1;
    x.strokeStyle = c.border; x.globalAlpha = 0.45;
    yt.forEach(function (q) { var y = p.py(q[0]); x.beginPath(); x.moveTo(m.l, y); x.lineTo(W - m.r, y); x.stroke(); });
    x.globalAlpha = 1;
    x.beginPath(); x.moveTo(m.l, m.t); x.lineTo(m.l, H - m.b); x.lineTo(W - m.r, H - m.b); x.stroke();
    xt.forEach(function (q) { var px = p.px(q[0]); x.beginPath(); x.moveTo(px, H - m.b); x.lineTo(px, H - m.b + 4); x.stroke(); T(x, q[1], px, H - m.b + 15, c.soft, "center", 10.5); });
    yt.forEach(function (q) { var py = p.py(q[0]); T(x, q[1], m.l - 6, py + 3.5, c.soft, "right", 10.5); });
    if (opt.xl) T(x, opt.xl, m.l + (W - m.l - m.r) / 2, H - 3, c.soft, "center", 11);
    if (opt.yl) { x.translate(11, m.t + (H - m.t - m.b) / 2); x.rotate(-Math.PI / 2); T(x, opt.yl, 0, 0, c.soft, "center", 11); }
    x.restore();
  }
  function inv(pl, px, py) {
    var p = pl.p, m = p.margin;
    return [p.xDomain[0] + (px - m.l) / (pl.W - m.l - m.r) * (p.xDomain[1] - p.xDomain[0]),
            p.yDomain[0] + (pl.H - m.b - py) / (pl.H - m.t - m.b) * (p.yDomain[1] - p.yDomain[0])];
  }
  function lgamma(z) {
    var g = [676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7];
    if (z < 0.5) return Math.log(Math.PI / Math.sin(Math.PI * z)) - lgamma(1 - z);
    z -= 1; var x = 0.99999999999980993;
    for (var i = 0; i < 8; i++) x += g[i] / (z + i + 1);
    var t = z + 7.5;
    return 0.5 * Math.log(2 * Math.PI) + (z + 0.5) * Math.log(t) - t + Math.log(x);
  }
  function betaPDF(x, a, b) { return Math.exp((a - 1) * Math.log(x) + (b - 1) * Math.log(1 - x) + lgamma(a + b) - lgamma(a) - lgamma(b)); }
  function tQuant(conf, df) {
    var z = SL.tCriticalApprox(conf, 1e9), z3 = z * z * z, z5 = z3 * z * z, z7 = z5 * z * z;
    return z + (z3 + z) / (4 * df) + (5 * z5 + 16 * z3 + 3 * z) / (96 * df * df) +
      (3 * z7 + 19 * z5 + 17 * z3 - 15 * z) / (384 * df * df * df);
  }

  // ------------------------------------------------------------ framework
  var styleDone = false;
  function injectStyle() {
    if (styleDone) return; styleDone = true;
    var s = document.createElement("style");
    s.textContent = ".lab{max-width:100%;}.lab .labcard{max-width:100%;box-sizing:border-box;overflow:hidden;}" +
      ".lab .labcard canvas{touch-action:pan-y;max-width:100%;}.lab .labstat .val.sm{font-size:13px;line-height:1.5;}" +
      ".lab .labctrl{min-width:0;flex:1 1 200px;}";
    document.head.appendChild(s);
  }

  function build(c, o) {
    injectStyle();
    var L = { id: "lab" + (++uid) + "_", v: {}, plots: [], playing: o.autoplay !== false, visible: false,
      rate: o.rate || 30, acc: 0, o: o, continuous: !!o.continuous, c: pal(), hold: 0 };
    c.innerHTML = "";
    var card = h("div", "labcard"); c.appendChild(card);
    card.appendChild(h("div", "labkicker", o.title));

    (o.canvases || []).forEach(function (cs, i) {
      var wrap = h("div", "labcanvas-wrap"); wrap.style.overflow = "hidden"; if (i) wrap.style.marginTop = "10px";
      var cv = document.createElement("canvas"); cv.style.boxSizing = "border-box";
      cv.setAttribute("role", "img"); cv.setAttribute("aria-label", o.title);
      wrap.appendChild(cv); card.appendChild(wrap);
      var pl = { cv: cv, wrap: wrap, spec: cs, ctx: cv.getContext("2d"), W: 300, H: 200 };
      L.plots.push(pl);
      if (o.pointer) {
        var down = false;
        function ptr(e) {
          var r = cv.getBoundingClientRect();
          o.pointer(L, i, (e.clientX - r.left) * pl.W / r.width, (e.clientY - r.top) * pl.H / r.height, e);
        }
        cv.addEventListener("pointerdown", function (e) { down = true; ptr(e); });
        cv.addEventListener("pointermove", function (e) { if (down && o.drag) ptr(e); });
        window.addEventListener("pointerup", function () { down = false; });
      }
    });

    var row = h("div", "labrow"); card.appendChild(row);
    var playBtn = h("button", "labbtn", L.playing ? "Pause" : "Play"); playBtn.type = "button";
    var resetBtn = h("button", "labbtn secondary", "Reset"); resetBtn.type = "button";
    row.appendChild(playBtn); row.appendChild(resetBtn);
    L.setPlaying = function (b) { L.playing = b; playBtn.textContent = b ? "Pause" : "Play"; };
    playBtn.addEventListener("click", function () {
      L.setPlaying(!L.playing);
      if (L.playing && o.onPlay) o.onPlay(L);
      if (!L.playing) L.draw();
    });
    resetBtn.addEventListener("click", function () { L.reset(); });
    (o.buttons || []).forEach(function (bd) {
      var b = h("button", "labbtn secondary", bd.t); b.type = "button";
      b.addEventListener("click", function () { bd.fn(L); L.draw(); });
      row.appendChild(b);
    });

    if (o.controls && o.controls.length) {
      var cc = h("div", "labcontrols"); card.appendChild(cc);
      o.controls.forEach(function (k) {
        var d = h("div", "labctrl"), lab = h("label"), inp;
        var sp = h("span", null, k.label), bv = h("b"); lab.appendChild(sp); lab.appendChild(bv);
        lab.htmlFor = L.id + k.k; d.appendChild(lab);
        if (k.sel) {
          inp = document.createElement("select");
          k.sel.forEach(function (q) { var op = document.createElement("option"); op.value = q[0]; op.textContent = q[1]; inp.appendChild(op); });
          inp.value = k.val; L.v[k.k] = k.val; bv.textContent = "";
        } else {
          inp = document.createElement("input"); inp.type = "range"; inp.min = k.min; inp.max = k.max; inp.step = k.step || 1; inp.value = k.val;
          L.v[k.k] = +k.val; bv.textContent = k.fmt ? k.fmt(+k.val) : k.val;
        }
        inp.id = L.id + k.k; d.appendChild(inp); cc.appendChild(d);
        inp.addEventListener("input", function () {
          L.v[k.k] = k.sel ? inp.value : +inp.value;
          if (!k.sel) bv.textContent = k.fmt ? k.fmt(+inp.value) : inp.value;
          if (k.reset === false) { if (o.onParam) o.onParam(L, k.k); L.draw(); } else L.reset();
        });
      });
    }

    if (o.stats && o.stats.length) {
      var sg = h("div", "labstat-grid"); card.appendChild(sg); L.statEl = {};
      o.stats.forEach(function (s) {
        var b = h("div", "labstat"); b.appendChild(h("div", "lbl", s.label));
        var v = h("div", "val" + (s.small ? " sm" : ""), "-"); b.appendChild(v); sg.appendChild(b); L.statEl[s.k] = v;
      });
    }
    L.set = function (k, t) { if (L.statEl && L.statEl[k]) L.statEl[k].textContent = t; };
    if (o.legend) {
      var lg = h("div", "lablegend"); card.appendChild(lg);
      o.legend.forEach(function (q) { var s = h("span"); s.innerHTML = '<i class="labswatch"></i>' + q[1]; lg.appendChild(s); });
      // swatches are resolved lazily so theme colours apply
      L.legendEl = lg;
    }
    card.appendChild(h("p", "labnote", o.note));

    function sizeAll() {
      L.plots.forEach(function (pl) {
        var w = Math.floor(pl.wrap.clientWidth) || 300, sp = pl.spec;
        var hh = Math.round(clamp(w * (sp.ratio || 0.4), sp.min || 150, sp.max || 420));
        var dpr = Math.min(2, window.devicePixelRatio || 1);
        pl.cv.width = Math.round(w * dpr); pl.cv.height = Math.round(hh * dpr);
        pl.cv.style.height = hh + "px"; pl.cv.style.width = "100%";
        pl.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        pl.W = w; pl.H = hh;
        pl.p = SL.makePlot(pl.cv, sp.margin || { l: 42, r: 12, t: 10, b: 30 });
        pl.p.W = w; pl.p.H = hh;
      });
    }
    L.draw = function () {
      L.c = pal();
      if (L.legendEl && o.legend) {
        var sw = L.legendEl.querySelectorAll(".labswatch");
        o.legend.forEach(function (q, i) { var col = q[0]; if (sw[i]) sw[i].style.background = typeof col === "function" ? col(L.c) : col; });
      }
      try { o.draw(L); } catch (e) { if (window.console) console.error("lab draw", o.title, e); throw e; }
    };
    L.reset = function () { L.acc = 0; L.hold = 0; o.init(L); L.draw(); };
    L.stepOnce = function () { o.step(L); L.draw(); };
    L.resize = function () { sizeAll(); L.draw(); };
    sizeAll(); o.init(L); L.draw();

    // legend colours may be functions of palette; resolve now
    if (o.legend) L.draw();

    if ("IntersectionObserver" in window) {
      new IntersectionObserver(function (es) { es.forEach(function (e) { L.visible = e.isIntersecting; }); }, { threshold: 0.02 }).observe(card);
    } else L.visible = true;
    var lastW = card.clientWidth;
    if ("ResizeObserver" in window) {
      new ResizeObserver(function () { var w = card.clientWidth; if (Math.abs(w - lastW) > 1) { lastW = w; L.resize(); } }).observe(card);
    } else window.addEventListener("resize", function () { L.resize(); });
    ALL.push(L);
    return L;
  }

  var lastT = 0, looping = false;
  function tick(t) {
    requestAnimationFrame(tick);
    var dt = Math.min(100, t - (lastT || t)); lastT = t;
    if (document.hidden) return;
    ALL.forEach(function (L) {
      if (!L.visible || !L.playing) return;
      L.acc += dt; var iv = 1000 / L.rate, n = 0;
      while (L.acc >= iv && n < 4) { L.o.step(L); L.acc -= iv; n++; }
      if (L.acc > iv * 4) L.acc = 0;
      if (n || L.continuous) L.draw();
    });
  }
  // theme switches redraw paused labs
  function watchTheme() {
    if (!window.MutationObserver) return;
    new MutationObserver(function () { ALL.forEach(function (L) { L.draw(); }); })
      .observe(document.documentElement, { attributes: true });
  }

  // ====================================================== 1. MONTY HALL
  LABS["monty-hall"] = function (c) {
    var g, sim, hist, manual, mine;
    function newGame() { g = { car: ri(3), pick: -1, open: -1, phase: 0, win: false, how: "" }; }
    function host() { var o = [0, 1, 2].filter(function (d) { return d !== g.pick && d !== g.car; }); g.open = o[ri(o.length)]; }
    function finish(sw) { var f = sw ? 3 - g.pick - g.open : g.pick; g.win = f === g.car; g.how = sw ? "switch" : "stay"; g.final = f; g.phase = 2; mine.n++; if (g.win) mine.w++; mine[sw ? "sn" : "tn"]++; if (g.win) mine[sw ? "sw" : "tw"]++; }
    function msg() {
      if (manual) {
        if (g.phase === 0) return "Tap a door to pick it.";
        if (g.phase === 1) return "Host opened door " + (g.open + 1) + " (a goat). Stay or switch?";
        return (g.win ? "You WIN the car!" : "Goat. You lose.") + " (" + g.how + "). Tap to play again.";
      }
      return "Auto: pick " + (g.pick + 1) + ", host opens " + (g.open + 1) + " -> " + (g.pick === g.car ? "staying wins" : "switching wins");
    }
    return build(c, {
      title: "Live - the Monty Hall game: play it, then let 5000 games decide", rate: 10,
      canvases: [{ ratio: 0.36, min: 150, max: 210, margin: { l: 8, r: 8, t: 8, b: 8 } }, { ratio: 0.42, min: 190, max: 300 }],
      controls: [{ k: "spd", label: "Auto games per tick", min: 1, max: 40, val: 1, reset: false }],
      buttons: [{ t: "Play it myself", fn: function (L) { manual = true; L.setPlaying(false); newGame(); } },
                { t: "Stay", fn: function () { if (manual && g.phase === 1) finish(false); } },
                { t: "Switch", fn: function () { if (manual && g.phase === 1) finish(true); } }],
      onPlay: function (L) { manual = false; },
      pointer: function (L, i, x) {
        if (i !== 0 || !manual) return;
        var pl = L.plots[0];
        if (g.phase === 0) { g.pick = clamp(Math.floor(x / (pl.W / 3)), 0, 2); host(); g.phase = 1; }
        else if (g.phase === 2) newGame();
        L.draw();
      },
      stats: [{ k: "st", label: "Stay wins" }, { k: "sw", label: "Switch wins" }, { k: "n", label: "Auto games" }, { k: "me", label: "Your record", small: true }],
      legend: [[function (c) { return c.r; }, "always stay (-> 1/3)"], [function (c) { return c.g; }, "always switch (-> 2/3)"]],
      note: "Watch the red line settle near 1/3 and the green line near 2/3: the host's reveal is information, so your first pick keeps its 1/3 odds while the other closed door inherits 2/3.",
      init: function (L) { sim = { st: 0, sw: 0, n: 0 }; hist = []; manual = false; mine = { n: 0, w: 0, tn: 0, tw: 0, sn: 0, sw: 0 }; newGame(); g.pick = ri(3); host(); g.phase = 1; L.setPlaying(true); },
      step: function (L) {
        if (manual || sim.n >= 5000) { if (sim.n >= 5000) L.setPlaying(false); return; }
        for (var i = 0; i < L.v.spd; i++) {
          newGame(); g.pick = ri(3); host(); g.phase = 1;
          sim.n++; if (g.pick === g.car) sim.st++; else sim.sw++;
          hist.push([sim.n, sim.st / sim.n, sim.sw / sim.n]);
        }
      },
      draw: function (L) {
        var c = L.c, pl = L.plots[0], x = pl.ctx, W = pl.W, H = pl.H;
        x.clearRect(0, 0, W, H);
        var dw = Math.min(110, W / 3 - 16), top = 8, dh = H - 44;
        for (var d = 0; d < 3; d++) {
          var cx = W * (d + 0.5) / 3, x0 = cx - dw / 2, opened = g.open === d, reveal = g.phase === 2 || (!manual && g.phase === 1 && false);
          var isCar = g.car === d, shown = opened || reveal;
          x.save();
          x.fillStyle = shown ? (isCar ? c.g : c.panel2) : c.a; x.globalAlpha = shown ? (isCar ? 0.8 : 1) : 0.28;
          x.fillRect(x0, top, dw, dh); x.restore();
          x.lineWidth = g.pick === d ? 4 : 1.5; x.strokeStyle = g.pick === d ? c.b : c.border;
          x.strokeRect(x0, top, dw, dh);
          if (shown) T(x, isCar ? "CAR" : "GOAT", cx, top + dh / 2 + 5, isCar ? c.ink : c.soft, "center", 15, "700");
          else T(x, "" + (d + 1), cx, top + dh / 2 + 10, c.ink, "center", 30, "700");
          if (g.pick === d) T(x, "your pick", cx, top + 15, c.b, "center", 11, "700");
        }
        T(x, msg(), W / 2, H - 10, c.soft, "center", W < 420 ? 11 : 12.5);
        pl = L.plots[1]; x = pl.ctx; var p = pl.p; p.clear();
        var nmax = Math.max(50, sim.n);
        p.setDomain([0, nmax], [0, 1]); ax(pl, c, { xl: "games played", yl: "win rate", yt: [[0, "0"], [1 / 3, "1/3"], [2 / 3, "2/3"], [1, "1"]] });
        p.hline(1 / 3, c.r, true, 1); p.hline(2 / 3, c.g, true, 1);
        var step = Math.max(1, Math.floor(hist.length / 400));
        var a = [], b = [];
        for (var i = 0; i < hist.length; i += step) { a.push([hist[i][0], hist[i][1]]); b.push([hist[i][0], hist[i][2]]); }
        if (hist.length) { var q = hist[hist.length - 1]; a.push([q[0], q[1]]); b.push([q[0], q[2]]); }
        stroke(pl, a, c.r, 2); stroke(pl, b, c.g, 2);
        L.set("st", sim.n ? pct(sim.st / sim.n) : "-"); L.set("sw", sim.n ? pct(sim.sw / sim.n) : "-"); L.set("n", sim.n);
        L.set("me", mine.n ? "stay " + mine.tw + "/" + mine.tn + ", switch " + mine.sw + "/" + mine.sn : "none yet");
      }
    });
  };

  // ========================================================= 2. BIRTHDAY
  LABS["birthday"] = function (c) {
    var room, rooms, hits;
    function theory(n) { var p = 1; for (var i = 0; i < n; i++) p *= (365 - i) / 365; return 1 - p; }
    function newRoom() { room = { cells: new Array(365).fill(0), k: 0, coll: false, done: false }; }
    return build(c, {
      title: "Live - the birthday paradox: how fast do shared birthdays appear?", rate: 12,
      canvases: [{ ratio: 0.36, min: 150, max: 220, margin: { l: 8, r: 8, t: 22, b: 8 } }, { ratio: 0.42, min: 200, max: 300 }],
      controls: [{ k: "n", label: "People in the room", min: 2, max: 80, val: 23 }, { k: "spd", label: "People added per tick", min: 1, max: 15, val: 1, reset: false }],
      stats: [{ k: "th", label: "Theory P(match)" }, { k: "emp", label: "Simulated" }, { k: "rooms", label: "Rooms" }],
      legend: [[function (c) { return c.a; }, "a birthday"], [function (c) { return c.r; }, "shared birthday"]],
      note: "Each square is one of 365 days; people drop in one at a time. With only 23 people a match is already about 50% likely because there are 253 pairs, not 23.",
      init: function (L) { rooms = 0; hits = 0; newRoom(); },
      step: function (L) {
        for (var s = 0; s < L.v.spd; s++) {
          if (room.k < L.v.n) { var d = ri(365); if (room.cells[d] > 0) room.coll = true; room.cells[d]++; room.k++; }
          else {
            rooms++; if (room.coll) hits++;
            for (var r = 0; r < 40; r++) { var seen = {}, col = false; for (var i = 0; i < L.v.n; i++) { var dd = ri(365); if (seen[dd]) { col = true; break; } seen[dd] = 1; } rooms++; if (col) hits++; }
            newRoom();
          }
        }
      },
      draw: function (L) {
        var c = L.c, pl = L.plots[0], x = pl.ctx, W = pl.W, H = pl.H; x.clearRect(0, 0, W, H);
        var cols = 37, rowsN = 10, cw = (W - 16) / cols, ch = (H - 30) / rowsN, sz = Math.min(cw, ch) - 1.5;
        for (var d = 0; d < 365; d++) {
          var cx = 8 + (d % cols) * cw, cy = 26 + Math.floor(d / cols) * ch, n = room.cells[d];
          x.fillStyle = n > 1 ? c.r : n === 1 ? c.a : c.border; x.globalAlpha = n ? 1 : 0.6;
          x.fillRect(cx, cy, sz, sz);
        }
        x.globalAlpha = 1;
        T(x, "room: " + room.k + " / " + L.v.n + " people" + (room.coll ? "   - shared birthday!" : ""), 8, 15, room.coll ? c.r : c.soft, "left", 12, "600");
        pl = L.plots[1]; x = pl.ctx; var p = pl.p; p.clear(); p.setDomain([0, 80], [0, 1]);
        ax(pl, c, { xl: "people in room", yl: "P(some shared birthday)" });
        var pts = []; for (var n2 = 1; n2 <= 80; n2++) pts.push([n2, theory(n2)]);
        fillPoly(pl, pts.concat([[80, 0], [1, 0]]), c.a, 0.18); stroke(pl, pts, c.a, 2.5);
        p.hline(0.5, c.muted, true, 1);
        var tv = theory(L.v.n); p.vline(L.v.n, c.b, true);
        dot(pl, p.px(L.v.n), p.py(tv), 6, c.b);
        L.set("th", pct(tv)); L.set("emp", rooms ? pct(hits / rooms) : "-"); L.set("rooms", rooms);
      }
    });
  };

  // ======================================================= 3. GALTON BOARD
  LABS["galton-board"] = function (c) {
    var balls, counts, N, sum, sumsq, geo;
    function geom(L, pl) {
      var R = L.v.R, W = pl.W, H = pl.H, dx = Math.min(34, (W - 24) / (R + 1));
      return { R: R, dx: dx, xc: W / 2, y0: 16, dy: Math.min(26, (H * 0.5) / (R + 1)), base: H - 8, bh: H * 0.3 };
    }
    return build(c, {
      title: "Live - Galton board: many coin-flip bounces build a bell curve", rate: 60,
      canvases: [{ ratio: 0.85, min: 300, max: 430, margin: { l: 8, r: 8, t: 8, b: 8 } }],
      controls: [{ k: "R", label: "Rows of pegs", min: 4, max: 14, val: 10 }, { k: "p", label: "Bias: P(bounce right)", min: 0.1, max: 0.9, step: 0.05, val: 0.5, fmt: function (v) { return v.toFixed(2); } },
                 { k: "drop", label: "Drop rate", min: 1, max: 10, val: 5, reset: false }],
      stats: [{ k: "n", label: "Balls landed" }, { k: "mu", label: "Mean bin (theory)", small: true }, { k: "sd", label: "Std dev (theory)", small: true }],
      legend: [[function (c) { return c.a; }, "balls per bin"], [function (c) { return c.b; }, "Binomial(n, p)"], [function (c) { return c.g; }, "Normal approximation"]],
      note: "Each ball makes n independent left/right choices, so its final bin is Binomial(n, p); with many balls the pile approaches the normal curve (the CLT), shifted if the board is biased.",
      init: function (L) { balls = []; counts = new Array(L.v.R + 1).fill(0); N = 0; sum = 0; sumsq = 0; },
      step: function (L) {
        if (N >= 4000) { L.setPlaying(false); return; }
        if (balls.length < 60 && Math.random() < L.v.drop * 0.045) {
          var path = [0]; for (var i = 0; i < L.v.R; i++) path.push(path[i] + (Math.random() < L.v.p ? 1 : 0));
          balls.push({ path: path, s: 0 });
        }
        for (var j = balls.length - 1; j >= 0; j--) {
          var b = balls[j]; b.s += 0.15;
          if (b.s >= L.v.R + 0.6) { var k = b.path[L.v.R]; counts[k]++; N++; sum += k; sumsq += k * k; balls.splice(j, 1); }
        }
      },
      draw: function (L) {
        var c = L.c, pl = L.plots[0], x = pl.ctx, W = pl.W, H = pl.H; x.clearRect(0, 0, W, H);
        var g = geom(L, pl), R = g.R;
        for (var r = 0; r < R; r++) for (var j = 0; j <= r; j++) dot(pl, g.xc + (j - r / 2) * g.dx, g.y0 + r * g.dy, 2.2, c.muted, 0.8);
        // bins
        var pmf = [], mx = 1; for (var k = 0; k <= R; k++) { pmf[k] = SL.binomPMF(k, R, L.v.p); }
        var mu = R * L.v.p, sd = Math.sqrt(R * L.v.p * (1 - L.v.p));
        var cmax = 1; counts.forEach(function (q) { cmax = Math.max(cmax, q); });
        var ymax = Math.max(cmax, Math.max.apply(null, pmf) * Math.max(N, 1)) * 1.08; if (ymax < 4) ymax = 4;
        var bw = g.dx * 0.86;
        x.strokeStyle = c.border; x.beginPath(); x.moveTo(8, g.base); x.lineTo(W - 8, g.base); x.stroke();
        for (var k2 = 0; k2 <= R; k2++) {
          var bx = g.xc + (k2 - R / 2) * g.dx, bh = counts[k2] / ymax * g.bh;
          x.fillStyle = c.a; x.globalAlpha = 0.85; x.fillRect(bx - bw / 2, g.base - bh, bw, bh); x.globalAlpha = 1;
        }
        if (N > 0) {
          x.strokeStyle = c.b; x.lineWidth = 2; x.setLineDash([]); x.beginPath();
          for (var k3 = 0; k3 <= R; k3++) { var xx = g.xc + (k3 - R / 2) * g.dx, yy = g.base - pmf[k3] * N / ymax * g.bh; k3 ? x.lineTo(xx, yy) : x.moveTo(xx, yy); }
          x.stroke(); x.strokeStyle = c.g; x.setLineDash([5, 4]); x.beginPath();
          for (var q = 0; q <= 80; q++) { var kk = -0.5 + (R + 1) * q / 80, d = SL.normalPDF(kk, mu, sd) * N / ymax * g.bh; var px = g.xc + (kk - R / 2) * g.dx; q ? x.lineTo(px, g.base - d) : x.moveTo(px, g.base - d); }
          x.stroke(); x.setLineDash([]);
        }
        balls.forEach(function (b) {
          var s = Math.min(b.s, R), r0 = Math.floor(s), f = s - r0, r1 = Math.min(R, r0 + 1);
          var xa = g.xc + (b.path[r0] - r0 / 2) * g.dx, xb = g.xc + (b.path[r1] - r1 / 2) * g.dx;
          var yv = b.s > R ? g.y0 + (R - 0.2) * g.dy + (b.s - R) / 0.6 * (g.base - g.y0 - R * g.dy) : g.y0 + (r0 - 0.5 + f) * g.dy;
          var xv = b.s > R ? xb : xa + (xb - xa) * Math.min(1, f * 1.6);
          dot(pl, xv, yv, 4, c.r);
        });
        L.set("n", N); L.set("mu", N ? fix(sum / N, 2) + " (" + fix(mu, 2) + ")" : "- (" + fix(mu, 2) + ")");
        L.set("sd", N > 1 ? fix(Math.sqrt(Math.max(0, sumsq / N - Math.pow(sum / N, 2))), 2) + " (" + fix(sd, 2) + ")" : "- (" + fix(sd, 2) + ")");
      }
    });
  };

  // ======================================================= 4. RANDOM WALK
  LABS["random-walk"] = function (c) {
    var NP = 30, TT = 300, paths, t, hold;
    return build(c, {
      title: "Live - random walks: drift moves the centre, volatility sets the spread", rate: 60,
      canvases: [{ ratio: 0.55, min: 240, max: 380 }],
      controls: [{ k: "mu", label: "Drift per step (mu)", min: -0.2, max: 0.2, step: 0.01, val: 0.04, fmt: function (v) { return v.toFixed(2); } },
                 { k: "sig", label: "Volatility per step (sigma)", min: 0.2, max: 2, step: 0.1, val: 1, fmt: function (v) { return v.toFixed(1); } }],
      stats: [{ k: "t", label: "Time t" }, { k: "m", label: "Mean (theory)", small: true }, { k: "s", label: "Spread (theory)", small: true }],
      legend: [[function (c) { return c.a; }, "30 simulated walks"], [function (c) { return c.b; }, "mean + drift: mu t"], [function (c) { return c.r; }, "band +/- sigma sqrt(t)"]],
      note: "The red band widens like the square root of time, not linearly: quadrupling t only doubles the typical distance from the drifting mean line.",
      init: function (L) { paths = []; for (var i = 0; i < NP; i++) paths.push([0]); t = 0; hold = 0; },
      step: function (L) {
        if (t >= TT) { if (++hold > 80) L.reset(); return; }
        for (var k = 0; k < 2 && t < TT; k++) { t++; paths.forEach(function (p) { p.push(p[p.length - 1] + L.v.mu + L.v.sig * randn()); }); }
      },
      draw: function (L) {
        var c = L.c, pl = L.plots[0], p = pl.p, m = Math.abs(L.v.mu) * TT + 3.3 * L.v.sig * Math.sqrt(TT);
        p.clear(); p.setDomain([0, TT], [-m, m]); ax(pl, c, { xl: "time t", yl: "position" });
        clip(pl);
        var up = [], dn = [];
        for (var i = 0; i <= TT; i += 5) { var s = L.v.sig * Math.sqrt(i); up.push([i, L.v.mu * i + s]); dn.push([i, L.v.mu * i - s]); }
        fillPoly(pl, up.concat(dn.reverse()), c.r, 0.14);
        stroke(pl, up, c.r, 1.5, 0.9); stroke(pl, dn, c.r, 1.5, 0.9);
        p.hline(0, c.muted, true, 1);
        stroke(pl, [[0, 0], [TT, L.v.mu * TT]], c.b, 2, 1, [6, 4]);
        paths.forEach(function (pa, j) { stroke(pl, pa.map(function (v, i) { return [i, v]; }), c.a, 1.2, 0.55); });
        paths.forEach(function (pa) { dot(pl, p.px(t), p.py(pa[pa.length - 1]), 2.5, c.a, 0.9); });
        unclip(pl);
        var vals = paths.map(function (pa) { return pa[pa.length - 1]; });
        L.set("t", t); L.set("m", fix(SL.mean(vals), 1) + " (" + fix(L.v.mu * t, 1) + ")");
        L.set("s", t > 1 ? fix(SL.std(vals, 1), 2) + " (" + fix(L.v.sig * Math.sqrt(t), 2) + ")" : "-");
      }
    });
  };

  // ===================================================== 5. GAMBLER'S RUIN
  LABS["gamblers-ruin"] = function (c) {
    var M = 300, SHOW = 25, w, alive, hist, t, ruined, won, rounds, hold;
    function ruinP(w0, N, p) {
      if (Math.abs(p - 0.5) < 1e-9) return 1 - w0 / N;
      var r = (1 - p) / p; return (Math.pow(r, w0) - Math.pow(r, N)) / (1 - Math.pow(r, N));
    }
    function newRound(L) {
      var w0 = Math.min(L.v.w0, L.v.N - 1);
      w = new Array(M).fill(w0); alive = new Array(M).fill(true); t = 0;
      hist = []; for (var i = 0; i < SHOW; i++) hist.push([w0]);
    }
    return build(c, {
      title: "Live - gambler's ruin: 300 gamblers bet $1 at a time until broke or rich", rate: 30,
      canvases: [{ ratio: 0.5, min: 210, max: 330 }, { ratio: 0.38, min: 170, max: 260 }],
      controls: [{ k: "w0", label: "Starting wealth ($)", min: 1, max: 30, val: 8 }, { k: "N", label: "Target ($)", min: 5, max: 50, val: 20 },
                 { k: "p", label: "P(win each bet)", min: 0.3, max: 0.7, step: 0.01, val: 0.48, fmt: function (v) { return v.toFixed(2); } }],
      stats: [{ k: "th", label: "Theory P(ruin)" }, { k: "emp", label: "Simulated" }, { k: "g", label: "Gamblers done" }],
      legend: [[function (c) { return c.r; }, "ruined"], [function (c) { return c.g; }, "hit target"], [function (c) { return c.a; }, "still playing"]],
      note: "Even a slightly unfair game (p just below 0.5) ruins most gamblers because the casino has far deeper pockets; at p = 0.5 ruin probability is exactly 1 - w/N.",
      init: function (L) { ruined = 0; won = 0; rounds = 0; hold = 0; newRound(L); },
      step: function (L) {
        if (rounds >= 60) { L.setPlaying(false); return; }
        var N = L.v.N, any = false;
        for (var s = 0; s < 2; s++) {
          t++; any = false;
          for (var i = 0; i < M; i++) {
            if (!alive[i]) continue;
            w[i] += Math.random() < L.v.p ? 1 : -1;
            if (w[i] <= 0) { alive[i] = false; ruined++; w[i] = 0; } else if (w[i] >= N) { alive[i] = false; won++; w[i] = N; } else any = true;
            if (i < SHOW) hist[i].push(w[i]);
          }
          if (!any || t > 700) break;
        }
        if (!any || t > 700) { if (++hold > 25) { hold = 0; rounds++; newRound(L); } }
      },
      draw: function (L) {
        var c = L.c, pl = L.plots[0], p = pl.p, N = L.v.N, w0 = Math.min(L.v.w0, N - 1);
        p.clear(); p.setDomain([0, Math.max(60, t)], [0, N]); ax(pl, c, { xl: "bets placed", yl: "wealth ($)" });
        p.hline(0, c.r, false, 2); p.hline(N, c.g, false, 2);
        clip(pl);
        hist.forEach(function (hh, i) {
          var end = hh[hh.length - 1], col = end <= 0 ? c.r : end >= N ? c.g : c.a;
          stroke(pl, hh.map(function (v, k) { return [k, v]; }), col, 1.3, end <= 0 || end >= N ? 0.9 : 0.6);
        });
        unclip(pl);
        var pl2 = L.plots[1], p2 = pl2.p; p2.clear(); p2.setDomain([0, N], [0, 1]);
        ax(pl2, c, { xl: "starting wealth ($)", yl: "P(ruin)" });
        var pts = []; for (var k = 0; k <= N; k++) pts.push([k, ruinP(k, N, L.v.p)]);
        fillPoly(pl2, pts.concat([[N, 0], [0, 0]]), c.r, 0.14); stroke(pl2, pts, c.r, 2.5);
        var th = ruinP(w0, N, L.v.p); p2.vline(w0, c.muted, true);
        dot(pl2, p2.px(w0), p2.py(th), 6, c.r);
        var done = ruined + won;
        if (done) { var em = ruined / done; pl2.ctx.lineWidth = 3; pl2.ctx.strokeStyle = c.b; pl2.ctx.beginPath(); pl2.ctx.arc(p2.px(w0), p2.py(em), 10, 0, 6.2832); pl2.ctx.stroke(); }
        L.set("th", pct(th)); L.set("emp", done ? pct(ruined / done) : "-"); L.set("g", done);
      }
    });
  };

  // ========================================================== 6. LLN COIN
  LABS["lln-coin"] = function (c) {
    var R = 5, MAXN = 20000, heads, f, n;
    return build(c, {
      title: "Live - law of large numbers: the running frequency of heads", rate: 30,
      canvases: [{ ratio: 0.55, min: 240, max: 360 }],
      controls: [{ k: "p", label: "True P(heads)", min: 0.1, max: 0.9, step: 0.05, val: 0.5, fmt: function (v) { return v.toFixed(2); } },
                 { k: "spd", label: "Flips per tick", min: 1, max: 100, val: 6, reset: false }],
      stats: [{ k: "n", label: "Flips" }, { k: "f", label: "Run 1 frequency" }, { k: "band", label: "Band +/-2 sd" }, { k: "in", label: "Runs in band" }],
      legend: [[function (c) { return c.a; }, "5 independent runs"], [function (c) { return c.r; }, "+/- 2 sqrt(p(1-p)/n) band"]],
      note: "All five runs wobble wildly at first, then funnel into the shrinking red band around p: the frequency converges, but only at the slow 1/sqrt(n) rate.",
      init: function (L) { heads = new Array(R).fill(0); n = 0; f = []; for (var i = 0; i < R; i++) f.push(new Float32Array(MAXN + 1)); },
      step: function (L) {
        if (n >= MAXN) { L.setPlaying(false); return; }
        for (var s = 0; s < L.v.spd && n < MAXN; s++) { n++; for (var r = 0; r < R; r++) { if (Math.random() < L.v.p) heads[r]++; f[r][n] = heads[r] / n; } }
      },
      draw: function (L) {
        var c = L.c, pl = L.plots[0], p = pl.p, pp = L.v.p, q = 1 - pp, lo = Math.max(0, pp - 0.4), hi = Math.min(1, pp + 0.4), xm = Math.log10(MAXN);
        p.clear(); p.setDomain([0, xm], [lo, hi]);
        ax(pl, c, { xl: "number of flips (log scale)", yl: "fraction heads", xt: [[0, "1"], [1, "10"], [2, "100"], [3, "1k"], [4, "10k"]] });
        clip(pl);
        var up = [], dn = [];
        for (var i = 0; i <= 80; i++) { var x = xm * i / 80, nn = Math.pow(10, x), hw = 2 * Math.sqrt(pp * q / nn); up.push([x, pp + hw]); dn.push([x, pp - hw]); }
        fillPoly(pl, up.concat(dn.slice().reverse()), c.r, 0.13); stroke(pl, up, c.r, 1.3, 0.9); stroke(pl, dn, c.r, 1.3, 0.9);
        p.hline(pp, c.b, true, 1.5);
        var cols = [c.a, c.g, c.v, c.t, c.ink];
        for (var r = 0; r < R; r++) {
          var pts = [], stp = Math.max(1, Math.floor(n / 500));
          for (var k = 1; k <= n; k += stp) pts.push([Math.log10(k), f[r][k]]);
          if (n > 0) pts.push([Math.log10(n), f[r][n]]);
          stroke(pl, pts, cols[r], 1.5, 0.8);
        }
        unclip(pl);
        var inb = 0, hw2 = 2 * Math.sqrt(pp * q / Math.max(1, n));
        for (var r2 = 0; r2 < R; r2++) if (n && Math.abs(f[r2][n] - pp) <= hw2) inb++;
        L.set("n", n); L.set("f", n ? fix(f[0][n], 3) : "-"); L.set("band", n ? "+/-" + fix(hw2, 3) : "-"); L.set("in", n ? inb + " / " + R : "-");
      }
    });
  };

  // ============================================================== 7. MCMC
  LABS["mcmc-metropolis"] = function (c) {
    var BINS = 60, LO = -6, HI = 7, x0, cnt, trace, nIt, nAcc, last;
    function dens(x) { return 0.4 * SL.normalPDF(x, -2, 0.7) + 0.6 * SL.normalPDF(x, 2.5, 1.0); }
    return build(c, {
      title: "Live - Metropolis sampler exploring a two-hump target density", rate: 20,
      canvases: [{ ratio: 0.5, min: 220, max: 340 }, { ratio: 0.28, min: 130, max: 200 }],
      controls: [{ k: "w", label: "Proposal width (step size)", min: 0.1, max: 6, step: 0.1, val: 1, fmt: function (v) { return v.toFixed(1); } },
                 { k: "spd", label: "Iterations per tick", min: 1, max: 60, val: 3, reset: false }],
      stats: [{ k: "n", label: "Iterations" }, { k: "acc", label: "Acceptance rate" }, { k: "x", label: "Current x" }],
      legend: [[function (c) { return c.g; }, "true target density"], [function (c) { return c.a; }, "histogram of the chain"], [function (c) { return c.b; }, "current state"]],
      note: "Tiny steps are almost always accepted but crawl and never cross the valley; huge steps jump the valley but get rejected; a middle width (acceptance 25-50%) mixes best.",
      init: function (L) { x0 = -2; cnt = new Array(BINS).fill(0); trace = []; nIt = 0; nAcc = 0; last = null; },
      step: function (L) {
        for (var s = 0; s < L.v.spd; s++) {
          var xp = x0 + L.v.w * randn(), a = dens(xp) / dens(x0), ok = Math.random() < a;
          last = { from: x0, prop: xp, ok: ok }; nIt++; if (ok) { x0 = xp; nAcc++; }
          var b = Math.floor((x0 - LO) / (HI - LO) * BINS); if (b >= 0 && b < BINS) cnt[b]++;
          trace.push(x0); if (trace.length > 300) trace.shift();
        }
      },
      draw: function (L) {
        var c = L.c, pl = L.plots[0], p = pl.p, bw = (HI - LO) / BINS, tot = Math.max(1, cnt.reduce(function (a, b) { return a + b; }, 0));
        p.clear(); p.setDomain([LO, HI], [0, 0.42]); ax(pl, c, { xl: "x", yl: "density" });
        for (var i = 0; i < BINS; i++) { var d = cnt[i] / tot / bw; if (!d) continue; var xa = p.px(LO + i * bw), xb = p.px(LO + (i + 1) * bw); pl.ctx.globalAlpha = 0.6; pl.ctx.fillStyle = c.a; pl.ctx.fillRect(xa + 0.5, p.py(d), xb - xa - 1, p.py(0) - p.py(d)); pl.ctx.globalAlpha = 1; }
        var pts = []; for (var k = 0; k <= 200; k++) { var xx = LO + (HI - LO) * k / 200; pts.push([xx, dens(xx)]); }
        stroke(pl, pts, c.g, 2.5);
        if (last) {
          p.vline(x0, c.b, false);
          dot(pl, p.px(last.prop), p.py(dens(last.prop)), 6, last.ok ? c.g : c.r);
          pl.ctx.strokeStyle = last.ok ? c.g : c.r; pl.ctx.lineWidth = 1.5; pl.ctx.setLineDash([4, 3]); pl.ctx.beginPath();
          pl.ctx.moveTo(p.px(last.from), p.py(dens(last.from))); pl.ctx.lineTo(p.px(last.prop), p.py(dens(last.prop))); pl.ctx.stroke(); pl.ctx.setLineDash([]);
          dot(pl, p.px(last.from), p.py(dens(last.from)), 5, c.b);
        }
        var pl2 = L.plots[1], p2 = pl2.p; p2.clear(); p2.setDomain([0, 300], [LO, HI]); ax(pl2, c, { xl: "last 300 iterations (trace)", yl: "x", xt: [] });
        stroke(pl2, trace.map(function (v, i) { return [i + (300 - trace.length), v]; }), c.b, 1.5);
        L.set("n", nIt); L.set("acc", nIt ? pct(nAcc / nIt) : "-"); L.set("x", fix(x0, 2));
      }
    });
  };

  // ===================================================== 8. GRADIENT DESCENT
  LABS["gradient-descent"] = function (c) {
    var TH = 0.55, A = 1, B = 10, ct = Math.cos(TH), st = Math.sin(TH), pos, vel, losses, status, sx = -3.2, sy = 1.3;
    function f(x, y) { var u = x * ct + y * st, v = -x * st + y * ct; return 0.5 * (A * u * u + B * v * v); }
    function grad(x, y) { var u = x * ct + y * st, v = -x * st + y * ct, gu = A * u, gv = B * v; return [gu * ct - gv * st, gu * st + gv * ct]; }
    return build(c, {
      title: "Live - gradient descent on a stretched bowl: learning rate and momentum", rate: 20,
      canvases: [{ ratio: 0.5, min: 220, max: 320, margin: { l: 10, r: 10, t: 10, b: 10 } }, { ratio: 0.26, min: 130, max: 190 }],
      controls: [{ k: "lr", label: "Learning rate", min: 0.01, max: 0.3, step: 0.005, val: 0.17, fmt: function (v) { return v.toFixed(3); } },
                 { k: "mom", label: "Momentum", min: 0, max: 0.95, step: 0.05, val: 0, fmt: function (v) { return v.toFixed(2); } }],
      pointer: function (L, i, x, y) { if (i === 0) { var q = inv(L.plots[0], x, y); sx = clamp(q[0], -3.8, 3.8); sy = clamp(q[1], -1.9, 1.9); L.reset(); } },
      drag: true,
      stats: [{ k: "it", label: "Step" }, { k: "loss", label: "Loss" }, { k: "st", label: "Status" }],
      legend: [[function (c) { return c.b; }, "path of the iterates"], [function (c) { return c.a; }, "loss contours"]],
      note: "Tap the contour plot to choose a start. A rate near 0.2 zig-zags across the narrow valley and above it diverges; momentum smooths the zig-zag but adds overshoot, and too much with a big rate diverges.",
      init: function (L) { pos = [[sx, sy]]; vel = [0, 0]; losses = [f(sx, sy)]; status = "running"; },
      step: function (L) {
        if (status !== "running") return;
        var q = pos[pos.length - 1], g = grad(q[0], q[1]);
        vel[0] = L.v.mom * vel[0] + g[0]; vel[1] = L.v.mom * vel[1] + g[1];
        var nx = q[0] - L.v.lr * vel[0], ny = q[1] - L.v.lr * vel[1], l = f(nx, ny);
        pos.push([nx, ny]); losses.push(l);
        if (!isFinite(l) || l > 1e6) status = "DIVERGED"; else if (l < 1e-8) status = "converged"; else if (pos.length > 400) status = "stopped";
        if (status !== "running") L.setPlaying(false);
      },
      draw: function (L) {
        var c = L.c, pl = L.plots[0], p = pl.p, W = pl.W, H = pl.H, s = Math.min((W - 20) / 8, (H - 20) / 4);
        p.margin = { l: (W - 8 * s) / 2, r: (W - 8 * s) / 2, t: (H - 4 * s) / 2, b: (H - 4 * s) / 2 };
        p.clear(); p.setDomain([-4, 4], [-2, 2]);
        pl.ctx.strokeStyle = c.border; pl.ctx.strokeRect(p.margin.l, p.margin.t, 8 * s, 4 * s);
        clip(pl);
        [0.5, 1.5, 3, 5, 8, 12, 18, 26, 36].forEach(function (lv) {
          var pts = []; for (var i = 0; i <= 90; i++) { var ph = 6.2832 * i / 90, a = Math.sqrt(2 * lv / A) * Math.cos(ph), b = Math.sqrt(2 * lv / B) * Math.sin(ph); pts.push([a * ct - b * st, a * st + b * ct]); }
          stroke(pl, pts, c.a, 1.2, 0.55);
        });
        stroke(pl, pos, c.b, 2);
        pos.forEach(function (q, i) { if (i % 1 === 0) dot(pl, p.px(q[0]), p.py(q[1]), i === 0 ? 5 : 2.4, i === 0 ? c.g : c.b); });
        var e = pos[pos.length - 1]; dot(pl, p.px(e[0]), p.py(e[1]), 5.5, c.r);
        dot(pl, p.px(0), p.py(0), 3, c.ink);
        unclip(pl);
        var pl2 = L.plots[1], p2 = pl2.p; p2.clear();
        var lg = losses.map(function (v) { return Math.log10(Math.max(v, 1e-8)); }), mx = Math.max(1.5, Math.min(7, Math.max.apply(null, lg)));
        p2.setDomain([0, Math.max(30, losses.length)], [-8, Math.ceil(mx)]); ax(pl2, c, { xl: "step", yl: "log10 loss" });
        clip(pl2); stroke(pl2, lg.map(function (v, i) { return [i, Math.min(v, mx + 1)]; }), c.b, 2); unclip(pl2);
        var lastL = losses[losses.length - 1];
        L.set("it", pos.length - 1); L.set("loss", lastL > 1e5 ? lastL.toExponential(1) : lastL.toFixed(lastL < 0.01 ? 5 : 3)); L.set("st", status);
      }
    });
  };

  // ============================================================ 9. K-MEANS
  LABS["kmeans"] = function (c) {
    var data, cent, asg, phase, iter, inertia, trail, conv, wc;
    function genData() {
      data = []; var ctr = [[0.35, 0.3], [1.1, 0.35], [0.7, 0.75]].map(function (q) { return [q[0] + (Math.random() - 0.5) * 0.2, q[1] + (Math.random() - 0.5) * 0.15]; });
      ctr.forEach(function (q) { for (var i = 0; i < 40; i++) data.push([clamp(q[0] + 0.11 * randn(), 0.03, 1.57), clamp(q[1] + 0.09 * randn(), 0.03, 0.97)]); });
    }
    function wcss() { var s = 0; data.forEach(function (q, i) { if (asg[i] >= 0) s += Math.pow(q[0] - cent[asg[i]][0], 2) + Math.pow(q[1] - cent[asg[i]][1], 2); }); return s; }
    function initC(L) {
      var k = L.v.k; cent = []; trail = [];
      for (var i = 0; i < k; i++) { var q = data[ri(data.length)]; cent.push([q[0], q[1]]); trail.push([[q[0], q[1]]]); }
      asg = data.map(function () { return -1; }); phase = 0; iter = 0; inertia = []; conv = false;
    }
    return build(c, {
      title: "Live - k-means: alternate 'assign to nearest centre' and 'move the centre'", rate: 1.5,
      canvases: [{ ratio: 0.6, min: 230, max: 360, margin: { l: 8, r: 8, t: 8, b: 8 } }, { ratio: 0.22, min: 110, max: 160 }],
      controls: [{ k: "k", label: "Number of clusters k", min: 2, max: 6, val: 3 }],
      buttons: [{ t: "Step", fn: function (L) { L.setPlaying(false); L.o.step(L); } },
                { t: "New data", fn: function (L) { genData(); L.reset(); } }],
      stats: [{ k: "it", label: "Iteration" }, { k: "ph", label: "Next move", small: true }, { k: "w", label: "Within-cluster SS" }],
      legend: [[function (c) { return c.a; }, "points coloured by nearest centre"], [function (c) { return c.ink; }, "centroids (diamonds) with trails"]],
      note: "Each iteration can only lower the within-cluster sum of squares, so it always converges, but only to a local optimum: press New data / Reset a few times and watch bad starts split a cluster.",
      init: function (L) { if (!data) genData(); initC(L); L.setPlaying(true); },
      step: function (L) {
        if (conv) { L.setPlaying(false); return; }
        if (phase === 0) {
          var ch = 0;
          data.forEach(function (q, i) { var b = 0, bd = 1e9; cent.forEach(function (m, j) { var d = Math.pow(q[0] - m[0], 2) + Math.pow(q[1] - m[1], 2); if (d < bd) { bd = d; b = j; } }); if (asg[i] !== b) ch++; asg[i] = b; });
          phase = 1; inertia.push(wcss()); wc = ch; if (ch === 0 && iter > 0) { conv = true; L.setPlaying(false); }
        } else {
          cent.forEach(function (m, j) { var sx = 0, sy = 0, n = 0; data.forEach(function (q, i) { if (asg[i] === j) { sx += q[0]; sy += q[1]; n++; } }); if (n) { m[0] = sx / n; m[1] = sy / n; } trail[j].push([m[0], m[1]]); });
          phase = 0; iter++; inertia.push(wcss());
        }
      },
      draw: function (L) {
        var c = L.c, pl = L.plots[0], p = pl.p, cols = [c.a, c.b, c.g, c.r, c.v, c.t];
        p.clear(); p.setDomain([0, 1.6], [0, 1]);
        pl.ctx.strokeStyle = c.border; pl.ctx.strokeRect(p.margin.l, p.margin.t, pl.W - p.margin.l - p.margin.r, pl.H - p.margin.t - p.margin.b);
        data.forEach(function (q, i) { dot(pl, p.px(q[0]), p.py(q[1]), 3.6, asg[i] < 0 ? c.muted : cols[asg[i]], 0.8); });
        cent.forEach(function (m, j) {
          stroke(pl, trail[j], cols[j], 2, 0.9, [4, 3]);
          var x = p.px(m[0]), y = p.py(m[1]), ctx = pl.ctx;
          ctx.beginPath(); ctx.moveTo(x, y - 10); ctx.lineTo(x + 8, y); ctx.lineTo(x, y + 10); ctx.lineTo(x - 8, y); ctx.closePath();
          ctx.fillStyle = cols[j]; ctx.fill(); ctx.lineWidth = 2.5; ctx.strokeStyle = c.ink; ctx.stroke();
        });
        var pl2 = L.plots[1], p2 = pl2.p; p2.clear();
        var mx = inertia.length ? Math.max.apply(null, inertia) : 1;
        p2.setDomain([0, Math.max(6, inertia.length)], [0, mx * 1.1]); ax(pl2, c, { xl: "half-steps (assign / move)", yl: "WCSS" });
        stroke(pl2, inertia.map(function (v, i) { return [i + 1, v]; }), c.b, 2.5);
        inertia.forEach(function (v, i) { dot(pl2, p2.px(i + 1), p2.py(v), 3, c.b); });
        L.set("it", iter); L.set("ph", conv ? "converged" : phase === 0 ? "assign points" : "move centres"); L.set("w", inertia.length ? fix(inertia[inertia.length - 1], 3) : "-");
      }
    });
  };

  // ========================================================== 10. BOOTSTRAP
  LABS["bootstrap"] = function (c) {
    var NS = 15, data, boot, bins, cur, B, lo, hi, stat0, ci;
    function mk() { data = []; for (var i = 0; i < NS; i++) data.push(+(2 + 5 * Math.exp(0.7 * randn())).toFixed(1)); }
    function S(a, kind) { return kind === "median" ? SL.median(a) : SL.mean(a); }
    return build(c, {
      title: "Live - bootstrap: resample your own data to see how much the statistic wobbles", rate: 15,
      canvases: [{ ratio: 0.3, min: 120, max: 190 }, { ratio: 0.42, min: 190, max: 300 }],
      controls: [{ k: "kind", label: "Statistic", sel: [["mean", "Mean"], ["median", "Median"]], val: "mean" },
                 { k: "spd", label: "Resamples per tick", min: 1, max: 100, val: 2, reset: false }],
      buttons: [{ t: "New sample", fn: function (L) { mk(); L.reset(); } }],
      stats: [{ k: "B", label: "Resamples" }, { k: "s0", label: "Sample statistic" }, { k: "se", label: "Bootstrap SE" }, { k: "ci", label: "95% interval", small: true }],
      legend: [[function (c) { return c.a; }, "original 15 values"], [function (c) { return c.b; }, "current resample (with replacement)"], [function (c) { return c.g; }, "95% percentile interval"]],
      note: "Each resample draws 15 values with replacement from the original 15 (some appear twice, some not at all); the spread of the recomputed statistic estimates its standard error with no formula needed.",
      init: function (L) {
        if (!data) mk();
        stat0 = S(data, L.v.kind); boot = []; B = 0; ci = null;
        var sd = SL.std(data, 1), half = 5 * sd / Math.sqrt(NS) * (L.v.kind === "median" ? 1.3 : 1);
        lo = Math.max(0, stat0 - half); hi = stat0 + half; bins = new Array(36).fill(0); cur = null;
      },
      step: function (L) {
        if (B >= 20000) { L.setPlaying(false); return; }
        for (var s = 0; s < L.v.spd; s++) {
          var r = []; for (var i = 0; i < NS; i++) r.push(ri(NS));
          cur = r; var v = S(r.map(function (k) { return data[k]; }), L.v.kind); boot.push(v); B++;
          var b = clamp(Math.floor((v - lo) / (hi - lo) * 36), 0, 35); bins[b]++;
        }
        var sorted = boot.slice().sort(function (a, b) { return a - b; });
        ci = [sorted[Math.floor(0.025 * (sorted.length - 1))], sorted[Math.ceil(0.975 * (sorted.length - 1))]];
      },
      draw: function (L) {
        var c = L.c, pl = L.plots[0], p = pl.p, dmax = Math.max.apply(null, data) * 1.08;
        p.clear(); p.setDomain([0, dmax], [0, 1]); ax(pl, c, { xl: "value", yt: [] });
        var cnt = {};
        data.forEach(function (v, i) { var k = v; cnt[k] = (cnt[k] || 0); dot(pl, p.px(v), p.py(0.18 + 0.14 * cnt[k]), 5, c.a); cnt[k]++; });
        if (cur) { var cc = {}; cur.forEach(function (k) { var v = data[k]; cc[k] = (cc[k] || 0) + 1; pl.ctx.strokeStyle = c.b; pl.ctx.lineWidth = 2; pl.ctx.beginPath(); pl.ctx.arc(p.px(v), p.py(0.62 + 0.13 * (cc[k] - 1)), 5.5, 0, 6.2832); pl.ctx.stroke(); }); }
        p.vline(stat0, c.a, true);
        T(pl.ctx, "original data", p.margin.l + 4, p.py(0.05) - 16, c.a, "left", 10.5); T(pl.ctx, "one resample", p.margin.l + 4, p.py(0.95), c.b, "left", 10.5);
        var pl2 = L.plots[1], p2 = pl2.p; p2.clear();
        var mx = Math.max(5, Math.max.apply(null, bins)); p2.setDomain([lo, hi], [0, mx * 1.1]); ax(pl2, c, { xl: "bootstrap value of the statistic", yl: "count" });
        var bw = (hi - lo) / 36;
        for (var i = 0; i < 36; i++) { if (!bins[i]) continue; var xa = p2.px(lo + i * bw), xb = p2.px(lo + (i + 1) * bw); pl2.ctx.globalAlpha = 0.75; pl2.ctx.fillStyle = c.b; pl2.ctx.fillRect(xa + 0.5, p2.py(bins[i]), xb - xa - 1, p2.py(0) - p2.py(bins[i])); pl2.ctx.globalAlpha = 1; }
        p2.vline(stat0, c.a, true);
        if (ci && B > 30) { p2.vline(ci[0], c.g, false); p2.vline(ci[1], c.g, false); }
        L.set("B", B); L.set("s0", fix(stat0, 2));
        L.set("se", B > 1 ? fix(SL.std(boot, 1), 3) : "-"); L.set("ci", ci && B > 30 ? "[" + fix(ci[0], 2) + ", " + fix(ci[1], 2) + "]" : "-");
      }
    });
  };

  // ======================================================== 11. CI COVERAGE
  LABS["ci-coverage"] = function (c) {
    var K = 100, ints, ok, total, hits, hold, batches;
    return build(c, {
      title: "Live - what '95% confidence' means: coverage across repeated experiments", rate: 40,
      canvases: [{ ratio: 0.8, min: 300, max: 440, margin: { l: 36, r: 10, t: 10, b: 30 } }],
      controls: [{ k: "conf", label: "Confidence level (%)", min: 50, max: 99, val: 90, fmt: function (v) { return v + "%"; } },
                 { k: "n", label: "Sample size n", min: 5, max: 100, val: 10 }],
      stats: [{ k: "bat", label: "This batch of 100" }, { k: "all", label: "All intervals so far" }, { k: "nom", label: "Nominal level" }],
      legend: [[function (c) { return c.g; }, "interval contains the true mean 0"], [function (c) { return c.r; }, "interval misses it"]],
      note: "The true mean (vertical line) is fixed; the intervals are the random part. About conf% of them catch it, and with small n the t-based intervals are visibly wider.",
      init: function (L) { ints = []; ok = 0; total = 0; hits = 0; hold = 0; batches = 0; },
      step: function (L) {
        if (total >= 30000) { L.setPlaying(false); return; }
        if (ints.length >= K) { if (++hold > 30) { ints = []; ok = 0; hold = 0; } return; }
        var n = L.v.n, xs = []; for (var i = 0; i < n; i++) xs.push(randn());
        var m = SL.mean(xs), s = SL.std(xs, 1), t = tQuant(L.v.conf / 100, n - 1), hw = t * s / Math.sqrt(n);
        var cov = Math.abs(m) <= hw; ints.push([m - hw, m + hw, cov]); total++; if (cov) { ok++; hits++; }
      },
      draw: function (L) {
        var c = L.c, pl = L.plots[0], p = pl.p;
        p.clear(); p.setDomain([-1.6, 1.6], [0, K]); ax(pl, c, { xl: "interval for the mean (true mean = 0)", yt: [] });
        p.vline(0, c.ink, false);
        var rh = (pl.H - p.margin.t - p.margin.b) / K;
        ints.forEach(function (q, i) {
          var y = p.py(i + 0.5); pl.ctx.strokeStyle = q[2] ? c.g : c.r; pl.ctx.lineWidth = Math.max(1.3, rh * 0.55); pl.ctx.globalAlpha = q[2] ? 0.7 : 1;
          pl.ctx.beginPath(); pl.ctx.moveTo(clamp(p.px(q[0]), p.margin.l, pl.W - p.margin.r), y); pl.ctx.lineTo(clamp(p.px(q[1]), p.margin.l, pl.W - p.margin.r), y); pl.ctx.stroke(); pl.ctx.globalAlpha = 1;
          dot(pl, clamp(p.px((q[0] + q[1]) / 2), p.margin.l, pl.W - p.margin.r), y, Math.max(1.4, rh * 0.45), c.ink, 0.8);
        });
        L.set("bat", ints.length ? ok + " / " + ints.length + " (" + pct(ok / ints.length) + ")" : "-");
        L.set("all", total ? pct(hits / total) + " of " + total : "-"); L.set("nom", L.v.conf + "%");
      }
    });
  };

  // ============================================================== 12. KELLY
  LABS["kelly"] = function (c) {
    var TT = 300, lw, tt, hold, fr;
    function kf(p, b) { return Math.max(0, (b * p - (1 - p)) / b); }
    function g(f, p, b) { return p * Math.log(1 + b * f) + (1 - p) * Math.log(1 - f); }
    return build(c, {
      title: "Live - Kelly criterion: bet size decides whether your bankroll compounds or crashes", rate: 20,
      canvases: [{ ratio: 0.5, min: 220, max: 340, margin: { l: 56, r: 12, t: 10, b: 30 } }, { ratio: 0.36, min: 170, max: 260 }],
      controls: [{ k: "p", label: "Win probability p", min: 0.5, max: 0.8, step: 0.01, val: 0.58, fmt: function (v) { return v.toFixed(2); } },
                 { k: "b", label: "Net odds b (win b per 1 staked)", min: 0.5, max: 3, step: 0.1, val: 1, fmt: function (v) { return v.toFixed(1); } },
                 { k: "spd", label: "Bets per tick", min: 1, max: 10, val: 2, reset: false }],
      stats: [{ k: "fs", label: "Kelly fraction f*" }, { k: "gr", label: "Growth at f*", small: true }, { k: "w", label: "Bankrolls now", small: true }],
      legend: [[function (c) { return c.a; }, "half Kelly"], [function (c) { return c.g; }, "full Kelly"], [function (c) { return c.r; }, "double Kelly"]],
      note: "Same coin flips for every strategy: full Kelly maximises long-run growth, half Kelly gives up little growth for far smoother paths, and double Kelly has zero expected growth despite a positive edge.",
      init: function (L) {
        var f0 = kf(L.v.p, L.v.b); fr = f0 > 0 ? [0.5 * f0, f0, Math.min(0.99, 2 * f0)] : [0.05, 0.1, 0.2];
        lw = [[0], [0], [0]]; tt = 0; hold = 0;
      },
      step: function (L) {
        if (tt >= TT) { if (++hold > 40) L.reset(); return; }
        for (var s = 0; s < L.v.spd && tt < TT; s++) {
          var win = Math.random() < L.v.p; tt++;
          for (var i = 0; i < 3; i++) { var w = win ? 1 + L.v.b * fr[i] : 1 - fr[i]; lw[i].push(lw[i][tt - 1] + Math.log10(w)); }
        }
      },
      draw: function (L) {
        var c = L.c, pl = L.plots[0], p = pl.p, cols = [c.a, c.g, c.r], mn = -0.5, mx = 0.5;
        lw.forEach(function (a) { a.forEach(function (v) { mn = Math.min(mn, v); mx = Math.max(mx, v); }); });
        mx = Math.min(mx, 400); mn = Math.max(mn, -12);
        p.clear(); p.setDomain([0, TT], [mn - 0.1, mx + 0.2]);
        var yt = []; for (var e = Math.ceil(mn); e <= Math.floor(mx); e += Math.max(1, Math.round((mx - mn) / 5))) yt.push([e, "10^" + e]);
        ax(pl, c, { xl: "number of bets", yl: "bankroll (log scale)", yt: yt });
        p.hline(0, c.muted, true, 1); clip(pl);
        lw.forEach(function (a, i) { stroke(pl, a.map(function (v, k) { return [k, v]; }), cols[i], 2.2); });
        unclip(pl);
        var pl2 = L.plots[1], p2 = pl2.p, fs = kf(L.v.p, L.v.b), fmax = Math.min(0.99, Math.max(0.3, 2.6 * (fs || 0.1)));
        var pts = [], gm = -1e9, gn = 1e9; for (var i = 0; i <= 120; i++) { var f = fmax * i / 120, gv = g(f, L.v.p, L.v.b); pts.push([f, gv]); gm = Math.max(gm, gv); gn = Math.min(gn, gv); }
        var lo2 = Math.max(gn, -0.08), hi2 = Math.max(gm * 1.25, 0.02);
        p2.clear(); p2.setDomain([0, fmax], [lo2, hi2]); ax(pl2, c, { xl: "fraction of bankroll bet each time", yl: "growth / bet" });
        p2.hline(0, c.muted, true, 1); clip(pl2); stroke(pl2, pts, c.ink, 2.5); unclip(pl2);
        if (fs > 0) p2.vline(fs, c.g, true);
        fr.forEach(function (f, i) { if (f < fmax) dot(pl2, p2.px(f), p2.py(clamp(g(f, L.v.p, L.v.b), lo2, hi2)), 6, cols[i]); });
        function fw(v) { return v > 4 ? "10^" + v.toFixed(1) : (Math.pow(10, v)).toFixed(2); }
        L.set("fs", fs > 0 ? pct(fs) : "no edge: 0%"); L.set("gr", fs > 0 ? (100 * g(fs, L.v.p, L.v.b)).toFixed(2) + "% per bet" : "0");
        L.set("w", lw.map(function (a) { return fw(a[a.length - 1]); }).join(" / "));
      }
    });
  };

  // ===================================================== 13. BROWNIAN PATHS
  LABS["brownian-paths"] = function (c) {
    var NSTEP = 250, paths, k, term, hold, qv;
    function batch(L) { paths = []; for (var i = 0; i < L.v.np; i++) paths.push([0]); k = 0; qv = 0; }
    return build(c, {
      title: "Live - Brownian motion: continuous noise with variance growing linearly in time", rate: 60,
      canvases: [{ ratio: 0.6, min: 250, max: 380, margin: { l: 40, r: 12, t: 10, b: 30 } }],
      controls: [{ k: "sig", label: "Volatility sigma", min: 0.2, max: 3, step: 0.1, val: 1, fmt: function (v) { return v.toFixed(1); } },
                 { k: "np", label: "Paths per batch", min: 5, max: 60, val: 25 }],
      stats: [{ k: "tv", label: "Terminal std (theory)", small: true }, { k: "qv", label: "Quadratic variation (sigma^2 T)", small: true }, { k: "in", label: "Ends within +/-1 sd" }],
      legend: [[function (c) { return c.a; }, "paths of W(t)"], [function (c) { return c.r; }, "+/- sigma sqrt(t) envelope"], [function (c) { return c.g; }, "N(0, sigma^2 T) curve on the right"]],
      note: "Paths are rough but continuous; the envelope widens like sqrt(t), the end-points (right panel, all batches) pile into a normal curve, and the sum of squared increments (quadratic variation) is deterministic: sigma^2 T.",
      init: function (L) { term = []; hold = 0; batch(L); },
      step: function (L) {
        if (term.length > 1500) { L.setPlaying(false); return; }
        if (k >= NSTEP) {
          if (++hold > 40) { hold = 0; paths.forEach(function (pa) { term.push(pa[pa.length - 1]); }); batch(L); }
          return;
        }
        var dt = 1 / NSTEP; for (var s = 0; s < 3 && k < NSTEP; s++) { k++; var inc = 0; paths.forEach(function (pa) { var d = L.v.sig * Math.sqrt(dt) * randn(); pa.push(pa[pa.length - 1] + d); inc += d * d; }); qv += inc / paths.length; }
      },
      draw: function (L) {
        var c = L.c, pl = L.plots[0], p = pl.p, sg = L.v.sig, W = pl.W, H = pl.H, ym = 3.3 * sg, split = W * 0.72;
        p.margin = { l: 40, r: W - split, t: 10, b: 30 };
        p.clear(); p.setDomain([0, 1], [-ym, ym]); ax(pl, c, { xl: "time t (0 to 1)", yl: "W(t)" });
        clip(pl);
        var up = [], dn = [], u2 = [], d2 = [];
        for (var i = 0; i <= 60; i++) { var t = i / 60, s = sg * Math.sqrt(t); up.push([t, s]); dn.push([t, -s]); u2.push([t, 2 * s]); d2.push([t, -2 * s]); }
        fillPoly(pl, up.concat(dn.slice().reverse()), c.r, 0.13); stroke(pl, up, c.r, 1.6); stroke(pl, dn, c.r, 1.6);
        stroke(pl, u2, c.r, 1, 0.6, [4, 4]); stroke(pl, d2, c.r, 1, 0.6, [4, 4]);
        paths.forEach(function (pa) { stroke(pl, pa.map(function (v, i) { return [i / NSTEP, v]; }), c.a, 1.1, 0.5); });
        unclip(pl);
        // histogram of terminals on the right
        var all = term.concat(k >= NSTEP ? paths.map(function (pa) { return pa[pa.length - 1]; }) : []);
        var x = pl.ctx, hx0 = split + 8, hw = W - hx0 - 4, nb = 24, bw = 2 * ym / nb, cn = new Array(nb).fill(0);
        all.forEach(function (v) { var b = Math.floor((v + ym) / bw); if (b >= 0 && b < nb) cn[b]++; });
        var dmax = Math.max(0.5 / sg, Math.max.apply(null, cn) / Math.max(1, all.length) / bw);
        x.save(); x.globalAlpha = 0.6; x.fillStyle = c.a;
        for (var j = 0; j < nb; j++) { var ww = cn[j] / Math.max(1, all.length) / bw / (dmax * 1.1) * hw; x.fillRect(hx0, p.py(-ym + (j + 1) * bw) + 0.5, ww, p.py(-ym + j * bw) - p.py(-ym + (j + 1) * bw) - 1); }
        x.restore();
        x.strokeStyle = c.g; x.lineWidth = 2; x.beginPath();
        for (var q = 0; q <= 60; q++) { var yv = -ym + 2 * ym * q / 60, d = SL.normalPDF(yv, 0, sg) / (dmax * 1.1) * hw; q ? x.lineTo(hx0 + d, p.py(yv)) : x.moveTo(hx0 + d, p.py(yv)); }
        x.stroke();
        T(x, "end values", hx0, pl.H - 6, c.soft, "left", 10.5);
        var inside = all.filter(function (v) { return Math.abs(v) <= sg; }).length;
        L.set("tv", all.length > 2 ? fix(SL.std(all, 1), 2) + " (" + fix(sg, 2) + ")" : "- (" + fix(sg, 2) + ")");
        L.set("qv", fix(qv, 2) + " (" + fix(sg * sg * k / NSTEP, 2) + ")");
        L.set("in", all.length ? pct(inside / all.length) + " (68.3%)" : "-");
      }
    });
  };

  // ======================================================== 14. MARKOV CHAIN
  LABS["markov-chain"] = function (c) {
    var s, from, to, tHop, counts, n, P;
    var NAMES = ["A", "B", "C"];
    function matrix(L) {
      var v = L.v; P = [];
      for (var i = 0; i < 3; i++) { var st = v["s" + i], a = v["a" + i], row = [0, 0, 0]; row[i] = st; row[(i + 1) % 3] = (1 - st) * a; row[(i + 2) % 3] = (1 - st) * (1 - a); P.push(row); }
    }
    function stationary() { var pi = [1 / 3, 1 / 3, 1 / 3]; for (var k = 0; k < 600; k++) { var nx = [0, 0, 0]; for (var i = 0; i < 3; i++) for (var j = 0; j < 3; j++) nx[j] += pi[i] * P[i][j]; pi = nx; } return pi; }
    function hop() {
      var u = Math.random(), j = 0, acc = P[s][0]; while (u > acc && j < 2) { j++; acc += P[s][j]; }
      from = s; to = j; s = j; counts[s]++; n++; tHop = performance.now();
    }
    var ctl = [];
    for (var i = 0; i < 3; i++) {
      ctl.push({ k: "s" + i, label: "State " + NAMES[i] + ": P(stay)", min: 0.05, max: 0.95, step: 0.05, val: [0.7, 0.5, 0.6][i], fmt: function (v) { return v.toFixed(2); } });
      ctl.push({ k: "a" + i, label: NAMES[i] + ": share of leaving that goes to " + NAMES[(i + 1) % 3], min: 0, max: 1, step: 0.05, val: [0.7, 0.3, 0.5][i], fmt: function (v) { return v.toFixed(2); } });
    }
    ctl.push({ k: "spd", label: "Hops per tick", min: 1, max: 60, val: 1, reset: false });
    return build(c, {
      title: "Live - a token hopping on a 3-state Markov chain", rate: 4, continuous: true,
      canvases: [{ ratio: 0.55, min: 230, max: 340, margin: { l: 4, r: 4, t: 4, b: 4 } }, { ratio: 0.3, min: 150, max: 220, margin: { l: 36, r: 10, t: 14, b: 28 } }],
      controls: ctl,
      stats: [{ k: "r0", label: "Row A -> A, B, C", small: true }, { k: "r1", label: "Row B -> A, B, C", small: true }, { k: "r2", label: "Row C -> A, B, C", small: true }, { k: "n", label: "Hops" }, { k: "tv", label: "Distance to stationary" }],
      legend: [[function (c) { return c.a; }, "empirical visit fraction"], [function (c) { return c.b; }, "stationary distribution pi (pi P = pi)"]],
      note: "The visit fractions drift to the stationary distribution, which depends only on the matrix and not on where the token started; make a state sticky (high P(stay)) and it soaks up more time.",
      init: function (L) { matrix(L); s = 0; from = 0; to = 0; tHop = -1e9; counts = [1, 0, 0]; n = 0; },
      onParam: function (L) { matrix(L); counts = [1, 0, 0]; n = 0; },
      step: function (L) { matrix(L); for (var k = 0; k < L.v.spd; k++) hop(); },
      draw: function (L) {
        matrix(L);
        var c = L.c, pl = L.plots[0], x = pl.ctx, W = pl.W, H = pl.H, cols = [c.a, c.g, c.r];
        x.clearRect(0, 0, W, H);
        var R = Math.min(34, W / 9), pos = [[W * 0.5, H * 0.18], [W * 0.18, H * 0.78], [W * 0.82, H * 0.78]];
        for (var i = 0; i < 3; i++) for (var j = 0; j < 3; j++) {
          if (i === j) continue;
          var a = pos[i], b = pos[j], dx = b[0] - a[0], dy = b[1] - a[1], len = Math.sqrt(dx * dx + dy * dy), nx = -dy / len, ny = dx / len, off = 11;
          var ax_ = a[0] + nx * off + dx / len * R, ay_ = a[1] + ny * off + dy / len * R, bx = b[0] + nx * off - dx / len * R, by = b[1] + ny * off - dy / len * R;
          x.strokeStyle = c.soft; x.fillStyle = c.soft; x.globalAlpha = 0.25 + 0.7 * P[i][j]; x.lineWidth = 1 + 4 * P[i][j];
          x.beginPath(); x.moveTo(ax_, ay_); x.lineTo(bx, by); x.stroke();
          var ang = Math.atan2(by - ay_, bx - ax_); x.beginPath(); x.moveTo(bx, by); x.lineTo(bx - 9 * Math.cos(ang - 0.4), by - 9 * Math.sin(ang - 0.4)); x.lineTo(bx - 9 * Math.cos(ang + 0.4), by - 9 * Math.sin(ang + 0.4)); x.closePath(); x.fill(); x.globalAlpha = 1;
          T(x, P[i][j].toFixed(2), (ax_ + bx) / 2 + nx * 10, (ay_ + by) / 2 + ny * 10 + 3, c.ink, "center", 11, "600");
        }
        for (var q = 0; q < 3; q++) {
          x.beginPath(); x.arc(pos[q][0], pos[q][1], R, 0, 6.2832); x.fillStyle = cols[q]; x.globalAlpha = 0.25; x.fill(); x.globalAlpha = 1; x.lineWidth = 2.5; x.strokeStyle = cols[q]; x.stroke();
          T(x, NAMES[q], pos[q][0], pos[q][1] + 6, c.ink, "center", 18, "700");
          T(x, "stay " + P[q][q].toFixed(2), pos[q][0], pos[q][1] + R + 14, c.soft, "center", 11);
        }
        var f = Math.min(1, (performance.now() - tHop) / 220); if (L.v.spd > 3) f = 1;
        var fx = pos[from][0] + (pos[to][0] - pos[from][0]) * f, fy = pos[from][1] + (pos[to][1] - pos[from][1]) * f;
        x.beginPath(); x.arc(fx, fy, 9, 0, 6.2832); x.fillStyle = c.b; x.fill(); x.lineWidth = 2.5; x.strokeStyle = c.ink; x.stroke();
        var pl2 = L.plots[1], p2 = pl2.p, pi = stationary(); p2.clear(); p2.setDomain([0, 3], [0, 1]);
        ax(pl2, c, { yl: "fraction of time", xt: [[0.5, "A"], [1.5, "B"], [2.5, "C"]] });
        var tv = 0;
        for (var k = 0; k < 3; k++) {
          var e = counts[k] / Math.max(1, n + 1); tv += Math.abs(e - pi[k]) / 2;
          pl2.ctx.fillStyle = c.a; pl2.ctx.globalAlpha = 0.85; pl2.ctx.fillRect(p2.px(k + 0.12), p2.py(e), p2.px(0.38) - p2.px(0), p2.py(0) - p2.py(e)); pl2.ctx.globalAlpha = 1;
          pl2.ctx.fillStyle = c.b; pl2.ctx.fillRect(p2.px(k + 0.5), p2.py(pi[k]), p2.px(0.38) - p2.px(0), p2.py(0) - p2.py(pi[k]));
          T(pl2.ctx, e.toFixed(2), p2.px(k + 0.31), p2.py(e) - 4, c.soft, "center", 10); T(pl2.ctx, pi[k].toFixed(2), p2.px(k + 0.69), p2.py(pi[k]) - 4, c.soft, "center", 10);
        }
        for (var r = 0; r < 3; r++) L.set("r" + r, P[r].map(function (v) { return v.toFixed(2); }).join("  "));
        L.set("n", n); L.set("tv", n ? fix(tv, 3) : "-");
      }
    });
  };

  // ========================================================== 15. BETA-BAYES
  LABS["beta-bayes"] = function (c) {
    var hh, tt, mean, lo, hi, flips;
    function ci(a, b) {
      var G = 400, cum = 0, l = 0, u = 1, dx = 1 / G, gotL = false;
      for (var i = 0; i < G; i++) { var x = (i + 0.5) * dx; cum += betaPDF(x, a, b) * dx; if (!gotL && cum >= 0.025) { l = x; gotL = true; } if (cum >= 0.975) { u = x; break; } }
      return [l, u];
    }
    return build(c, {
      title: "Live - Bayesian updating: the Beta posterior sharpens as coin flips stream in", rate: 6,
      canvases: [{ ratio: 0.45, min: 200, max: 300 }, { ratio: 0.3, min: 150, max: 220 }],
      controls: [{ k: "p", label: "True P(heads) (hidden from the model)", min: 0.05, max: 0.95, step: 0.05, val: 0.7, fmt: function (v) { return v.toFixed(2); } },
                 { k: "k", label: "Prior strength: Beta(k, k)", min: 1, max: 20, val: 1 },
                 { k: "spd", label: "Flips per tick", min: 1, max: 10, val: 1, reset: false }],
      stats: [{ k: "ht", label: "Heads / tails" }, { k: "pm", label: "Posterior mean" }, { k: "cr", label: "95% credible interval", small: true }, { k: "mle", label: "Raw frequency (MLE)" }],
      legend: [[function (c) { return c.muted; }, "prior"], [function (c) { return c.a; }, "posterior"], [function (c) { return c.r; }, "true p"]],
      note: "Start from a flat prior and every flip just adds 1 to a or b; the posterior narrows around the truth, and a strong (large k) prior wrongly pulls the early estimates toward 0.5.",
      init: function (L) { hh = 0; tt = 0; flips = 0; mean = [L.v.k / (2 * L.v.k)]; var q = ci(L.v.k, L.v.k); lo = [q[0]]; hi = [q[1]]; },
      step: function (L) {
        if (flips >= 400) { L.setPlaying(false); return; }
        for (var s = 0; s < L.v.spd && flips < 400; s++) {
          if (Math.random() < L.v.p) hh++; else tt++; flips++;
          var a = L.v.k + hh, b = L.v.k + tt, q = ci(a, b); mean.push(a / (a + b)); lo.push(q[0]); hi.push(q[1]);
        }
      },
      draw: function (L) {
        var c = L.c, pl = L.plots[0], p = pl.p, k = L.v.k, a = k + hh, b = k + tt, pts = [], pr = [], mx = 1.2;
        for (var i = 1; i < 200; i++) { var x = i / 200, d = betaPDF(x, a, b), e = betaPDF(x, k, k); pts.push([x, d]); pr.push([x, e]); mx = Math.max(mx, d, e); }
        p.clear(); p.setDomain([0, 1], [0, mx * 1.1]); ax(pl, c, { xl: "coin bias theta = P(heads)", yl: "density" });
        stroke(pl, pr, c.muted, 2, 1, [5, 4]);
        fillPoly(pl, [[0.005, 0]].concat(pts, [[0.995, 0]]), c.a, 0.3); stroke(pl, pts, c.a, 2.5);
        p.vline(L.v.p, c.r, true);
        var pl2 = L.plots[1], p2 = pl2.p; p2.clear(); p2.setDomain([0, Math.max(20, flips)], [0, 1]); ax(pl2, c, { xl: "flips seen", yl: "estimate" });
        var up = lo.map(function (v, i) { return [i, hi[i]]; }), dn = lo.map(function (v, i) { return [i, v]; });
        fillPoly(pl2, up.concat(dn.slice().reverse()), c.a, 0.22);
        p2.hline(L.v.p, c.r, true, 1.5); stroke(pl2, mean.map(function (v, i) { return [i, v]; }), c.a, 2.2);
        var q = ci(a, b);
        L.set("ht", hh + " / " + tt); L.set("pm", fix(a / (a + b), 3)); L.set("cr", "[" + fix(q[0], 2) + ", " + fix(q[1], 2) + "]"); L.set("mle", flips ? fix(hh / flips, 3) : "-");
      }
    });
  };

  // ===================================================== 16. P-VALUE & POWER
  LABS["pvalue-power"] = function (c) {
    var BW = 0.25, bins, ns, rej, last;
    return build(c, {
      title: "Live - type I error, type II error and power of a two-sided z-test", rate: 20,
      canvases: [{ ratio: 0.52, min: 240, max: 360, margin: { l: 36, r: 10, t: 10, b: 28 } }],
      controls: [{ k: "d", label: "True effect size d (in SDs)", min: 0, max: 1.5, step: 0.05, val: 0.5, fmt: function (v) { return v.toFixed(2); } },
                 { k: "n", label: "Sample size n", min: 2, max: 200, val: 30 },
                 { k: "al", label: "Significance level alpha", min: 0.01, max: 0.2, step: 0.01, val: 0.05, fmt: function (v) { return v.toFixed(2); } },
                 { k: "w", label: "Truth to simulate", sel: [["h1", "H1 is true (real effect)"], ["h0", "H0 is true (no effect)"]], val: "h1" },
                 { k: "spd", label: "Studies per tick", min: 1, max: 20, val: 1, reset: false }],
      stats: [{ k: "pw", label: "Power (theory)" }, { k: "beta", label: "Type II error beta" }, { k: "emp", label: "Simulated reject rate" }, { k: "ns", label: "Studies run" }],
      legend: [[function (c) { return c.a; }, "H0 distribution of z"], [function (c) { return c.b; }, "H1 distribution of z"], [function (c) { return c.r; }, "type I error (alpha)"], [function (c) { return c.g; }, "power"]],
      note: "Falling dots are simulated studies: under H0 about alpha of them wrongly cross the red lines, under H1 the share crossing equals the power, which rises with the effect size, n and alpha.",
      init: function (L) { bins = {}; ns = 0; rej = 0; last = null; },
      step: function (L) {
        if (ns >= 4000) { L.setPlaying(false); return; }
        var delta = L.v.d * Math.sqrt(L.v.n), zc = SL.tCriticalApprox(1 - L.v.al, 1e9);
        for (var s = 0; s < L.v.spd; s++) {
          var z = randn() + (L.v.w === "h1" ? delta : 0), r = Math.abs(z) > zc, b = Math.floor(z / BW);
          ns++; if (r) rej++; var key = b; bins[key] = bins[key] || [0, 0]; bins[key][r ? 1 : 0]++; last = z;
        }
      },
      draw: function (L) {
        var c = L.c, pl = L.plots[0], p = pl.p, x = pl.ctx, delta = L.v.d * Math.sqrt(L.v.n), zc = SL.tCriticalApprox(1 - L.v.al, 1e9);
        var lo = Math.min(-4, delta - 4), hi = Math.max(4, delta + 4);
        p.clear(); p.setDomain([lo, hi], [-0.1, 0.44]);
        ax(pl, c, { xl: "test statistic z", yl: "density", yt: [[0, "0"], [0.2, "0.2"], [0.4, "0.4"]] });
        function curve(mu, f) { var pts = []; for (var i = 0; i <= 160; i++) { var z = lo + (hi - lo) * i / 160; if (f(z)) pts.push([z, SL.normalPDF(z, mu, 1)]); } return pts; }
        function region(mu, f, col, a) {
          var pts = []; for (var i = 0; i <= 200; i++) { var z = lo + (hi - lo) * i / 200; if (f(z)) pts.push([z, SL.normalPDF(z, mu, 1)]); }
          if (pts.length < 2) return; var runs = [[pts[0]]]; for (var j = 1; j < pts.length; j++) { if (pts[j][0] - pts[j - 1][0] > (hi - lo) / 150) runs.push([]); runs[runs.length - 1].push(pts[j]); }
          runs.forEach(function (r) { if (r.length > 1) fillPoly(pl, [[r[0][0], 0]].concat(r, [[r[r.length - 1][0], 0]]), col, a); });
        }
        if (delta > 0.01) { region(delta, function (z) { return Math.abs(z) > zc; }, c.g, 0.45); region(delta, function (z) { return Math.abs(z) <= zc; }, c.b, 0.25); }
        region(0, function (z) { return Math.abs(z) > zc; }, c.r, 0.7);
        stroke(pl, curve(0, function () { return true; }), c.a, 2.5);
        if (delta > 0.01) stroke(pl, curve(delta, function () { return true; }), c.b, 2.5);
        x.save(); x.strokeStyle = c.ink; x.lineWidth = 1.5; x.setLineDash([5, 4]);
        [-zc, zc].forEach(function (z) { x.beginPath(); x.moveTo(p.px(z), p.py(0)); x.lineTo(p.px(z), p.py(0.42)); x.stroke(); }); x.restore();
        // stacked dots
        var base = p.py(0) + 6, maxRows = Math.max(1, Math.floor((p.py(-0.1) - base) / 7));
        Object.keys(bins).forEach(function (k) {
          var cx = p.px((+k + 0.5) * BW), b = bins[k], rr = 0, y;
          for (var t = 0; t < 2; t++) for (var m = 0; m < b[t] && rr < maxRows; m++, rr++) dot(pl, cx, base + 3 + rr * 7, 3.1, t ? (L.v.w === "h0" ? c.r : c.g) : c.muted, 0.9);
        });
        if (last != null) { dot(pl, p.px(last), p.py(0.43), 5, Math.abs(last) > zc ? c.r : c.muted); }
        var Pw = SL.normalCDF(-zc, delta, 1) + (1 - SL.normalCDF(zc, delta, 1));
        L.set("pw", pct(Pw)); L.set("beta", pct(1 - Pw)); L.set("emp", ns ? pct(rej / ns) + " (" + (L.v.w === "h0" ? "false positives" : "power") + ")" : "-"); L.set("ns", ns);
      }
    });
  };

  // ------------------------------------------------------------- bootstrap
  function init() {
    watchTheme();
    document.querySelectorAll("div.lab[data-lab]").forEach(function (el) {
      var name = el.getAttribute("data-lab"), fn = LABS[name];
      if (!fn) { el.textContent = "Unknown lab: " + name; return; }
      try { fn(el); } catch (e) { if (window.console) console.error("lab " + name, e); el.textContent = "This lab failed to load."; }
    });
    requestAnimationFrame(tick);
  }
  window.StatsLabs = LABS;
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init); else init();
})();
