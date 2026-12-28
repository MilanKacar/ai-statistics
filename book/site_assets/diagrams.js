// Interactive architecture diagrams: tap/hover a block for details; "Walk through" animates the data flow layer by layer.
(function () {
  function typeset(el) { if (window.MathJax && MathJax.typesetPromise) MathJax.typesetPromise([el]); }
  document.querySelectorAll("figure.arch").forEach(function (fig) {
    var data = JSON.parse(fig.querySelector("script.archdata").textContent);
    var byId = {}; data.forEach(function (d, i) { d.i = i; byId[d.id] = d; });
    var panel = fig.querySelector(".archpanel"), stepEl = fig.querySelector(".archstep");
    var layers = Array.prototype.slice.call(fig.querySelectorAll("g.layer"));
    var order = data.map(function (d) { return d.id; });
    var cur = -1, timer = null;

    function show(id) {
      var d = byId[id]; if (!d) return;
      layers.forEach(function (g) { g.classList.toggle("active", g.getAttribute("data-layer") === id); });
      cur = order.indexOf(id);
      var h = '<div class="archtitle"><span class="archnum">' + (cur + 1) + '</span>' + d.title + '</div>';
      if (d.shape) h += '<div class="archrow"><b>Shapes</b>' + d.shape + '</div>';
      if (d.does) h += '<div class="archrow"><b>What happens</b>' + d.does + '</div>';
      if (d.math) h += '<div class="archrow archmath"><b>Formula</b>' + d.math + '</div>';
      if (d.connects) h += '<div class="archrow"><b>Connections</b>' + d.connects + '</div>';
      if (d.why) h += '<div class="archrow"><b>Why it is there</b>' + d.why + '</div>';
      panel.innerHTML = h; typeset(panel);
      stepEl.textContent = "Layer " + (cur + 1) + " of " + order.length;
    }
    function stop() { if (timer) { clearInterval(timer); timer = null; } var b = fig.querySelector('[data-act="play"]'); if (b) b.textContent = "\u25B6 Walk through"; }
    function step(dir) { var n = cur + dir; if (n < 0) n = 0; if (n >= order.length) { n = order.length - 1; stop(); } show(order[n]); }
    layers.forEach(function (g) {
      g.addEventListener("click", function () { stop(); show(g.getAttribute("data-layer")); });
      g.setAttribute("tabindex", "0");
      g.addEventListener("keydown", function (e) { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); stop(); show(g.getAttribute("data-layer")); } });
    });
    fig.querySelectorAll("button[data-act]").forEach(function (b) {
      b.addEventListener("click", function () {
        var a = b.getAttribute("data-act");
        if (a === "prev") { stop(); step(-1); }
        else if (a === "next") { stop(); step(1); }
        else if (a === "play") {
          if (timer) { stop(); return; }
          if (cur >= order.length - 1) cur = -1;
          b.textContent = "\u275A\u275A Pause"; step(1);
          timer = setInterval(function () { step(1); }, 3200);
        }
      });
    });
  });
})();
