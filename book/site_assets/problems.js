// Probability problem bank: search, filter, progressive hints, solutions, progress tracking.
(function () {
  var root = document.getElementById("pbank");
  if (!root) return;
  var P = JSON.parse(document.getElementById("pbdata").textContent);
  var TOPICS = JSON.parse(document.getElementById("pbtopics").textContent);
  var KEY = "pbank:solved";
  var solved = {}; try { solved = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) {}
  var f = { text: "", topic: "", level: "", style: "", status: "" };
  var PAGE = 25, shown = PAGE;

  var styles = Array.from(new Set(P.map(function (p) { return p.style; }))).sort();
  function opt(v, l) { return '<option value="' + v + '">' + l + '</option>'; }
  root.innerHTML =
    '<div class="pbbar"><input id="pbText" type="search" placeholder="Search problems (e.g. dice, Kelly, martingale, Bayes)...">' +
    '<select id="pbTopic">' + opt("", "All topics") + TOPICS.map(function (t) { return opt(t, t); }).join("") + '</select>' +
    '<select id="pbLevel">' + opt("", "Any level") + [1, 2, 3, 4, 5].map(function (l) { return opt(l, "Level " + l + " " + ["", "warm-up", "easy", "medium", "hard", "very hard"][l]); }).join("") + '</select>' +
    '<select id="pbStyle">' + opt("", "All styles") + styles.map(function (t) { return opt(t, t); }).join("") + '</select>' +
    '<select id="pbStatus">' + opt("", "All") + opt("todo", "Unsolved") + opt("done", "Solved") + '</select>' +
    '<button class="labbtn secondary" id="pbRandom">Random problem</button></div>' +
    '<div class="pbstat" id="pbStat"></div><div id="pbList"></div><div class="labrow"><button class="labbtn" id="pbMore">Show more</button></div>';

  function typeset(el) { if (window.MathJax && MathJax.typesetPromise) MathJax.typesetPromise([el]); }
  function filtered() {
    var t = f.text.toLowerCase();
    return P.filter(function (p) {
      if (f.topic && p.topic !== f.topic) return false;
      if (f.level && p.level !== +f.level) return false;
      if (f.style && p.style !== f.style) return false;
      if (f.status === "done" && !solved[p.id]) return false;
      if (f.status === "todo" && solved[p.id]) return false;
      if (t && (p.title + " " + p.topic + " " + p.style + " " + p.q).toLowerCase().indexOf(t) < 0) return false;
      return true;
    });
  }
  function card(p) {
    var h = '<div class="pbcard' + (solved[p.id] ? ' solved' : '') + '" id="' + p.id + '">' +
      '<div class="pbhead"><span class="pbid">' + p.id.replace(/^\d+_/, "") + '</span><b>' + p.title + '</b>' +
      '<span class="pbtag lvl' + p.level + '">Level ' + p.level + '</span><span class="pbtag">' + p.topic + '</span><span class="pbtag alt">' + p.style + '</span></div>' +
      '<div class="pbq">' + p.q + '</div>' +
      '<div class="pbhints"></div>' +
      '<div class="labrow"><button class="labbtn secondary pbHint" data-n="0">Show hint 1 of ' + p.hints.length + '</button>' +
      '<button class="labbtn secondary pbAns">Reveal answer</button>' +
      '<label class="labcheck"><input type="checkbox" class="pbDone"' + (solved[p.id] ? ' checked' : '') + '> solved</label></div>' +
      '<div class="pbsol" hidden><div class="pbfinal"><b>Answer:</b> ' + p.answer + '</div><div class="pbfull"><b>Solution.</b> ' + p.solution + '</div></div></div>';
    return h;
  }
  function render() {
    var L = filtered(), list = document.getElementById("pbList");
    var nd = P.filter(function (p) { return solved[p.id]; }).length;
    document.getElementById("pbStat").innerHTML = '<b>' + L.length + '</b> problems match &middot; you have solved <b>' + nd + '</b> of ' + P.length;
    list.innerHTML = L.slice(0, shown).map(card).join("");
    document.getElementById("pbMore").style.display = L.length > shown ? "" : "none";
    typeset(list);
  }
  function bind(id, ev, fn) { document.getElementById(id).addEventListener(ev, fn); }
  function reset() { shown = PAGE; render(); }
  bind("pbText", "input", function (e) { f.text = e.target.value; reset(); });
  bind("pbTopic", "change", function (e) { f.topic = e.target.value; reset(); });
  bind("pbLevel", "change", function (e) { f.level = e.target.value; reset(); });
  bind("pbStyle", "change", function (e) { f.style = e.target.value; reset(); });
  bind("pbStatus", "change", function (e) { f.status = e.target.value; reset(); });
  bind("pbMore", "click", function () { shown += PAGE; render(); });
  bind("pbRandom", "click", function () {
    var L = filtered().filter(function (p) { return !solved[p.id]; }); if (!L.length) L = filtered(); if (!L.length) return;
    var p = L[Math.floor(Math.random() * L.length)];
    document.getElementById("pbList").innerHTML = card(p); typeset(document.getElementById("pbList"));
    document.getElementById("pbMore").style.display = "none";
  });
  root.addEventListener("click", function (e) {
    var c = e.target.closest(".pbcard"); if (!c) return;
    var p = P.filter(function (x) { return x.id === c.id; })[0];
    if (e.target.classList.contains("pbHint")) {
      var n = +e.target.getAttribute("data-n");
      var d = document.createElement("div"); d.className = "pbhint"; d.innerHTML = "<b>Hint " + (n + 1) + ":</b> " + p.hints[n];
      c.querySelector(".pbhints").appendChild(d); typeset(d);
      n++; e.target.setAttribute("data-n", n);
      if (n >= p.hints.length) e.target.style.display = "none"; else e.target.textContent = "Show hint " + (n + 1) + " of " + p.hints.length;
    } else if (e.target.classList.contains("pbAns")) {
      var s = c.querySelector(".pbsol"); s.hidden = !s.hidden; e.target.textContent = s.hidden ? "Reveal answer" : "Hide answer"; if (!s.hidden) typeset(s);
    } else if (e.target.classList.contains("pbDone")) {
      if (e.target.checked) solved[p.id] = 1; else delete solved[p.id];
      try { localStorage.setItem(KEY, JSON.stringify(solved)); } catch (x) {}
      c.classList.toggle("solved", !!solved[p.id]);
      document.getElementById("pbStat").innerHTML = document.getElementById("pbStat").innerHTML.replace(/solved <b>\d+<\/b>/, "solved <b>" + Object.keys(solved).length + "</b>");
    }
  });
  render();
})();
