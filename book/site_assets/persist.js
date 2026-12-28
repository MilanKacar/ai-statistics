// Local memory for the book: granular storage consent, theme, reading progress,
// "where I left off", and the progress page.
// Everything stays in this browser (localStorage). Nothing is sent anywhere.
// A category the reader has not allowed is kept in memory for this visit only.
(function () {
  "use strict";
  var CONSENT_KEY = "sa_consent";
  var CATS = ["prefs", "progress", "quiz", "notes", "analytics"];
  var GA_ID = "G-1FBB6CV6WE";
  var mem = {};
  var ls = null;
  try { ls = window.localStorage; ls.getItem("x"); } catch (e) { ls = null; }

  // ------------------------------------------------------------ consent state
  function readConsent() {
    var raw = null;
    try { raw = ls ? ls.getItem(CONSENT_KEY) : null; } catch (e) {}
    if (raw === null) return null;
    if (raw === "yes") return { prefs: true, progress: true, quiz: true, notes: true, analytics: false };
    if (raw === "no") return { prefs: false, progress: false, quiz: false, notes: false, analytics: false };
    try {
      var o = JSON.parse(raw), r = {};
      CATS.forEach(function (c) { r[c] = !!o[c]; });
      return r;
    } catch (e) { return null; }
  }
  var consent = readConsent();

  function cat(k) {
    if (k === "sa_theme") return "prefs";
    if (k.indexOf("sa_notes::") === 0) return "notes";
    if (k.indexOf("quiz:") === 0 || k.indexOf("quizans:") === 0 || k.indexOf("pbank:") === 0) return "quiz";
    if (k.indexOf("sa_") === 0) return "progress";
    return "prefs";
  }
  function ours(k) { return k !== CONSENT_KEY && (k.indexOf("sa_") === 0 || k.indexOf("quiz:") === 0 || k.indexOf("quizans:") === 0 || k.indexOf("pbank:") === 0); }
  function ok(k) { return !!(consent && ls && consent[cat(k)]); }

  var Store = {
    get: function (k) {
      if (ok(k)) { try { var v = ls.getItem(k); if (v !== null) return v; } catch (e) {} }
      return Object.prototype.hasOwnProperty.call(mem, k) ? mem[k] : null;
    },
    set: function (k, v) {
      v = String(v);
      if (ok(k)) { try { ls.setItem(k, v); delete mem[k]; return; } catch (e) {} }
      mem[k] = v;
    },
    remove: function (k) {
      delete mem[k];
      if (ok(k)) { try { ls.removeItem(k); } catch (e) {} }
    },
    keys: function () {
      var out = Object.keys(mem);
      if (ls && consent) { try { for (var i = 0; i < ls.length; i++) { var k = ls.key(i); if (k && ours(k) && consent[cat(k)] && out.indexOf(k) < 0) out.push(k); } } catch (e) {} }
      return out;
    },
    allowed: function (c) { return !!(consent && consent[c]); },
    state: function () { return consent; }
  };
  window.SAStore = Store;

  // ------------------------------------------------------------ helpers
  function $(s, r) { return (r || document).querySelector(s); }
  function el(tag, cls, html) { var e = document.createElement(tag); if (cls) e.className = cls; if (html != null) e.innerHTML = html; return e; }
  function esc(s) { var d = document.createElement("div"); d.textContent = s; return d.innerHTML; }
  var ROOT = document.body.getAttribute("data-root") || "";
  var CH = document.body.getAttribute("data-chapter") || "";
  var isChapter = CH && CH.charAt(0) !== "_";
  var DONE_AT = 0.97;

  // ------------------------------------------------------------ theme
  function theme() { return document.documentElement.getAttribute("data-theme") || "light"; }
  function setTheme(t) {
    document.documentElement.setAttribute("data-theme", t);
    Store.set("sa_theme", t);
    var m = document.querySelector('meta[name="theme-color"]');
    if (m) m.setAttribute("content", t === "dark" ? "#000000" : "#ffffff");
  }
  function setupTheme() {
    var b = $("#btnTheme");
    if (!b) return;
    b.addEventListener("click", function () { setTheme(theme() === "dark" ? "light" : "dark"); });
  }

  // ------------------------------------------------------------ consent sheet
  var sheet;
  function openSheet(inner) {
    if (!sheet) { sheet = el("div", "sheet"); sheet.setAttribute("role", "dialog"); sheet.setAttribute("aria-modal", "false"); document.body.appendChild(sheet); }
    sheet.innerHTML = ""; sheet.appendChild(inner);
    requestAnimationFrame(function () { requestAnimationFrame(function () { sheet.classList.add("show"); }); });
  }
  function hideSheet() { if (sheet) sheet.classList.remove("show"); }
  function box(title, text, buttons) {
    var d = el("div");
    d.appendChild(el("h5", null, title));
    if (text) d.appendChild(el("p", null, text));
    if (buttons) d.appendChild(btnRow(buttons));
    return d;
  }
  function btnRow(buttons) {
    var row = el("div", "acts");
    buttons.forEach(function (b) {
      var x = el("button", "btn" + (b.ghost ? " ghost" : ""), b.label);
      x.type = "button";
      x.addEventListener("click", function () { if (b.keep !== true) hideSheet(); if (b.fn) b.fn(); });
      row.appendChild(x);
    });
    return row;
  }

  var LABELS = {
    prefs: ["Appearance", "Your light or dark choice."],
    progress: ["Reading progress", "Where you stopped, and which chapters you have opened or read to the end."],
    quiz: ["Quizzes and problems", "Your quiz answers, best scores and the problems you solved."],
    notes: ["Notes and highlights", "Text you highlight and the notes you write."],
    analytics: ["Visit statistics", "Lets the author count visits with Google Analytics. The only option that talks to an outside server."]
  };

  function applyConsent(next) {
    var prev = consent || all(false);
    // categories turned off: erase them from this browser
    CATS.forEach(function (c) {
      if (prev[c] && !next[c] && ls) {
        var del = [];
        try { for (var i = 0; i < ls.length; i++) { var k = ls.key(i); if (k && ours(k) && cat(k) === c) del.push(k); } } catch (e) {}
        del.forEach(function (k) { try { ls.removeItem(k); } catch (e) {} });
      }
    });
    consent = next;
    try { if (ls) ls.setItem(CONSENT_KEY, JSON.stringify(next)); } catch (e) {}
    // categories turned on: save what we were only holding in memory
    Object.keys(mem).forEach(function (k) {
      if (next[cat(k)] && ls) { try { ls.setItem(k, mem[k]); delete mem[k]; } catch (e) {} }
    });
    if (next.analytics) loadAnalytics(); else stopAnalytics();
    if (next.prefs) setTheme(theme());
    if (next.progress) { touchSeen(); savePosition(true); }
    refreshStorageLabel(); markSidebar(); sidebarSummary(); setupHome(); renderProgressPage();
  }
  // Google Analytics: only after the reader allowed "Visit statistics"
  var gaLoaded = false;
  function loadAnalytics() {
    window["ga-disable-" + GA_ID] = false;
    if (gaLoaded) return;
    gaLoaded = true;
    window.dataLayer = window.dataLayer || [];
    window.gtag = function () { window.dataLayer.push(arguments); };
    window.gtag("js", new Date());
    window.gtag("config", GA_ID, { anonymize_ip: true });
    var s = document.createElement("script"); s.async = true;
    s.src = "https://www.googletagmanager.com/gtag/js?id=" + GA_ID;
    document.head.appendChild(s);
  }
  function stopAnalytics() {
    window["ga-disable-" + GA_ID] = true;
    try {
      document.cookie.split(";").forEach(function (c) {
        var n = c.split("=")[0].trim();
        if (n === "_ga" || n.indexOf("_ga_") === 0 || n === "_gid") {
          document.cookie = n + "=; expires=Thu, 01 Jan 1970 00:00:00 GMT; path=/";
          document.cookie = n + "=; expires=Thu, 01 Jan 1970 00:00:00 GMT; path=/; domain=" + location.hostname;
        }
      });
    } catch (e) {}
  }
  function all(v) { var o = {}; CATS.forEach(function (c) { o[c] = v; }); return o; }

  function askConsent() {
    openSheet(box("Keep your place and your answers?",
      "This book can remember on this device where you stopped reading, which chapters you have finished, your quiz answers, solved problems, notes and your light or dark choice. You decide what it may keep. All of that stays in your browser. The only thing that ever leaves it is optional visit counting, and it is off unless you switch it on.",
      [
        { label: "Allow all", fn: function () { applyConsent(all(true)); } },
        { label: "Choose", ghost: true, keep: true, fn: function () { chooseView(); } },
        { label: "Only what is needed", ghost: true, fn: function () { applyConsent(all(false)); } }
      ]));
  }

  function chooseView() {
    var cur = consent || all(false);
    var d = el("div", "choose");
    d.appendChild(el("h5", null, "What may this book keep on this device?"));
    var list = el("div", "opts");
    CATS.forEach(function (c) {
      var row = el("label", "opt");
      row.innerHTML = '<span class="otxt"><b>' + LABELS[c][0] + '</b><span>' + LABELS[c][1] + '</span></span>' +
        '<span class="switch"><input type="checkbox" data-c="' + c + '"' + (cur[c] ? " checked" : "") + '><i></i></span>';
      list.appendChild(row);
    });
    d.appendChild(list);
    d.appendChild(btnRow([
      { label: "Save choices", fn: function () {
        var n = {}; CATS.forEach(function (c) { n[c] = !!sheet.querySelector('input[data-c="' + c + '"]').checked; }); applyConsent(n); } },
      { label: "Allow all", ghost: true, fn: function () { applyConsent(all(true)); } },
      { label: "Cancel", ghost: true, fn: function () { if (!consent) applyConsent(all(false)); } }
    ]));
    openSheet(d);
  }

  function summaryText() {
    if (!consent) return "Not set yet. Choose";
    var on = CATS.filter(function (c) { return consent[c]; });
    if (on.length === 0) return "Nothing saved. Change";
    if (on.length === CATS.length) return "Everything on. Change";
    return "Saving " + on.length + " of " + CATS.length + ". Change";
  }
  function refreshStorageLabel() { var b = $("#btnStorage"); if (b) b.textContent = summaryText(); }
  function setupStorageLink() {
    var b = $("#btnStorage");
    if (!b) return;
    refreshStorageLabel();
    b.addEventListener("click", chooseView);
  }

  // ------------------------------------------------------------ reading progress
  var maxProg = 0, lastSave = 0, timer = null, restoredOnce = false, ticking = false;

  function curProgress() {
    var d = document.documentElement;
    var h = Math.max(1, d.scrollHeight - window.innerHeight);
    return Math.min(1, Math.max(0, (window.pageYOffset || d.scrollTop) / h));
  }
  function prog(ch) { return parseFloat(Store.get("sa_prog::" + ch) || "0") || 0; }
  function anchor() {
    var els = document.querySelectorAll("#article [data-bid]");
    for (var i = 0; i < els.length; i++) { if (els[i].getBoundingClientRect().top >= 56) return els[i].getAttribute("data-bid"); }
    return "";
  }
  function touchSeen() {
    if (isChapter && prog(CH) < 0.001) Store.set("sa_prog::" + CH, "0.001");
  }
  function savePosition(force) {
    if (!isChapter || !restoredOnce) return;
    var now = Date.now();
    if (!force && now - lastSave < 700) return;
    lastSave = now;
    var p = curProgress();
    if (p > maxProg) { maxProg = p; Store.set("sa_prog::" + CH, maxProg.toFixed(3)); }
    var title = ($("#article h1") || {}).textContent || document.title;
    Store.set("sa_last", JSON.stringify({ ch: CH, title: title, url: "chapters/" + CH + ".html", bid: anchor(), p: +p.toFixed(3), ts: now }));
  }
  function onScroll() {
    if (!ticking) { ticking = true; requestAnimationFrame(function () { ticking = false; paintBar(); }); }
    if (!timer) timer = setTimeout(function () { timer = null; savePosition(true); markSidebar(); sidebarSummary(); }, 350);
  }

  // thin bar at the bottom edge of the top bar: lighter = furthest you have read, solid = where you are now
  var bar, barMax, barCur;
  function setupBar() {
    if (!isChapter) return;
    var tb = $(".topbar"); if (!tb) return;
    bar = el("div", "readbar", '<i class="max"></i><i class="cur"></i>');
    tb.appendChild(bar); barMax = bar.firstChild; barCur = bar.lastChild;
    paintBar();
  }
  function paintBar() {
    if (!bar) return;
    var c = curProgress();
    barCur.style.width = (c * 100).toFixed(1) + "%";
    barMax.style.width = (Math.max(maxProg, prog(CH), c) * 100).toFixed(1) + "%";
  }

  function readLast() { try { return JSON.parse(Store.get("sa_last") || "null"); } catch (e) { return null; } }
  function jumpTo(last) {
    var t = last.bid ? document.querySelector('[data-bid="' + last.bid + '"]') : null;
    if (t) { window.scrollTo({ top: t.getBoundingClientRect().top + window.pageYOffset - 70, behavior: "auto" }); }
    else { window.scrollTo({ top: (document.documentElement.scrollHeight - window.innerHeight) * last.p, behavior: "auto" }); }
  }
  function setupChapterResume() {
    var last = readLast();
    var start = function () {
      restoredOnce = true;
      maxProg = Math.max(maxProg, prog(CH));
      touchSeen();
      window.addEventListener("scroll", onScroll, { passive: true });
      window.addEventListener("pagehide", function () { savePosition(true); });
      document.addEventListener("visibilitychange", function () { if (document.hidden) savePosition(true); });
      markSidebar(); sidebarSummary(); paintBar();
    };
    if (last && last.ch === CH && last.p > 0.02 && last.p < 0.985 && !location.hash) {
      openSheet(box("Welcome back",
        "You stopped about " + Math.round(last.p * 100) + "% of the way through this chapter. Jump back to that spot?",
        [{ label: "Continue reading", fn: function () { jumpTo(last); start(); } },
         { label: "From the top", ghost: true, fn: start }]));
    } else start();
  }

  // ------------------------------------------------------------ sidebar and totals
  function chapterOf(a) { var m = (a.getAttribute("href") || "").match(/([0-9]{2}_[^\/]+)\.html$/); return m ? m[1] : null; }
  function markSidebar() {
    document.querySelectorAll(".sidebar li a").forEach(function (a) {
      var ch = chapterOf(a); if (!ch) return;
      var p = prog(ch);
      a.classList.remove("done", "started");
      if (p >= DONE_AT) a.classList.add("done"); else if (p > 0) a.classList.add("started");
    });
  }
  function totals() {
    var chs = [], seen = 0, done = 0;
    document.querySelectorAll(".sidebar li a").forEach(function (a) { var c = chapterOf(a); if (c) chs.push(c); });
    chs.forEach(function (c) { var p = prog(c); if (p > 0) seen++; if (p >= DONE_AT) done++; });
    return { n: chs.length, seen: seen, done: done };
  }
  function sidebarSummary() {
    var t = totals();
    var card = $("#pgcard");
    if (!card) {
      var sb = $(".sidebar"); if (!sb || !t.n) return;
      card = el("a", "pgcard"); card.id = "pgcard"; card.href = ROOT + "progress.html";
      sb.insertBefore(card, sb.firstChild);
    }
    card.innerHTML = '<span class="k">Your progress</span><b>' + t.done + ' of ' + t.n + ' chapters read</b>' +
      '<span class="bar"><i class="s" style="width:' + (100 * t.seen / t.n).toFixed(1) + '%"></i><i class="d" style="width:' + (100 * t.done / t.n).toFixed(1) + '%"></i></span>';
    document.querySelectorAll(".sidebar details").forEach(function (d) {
      var links = d.querySelectorAll("li a"), n = 0, k = 0;
      links.forEach(function (a) { var c = chapterOf(a); if (!c) return; n++; if (prog(c) >= DONE_AT) k++; });
      var s = d.querySelector("summary"); if (!s || !n) return;
      var cnt = s.querySelector(".cnt"); if (!cnt) { cnt = el("span", "cnt"); s.appendChild(cnt); }
      cnt.textContent = k + "/" + n;
    });
  }

  function setupHome() {
    var box_ = $("#resume");
    if (!box_) return;
    var last = readLast();
    box_.classList.remove("show");
    if (!last || !last.url) return;
    var pct = Math.round((prog(last.ch) || last.p || 0) * 100);
    box_.innerHTML = '<div class="k">Pick up where you left off</div><div class="t"></div>' +
      '<div class="bar"><i style="width:' + pct + '%"></i></div><a class="btn" href="">Continue reading</a>';
    box_.querySelector(".t").textContent = last.title;
    box_.querySelector("a").setAttribute("href", ROOT + last.url);
    box_.classList.add("show");
  }

  // ------------------------------------------------------------ progress page
  function renderProgressPage() {
    var host = $("#progressPage"), dataEl = $("#pgdata");
    if (!host || !dataEl) return;
    var D = JSON.parse(dataEl.textContent);
    var rows = D.chapters, totalDone = 0, totalSeen = 0, quizDone = 0, quizSum = 0, quizTot = 0;
    var solved = 0; try { solved = Object.keys(JSON.parse(Store.get("pbank:solved") || "{}")).length; } catch (e) {}
    var html = "", part = null;
    rows.forEach(function (r) {
      var p = prog(r.id), st = p >= DONE_AT ? "done" : p > 0 ? "started" : "none";
      if (p > 0) totalSeen++; if (p >= DONE_AT) totalDone++;
      var q = null; try { q = JSON.parse(Store.get("quiz:" + r.id) || "null"); } catch (e) {}
      var qa = null; try { qa = JSON.parse(Store.get("quizans:" + r.id) || "null"); } catch (e) {}
      var answered = qa ? Object.keys(qa).length : 0;
      var qtxt = "";
      if (r.q) {
        if (q && q.best >= 0 && (answered >= r.q || q.best)) { quizDone++; quizSum += q.best; quizTot += r.q; qtxt = '<b>' + q.best + '</b> / ' + r.q; }
        else if (answered) qtxt = answered + ' of ' + r.q + ' answered';
        else qtxt = "not tried";
      }
      if (r.part !== part) { if (part !== null) html += "</tbody></table>"; part = r.part; html += '<h3>' + esc(r.part) + '</h3><table class="pgtable"><thead><tr><th>Chapter</th><th>Read</th><th>Quiz</th></tr></thead><tbody>'; }
      html += '<tr class="' + st + '"><td><a href="' + ROOT + 'chapters/' + r.id + '.html">' + esc(r.title) + '</a></td>' +
        '<td><span class="pgbar"><i style="width:' + Math.round(p * 100) + '%"></i></span><span class="pgst">' +
        (st === "done" ? "Read to the end" : st === "started" ? Math.round(p * 100) + "%" : "Not opened") + '</span></td><td class="pgq">' + qtxt + '</td></tr>';
    });
    html += "</tbody></table>";
    var perm = Store.allowed("progress");
    var head = '<div class="pgsum">' +
      '<div><b>' + totalDone + '</b><span>chapters read to the end</span></div>' +
      '<div><b>' + totalSeen + '</b><span>chapters opened, of ' + rows.length + '</span></div>' +
      '<div><b>' + quizDone + '</b><span>quizzes finished' + (quizTot ? ", " + quizSum + " of " + quizTot + " right" : "") + '</span></div>' +
      '<div><b>' + solved + '</b><span>problems solved, of ' + D.problems + '</span></div></div>';
    var note = (perm && Store.allowed("quiz")) ? "" :
      '<p class="pgnote">Some of this is not being saved. <button class="linkbtn" id="pgChoose" type="button">Choose what the book may keep</button> to track it between visits.</p>';
    var reset = '<p><button class="btn ghost" id="pgReset" type="button">Erase my progress</button></p>';
    host.innerHTML = head + note + html + reset;
    var c = $("#pgChoose"); if (c) c.addEventListener("click", chooseView);
    var r = $("#pgReset"); if (r) r.addEventListener("click", function () {
      openSheet(box("Erase your progress?", "This clears reading progress, quiz answers, scores and solved problems from this browser. Notes and your theme stay.",
        [{ label: "Erase", fn: function () {
          Store.keys().forEach(function (k) { if (cat(k) === "progress" || cat(k) === "quiz") Store.remove(k); });
          renderProgressPage(); markSidebar(); sidebarSummary(); setupHome(); } },
         { label: "Keep it", ghost: true }]));
    });
  }

  // ------------------------------------------------------------ start
  function init() {
    setupTheme();
    setupStorageLink();
    markSidebar();
    sidebarSummary();
    setupHome();
    renderProgressPage();
    setupBar();
    if (isChapter) {
      var done = false;
      var once = function () { if (done) return; done = true; setTimeout(setupChapterResume, 150); };
      var p = window.MathJax && MathJax.startup && MathJax.startup.promise;
      if (p) p.then(once, once);
      window.addEventListener("load", function () { setTimeout(once, 1800); });
    }
    if (consent && consent.analytics) loadAnalytics();
    if (consent === null) setTimeout(function () { if (!sheet || !sheet.classList.contains("show")) askConsent(); }, 700);
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init); else init();
})();
