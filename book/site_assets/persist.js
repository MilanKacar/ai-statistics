// Local memory for the book: storage consent, theme, and "where I left off".
// Everything stays in this browser (localStorage). Nothing is sent anywhere.
// Until the reader says yes, values are kept only in memory for this visit.
(function () {
  "use strict";
  var CONSENT_KEY = "sa_consent";
  var mem = {};
  var ls = null;
  try { ls = window.localStorage; ls.getItem("x"); } catch (e) { ls = null; }

  function consent() { try { return ls ? ls.getItem(CONSENT_KEY) : null; } catch (e) { return null; } }
  function allowed() { return consent() === "yes"; }

  var Store = {
    get: function (k) {
      if (allowed()) { try { return ls.getItem(k); } catch (e) {} }
      return Object.prototype.hasOwnProperty.call(mem, k) ? mem[k] : null;
    },
    set: function (k, v) {
      v = String(v);
      if (allowed()) { try { ls.setItem(k, v); return; } catch (e) {} }
      mem[k] = v;
    },
    remove: function (k) {
      delete mem[k];
      if (allowed()) { try { ls.removeItem(k); } catch (e) {} }
    },
    keys: function () {
      var out = Object.keys(mem);
      if (allowed()) { try { for (var i = 0; i < ls.length; i++) { var k = ls.key(i); if (out.indexOf(k) < 0) out.push(k); } } catch (e) {} }
      return out;
    },
    allowed: allowed,
    state: consent
  };
  window.SAStore = Store;

  // ------------------------------------------------------------ helpers
  function $(s, r) { return (r || document).querySelector(s); }
  function el(tag, cls, html) { var e = document.createElement(tag); if (cls) e.className = cls; if (html != null) e.innerHTML = html; return e; }
  var ROOT = document.body.getAttribute("data-root") || "";
  var CH = document.body.getAttribute("data-chapter") || "";
  var isChapter = CH && CH.charAt(0) !== "_";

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
    b.setAttribute("aria-label", "Switch between light and dark");
  }

  // ------------------------------------------------------------ banner / toast
  var sheet;
  function showSheet(title, text, buttons) {
    if (!sheet) { sheet = el("div", "sheet"); sheet.setAttribute("role", "dialog"); document.body.appendChild(sheet); }
    sheet.innerHTML = "";
    sheet.appendChild(el("h5", null, title));
    sheet.appendChild(el("p", null, text));
    var row = el("div", "acts");
    buttons.forEach(function (b) {
      var x = el("button", "btn" + (b.ghost ? " ghost" : ""), b.label);
      x.addEventListener("click", function () { hideSheet(); if (b.fn) b.fn(); });
      row.appendChild(x);
    });
    sheet.appendChild(row);
    requestAnimationFrame(function () { requestAnimationFrame(function () { sheet.classList.add("show"); }); });
  }
  function hideSheet() { if (sheet) sheet.classList.remove("show"); }

  function setConsent(v) {
    var snapshot = {};
    if (v === "yes") Object.keys(mem).forEach(function (k) { snapshot[k] = mem[k]; });
    try { if (ls) ls.setItem(CONSENT_KEY, v); } catch (e) {}
    if (v === "yes") {
      Object.keys(snapshot).forEach(function (k) { try { ls.setItem(k, snapshot[k]); } catch (e) {} });
      mem = {};
      setTheme(theme());
      savePosition(true);
    } else if (v === "no") {
      // forget what we kept before; keep only the in-memory theme for this visit
      try {
        var del = [];
        for (var i = 0; i < ls.length; i++) { var k = ls.key(i); if (k && k.indexOf("sa_") === 0 && k !== CONSENT_KEY) del.push(k); }
        del.forEach(function (k) { ls.removeItem(k); });
      } catch (e) {}
    }
    refreshStorageLabel();
  }

  function askConsent(again) {
    showSheet(
      again ? "Saving on this device" : "Pick up where you left off?",
      "If you allow it, this book remembers your reading position, notes, quiz scores, solved problems and light or dark choice in this browser, so you can come back to the same spot. It stays on this device. Nothing is sent to a server.",
      [
        { label: "Allow", fn: function () { setConsent("yes"); } },
        { label: "Not now", ghost: true, fn: function () { setConsent("no"); } }
      ]
    );
  }

  function refreshStorageLabel() {
    var b = $("#btnStorage");
    if (b) b.textContent = allowed() ? "Saved on this device. Change" : "Not saving. Turn on";
  }
  function setupStorageLink() {
    var b = $("#btnStorage");
    if (!b) return;
    refreshStorageLabel();
    b.addEventListener("click", function () {
      if (allowed()) {
        showSheet("Stop saving on this device?", "Your reading position, notes, scores and theme choice will be removed from this browser.",
          [{ label: "Remove and stop", fn: function () { setConsent("no"); } }, { label: "Keep saving", ghost: true }]);
      } else askConsent(true);
    });
  }

  // ------------------------------------------------------------ reading position
  var maxProg = 0, lastSave = 0, timer = null, restoredOnce = false;

  function progress() {
    var d = document.documentElement;
    var h = Math.max(1, d.scrollHeight - window.innerHeight);
    return Math.min(1, Math.max(0, (window.pageYOffset || d.scrollTop) / h));
  }
  function anchor() {
    var els = document.querySelectorAll("#article [data-bid]");
    for (var i = 0; i < els.length; i++) {
      var r = els[i].getBoundingClientRect();
      if (r.top >= 56) return els[i].getAttribute("data-bid");
    }
    return "";
  }
  function savePosition(force) {
    if (!isChapter || !restoredOnce) return;
    var now = Date.now();
    if (!force && now - lastSave < 700) return;
    lastSave = now;
    var p = progress();
    if (p > maxProg) { maxProg = p; Store.set("sa_prog::" + CH, maxProg.toFixed(3)); }
    var title = ($("#article h1") || {}).textContent || document.title;
    Store.set("sa_last", JSON.stringify({ ch: CH, title: title, url: "chapters/" + CH + ".html", bid: anchor(), p: +p.toFixed(3), ts: now }));
  }
  function onScroll() { if (timer) return; timer = setTimeout(function () { timer = null; savePosition(false); }, 250); }

  function readLast() { try { return JSON.parse(Store.get("sa_last") || "null"); } catch (e) { return null; } }
  function prog(ch) { return parseFloat(Store.get("sa_prog::" + ch) || "0") || 0; }

  function jumpTo(last) {
    var t = last.bid ? document.querySelector('[data-bid="' + last.bid + '"]') : null;
    if (t) { var y = t.getBoundingClientRect().top + window.pageYOffset - 70; window.scrollTo({ top: y, behavior: "auto" }); }
    else {
      var h = document.documentElement.scrollHeight - window.innerHeight;
      window.scrollTo({ top: h * last.p, behavior: "auto" });
    }
  }

  function setupChapterResume() {
    var last = readLast();
    var start = function () {
      restoredOnce = true;
      maxProg = Math.max(maxProg, prog(CH));
      window.addEventListener("scroll", onScroll, { passive: true });
      window.addEventListener("pagehide", function () { savePosition(true); });
      document.addEventListener("visibilitychange", function () { if (document.hidden) savePosition(true); });
    };
    if (last && last.ch === CH && last.p > 0.02 && last.p < 0.985 && !location.hash) {
      var pct = Math.round(last.p * 100);
      showSheet("Welcome back",
        "You stopped about " + pct + "% of the way through this chapter. Jump back to that spot?",
        [{ label: "Continue reading", fn: function () { jumpTo(last); start(); } },
         { label: "From the top", ghost: true, fn: start }]);
      // if the reader just starts scrolling, treat it as "from where I am"
    } else start();
  }

  // ------------------------------------------------------------ sidebar marks + home card
  function markSidebar() {
    document.querySelectorAll(".sidebar li a").forEach(function (a) {
      var m = (a.getAttribute("href") || "").match(/([0-9]{2}_[^\/]+)\.html$/);
      if (!m) return;
      var p = prog(m[1]);
      if (p >= 0.9) a.classList.add("done"); else if (p > 0.02) a.classList.add("started");
    });
  }
  function setupHome() {
    var box = $("#resume");
    if (!box) return;
    var last = readLast();
    if (!last || !last.url) return;
    var pct = Math.round((prog(last.ch) || last.p || 0) * 100);
    box.innerHTML = '<div class="k">Pick up where you left off</div><div class="t"></div>' +
      '<div class="bar"><i style="width:' + pct + '%"></i></div><a class="btn" href="">Continue reading</a>';
    box.querySelector(".t").textContent = last.title;
    box.querySelector("a").setAttribute("href", ROOT + last.url);
    box.classList.add("show");
  }

  // ------------------------------------------------------------ start
  function init() {
    setupTheme();
    setupStorageLink();
    markSidebar();
    setupHome();
    if (isChapter) {
      // wait for MathJax so the page height is final before jumping
      var go = function () { setTimeout(setupChapterResume, 150); };
      var p = window.MathJax && MathJax.startup && MathJax.startup.promise;
      var done = false;
      function once() { if (done) return; done = true; go(); }
      if (p) p.then(once, once);
      window.addEventListener("load", function () { setTimeout(once, 1800); });
    }
    if (consent() === null) setTimeout(function () { if (!sheet || !sheet.classList.contains("show")) askConsent(false); }, 700);
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init); else init();
})();
