// NumCheck: parse typed answers ("1/6", "0.1667", "16.67%", "2^-3", "sqrt(2)/2", "1 1/2", "C(5,2)/32") and answer text with LaTeX,
// and decide whether they are the same number (exact, or equal after sensible rounding).
(function (root) {
  var FUN = { sqrt: Math.sqrt, ln: Math.log, log: Math.log, exp: Math.exp, abs: Math.abs, sin: Math.sin, cos: Math.cos };
  function fact(n) { if (n < 0 || n !== Math.floor(n) || n > 170) return NaN; var r = 1; for (var i = 2; i <= n; i++) r *= i; return r; }
  function choose(n, k) { if (k < 0 || k > n || n !== Math.floor(n) || k !== Math.floor(k)) return NaN; k = Math.min(k, n - k); var r = 1; for (var i = 1; i <= k; i++) r = r * (n - k + i) / i; return Math.round(r); }

  // ---- safe expression evaluator (no eval) ----
  function evalExpr(src) {
    var s = src, pos = 0;
    function ws() { while (pos < s.length && s[pos] === " ") pos++; }
    function peek() { ws(); return s[pos]; }
    function num() {
      ws(); var m = /^(\d+\.?\d*|\.\d+)(e[-+]?\d+)?/.exec(s.slice(pos)); if (!m) return null; pos += m[0].length; return parseFloat(m[0]);
    }
    function atom() {
      ws(); var c = s[pos], v;
      if (c === "(") { pos++; v = expr(); ws(); if (s[pos] !== ")") throw 0; pos++; }
      else if ((v = num()) !== null) { /* number */ }
      else {
        var m = /^[a-z]+/.exec(s.slice(pos)); if (!m) throw 0; var id = m[0]; pos += id.length;
        if (id === "pi") v = Math.PI; else if (id === "e") v = Math.E;
        else if (id === "c" || id === "choose" || id === "binom") { ws(); if (s[pos] !== "(") throw 0; pos++; var a = expr(); ws(); if (s[pos] !== "|" && s[pos] !== ",") throw 0; pos++; var b = expr(); ws(); if (s[pos] !== ")") throw 0; pos++; v = choose(a, b); }
        else if (FUN[id]) { ws(); if (s[pos] !== "(") throw 0; pos++; var x = expr(); ws(); if (s[pos] !== ")") throw 0; pos++; v = FUN[id](x); }
        else throw 0;
      }
      ws(); while (s[pos] === "!") { pos++; v = fact(v); ws(); }
      return v;
    }
    function power() { var b = atom(); ws(); if (s[pos] === "^") { pos++; var e = unary(); return Math.pow(b, e); } return b; }
    function unary() { ws(); if (s[pos] === "-") { pos++; return -unary(); } if (s[pos] === "+") { pos++; return unary(); } return power(); }
    function term() {
      var v = unary();
      for (;;) {
        ws(); var c = s[pos];
        if (c === "*") { pos++; v *= unary(); }
        else if (c === "/") { pos++; v /= unary(); }
        else if (c !== undefined && (c === "(" || /[a-z0-9.]/.test(c))) { v *= power(); }   // implicit multiplication: 2pi, 3(4)
        else break;
      }
      return v;
    }
    function expr() { var v = term(); for (;;) { ws(); var c = s[pos]; if (c === "+") { pos++; v += term(); } else if (c === "-") { pos++; v -= term(); } else break; } return v; }
    try { var r = expr(); ws(); if (pos !== s.length || !isFinite(r)) return NaN; return r; } catch (e) { return NaN; }
  }

  function isPlainNumber(str) { return /^\s*[-+]?(\d+\.?\d*|\.\d+)(e[-+]?\d+)?\s*%?\s*$/.test(str); }
  // absolute rounding tolerance implied by how a plain number was written ("0.17" -> 0.005, "8.03e9" -> 5e6, "12" -> 0 i.e. exact)
  function roundTol(str) {
    var m = /^\s*[-+]?(\d*)\.?(\d*)(?:e([-+]?\d+))?\s*%?\s*$/.exec(str);
    if (!m) return 0;
    var ip = m[1] || "", fp = m[2] || "", ex = m[3] ? parseInt(m[3], 10) : 0;
    if (str.indexOf(".") < 0 && !m[3]) return 0;                 // plain integer: treat as exact
    var digits = (ip + fp).replace(/^0+/, "");
    var sd = Math.max(1, digits.length);
    var lead = ip.replace(/^0+/, "").length;                      // digits before the point
    var e10;
    if (lead > 0) e10 = lead - 1; else { var z = fp.match(/^0*/)[0].length; e10 = -(z + 1); }
    return 0.5 * Math.pow(10, e10 + ex - sd + 1);
  }

  // parse ONE segment of typed/normalised text -> {v, dec, plain} or null
  function parseSegment(seg) {
    seg = seg.trim(); if (!seg) return null;
    var pct = false;
    if (/%\s*$/.test(seg)) { pct = true; seg = seg.replace(/%\s*$/, "").trim(); }
    var mixed = /^(-?)(\d+)\s+(\d+)\s*\/\s*(\d+)$/.exec(seg);
    var v;
    if (mixed) v = (mixed[1] ? -1 : 1) * (parseInt(mixed[2], 10) + parseInt(mixed[3], 10) / parseInt(mixed[4], 10));
    else v = evalExpr(seg);
    if (isNaN(v)) return null;
    var plain = isPlainNumber(seg), rt = plain ? roundTol(seg) : 0;
    if (pct) { v = v / 100; rt = rt / 100; }
    return { v: v, rt: rt, plain: plain, pct: pct };
  }

  function normalizeTyped(s) {
    s = String(s).toLowerCase().replace(/[\u2212\u2013\u2014]/g, "-").replace(/[\u00d7\u00b7\u22c5]/g, "*").replace(/\u00f7/g, "/")
      .replace(/\u221a/g, "sqrt").replace(/\u03c0/g, "pi").replace(/\u2248/g, "=").replace(/\*\*/g, "^");
    s = s.replace(/(\d),(\d{3})(?!\d)/g, "$1$2");            // 1,000 -> 1000
    s = s.replace(/^(\s*-?\d+),(\d+\s*%?\s*)$/, "$1.$2");    // decimal comma 0,25 -> 0.25
    s = s.replace(/\bchoose\b/g, "c").replace(/\bbinom\b/g, "c").replace(/\bcomb\b/g, "c");
    return s;
  }
  function parseTyped(raw) {
    var s = normalizeTyped(raw), out = [];
    s.split(/[=;]/).forEach(function (seg) { var p = parseSegment(seg); if (p) out.push(p); });
    return out;
  }

  // ---- extract candidate numeric values from an answer (HTML + LaTeX) ----
  function latexToPlain(t) {
    t = t.replace(/<[^>]+>/g, " ").replace(/&amp;/g, "&").replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&nbsp;/g, " ");
    t = t.replace(/\*\*/g, " ").replace(/\$\$?/g, " ").replace(/\\(left|right|displaystyle|big|Big|bigg|Bigg)(?![a-zA-Z])/g, "").replace(/\\[,;:! ]/g, " ").replace(/\\text\{[^{}]*\}/g, " ; ").replace(/\\(mathrm|mathbf|operatorname)\{[^{}]*\}/g, " ; ");
    t = t.replace(/\\([dt]?frac)\s*(\d)\s*(\d)/g, "\\$1{$2}{$3}").replace(/\\([dt]?frac)\s*(\d)\s*\{/g, "\\$1{$2}{")
         .replace(/\\([dt]?frac)\s*\{([^{}]*)\}\s*(\d)/g, "\\$1{$2}{$3}").replace(/\\binom\s*(\d)\s*(\d)/g, "\\binom{$1}{$2}")
         .replace(/\\sqrt\s*(\d+)/g, "\\sqrt{$1}").replace(/\^\s*(\d)/g, "^{$1}");
    var prev;
    do { prev = t;
      t = t.replace(/\\[dt]?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}/g, "(($1)/($2))")
           .replace(/\\binom\s*\{([^{}]*)\}\s*\{([^{}]*)\}/g, "c($1|$2)")
           .replace(/\\sqrt\s*\{([^{}]*)\}/g, "sqrt($1)")
           .replace(/\^\s*\{([^{}]*)\}/g, "^($1)")
           .replace(/_\s*\{[^{}]*\}/g, "")
           .replace(/\\[dt]?frac\s*(\d)\s*(\d)/g, "(($1)/($2))");
    } while (t !== prev);
    t = t.replace(/\\(cdot|times|ast)(?![a-zA-Z])/g, "*").replace(/\\pi(?![a-zA-Z])/g, "pi").replace(/\\ln(?![a-zA-Z])/g, "ln").replace(/\\exp(?![a-zA-Z])/g, "exp").replace(/\\%/g, "%")
         .replace(/\\(approx|simeq|sim)(?![a-zA-Z])/g, ";").replace(/\\(le|leq|ge|geq|ne|neq|to|infty|dots|ldots|cdots|quad|qquad)(?![a-zA-Z])/g, ";")
         .replace(/\\[a-zA-Z]+/g, " \u00a7 ").replace(/[{}]/g, "").replace(/\u2212/g, "-").replace(/[\u00d7\u00b7]/g, "*").replace(/\u2248/g, ";");
    t = t.replace(/(\d),(\d{3})(?!\d)/g, "$1$2").replace(/(^|[^\d])\.(?!\d)/g, "$1 ");
    return t;
  }
  function balanceParens(seg) {
    var keep = [], stack = [], i;
    for (i = 0; i < seg.length; i++) {
      if (seg[i] === "(") { stack.push(keep.length); keep.push("("); }
      else if (seg[i] === ")") { if (stack.length) { stack.pop(); keep.push(")"); } }
      else keep.push(seg[i]);
    }
    stack.forEach(function (ix) { keep[ix] = " "; });
    return keep.join("").replace(/\(\s*\)/g, " ").replace(/\s+/g, " ").trim();
  }
  // words outside $...$ are prose (separators); only letters INSIDE math are treated as variables
  function proseToSeparators(html) {
    return String(html).replace(/<[^>]+>/g, " ").split(/(\$\$[^$]+\$\$|\$[^$]+\$)/).map(function (part, i) {
      return i % 2 ? part : part.replace(/[A-Za-z\u00c0-\u024f]+/g, " ; ");
    }).join("");
  }
  function candidates(answerHtml) {
    var t = latexToPlain(proseToSeparators(answerHtml)).toLowerCase();
    // any word that is not a known function/constant is a separator
    t = t.replace(/[a-z]+/g, function (w, off, str) { return (FUN[w] || w === "pi" || w === "c" || (w === "e" && str[off + 1] === "^")) ? w : (w.length === 1 ? "\u00a7" : " ; "); });
    // stray single letters used as variables become separators too, except pi/e/function names handled above
    var segs = [], depth = 0, cur = "";
    for (var i = 0; i < t.length; i++) {
      var ch = t[i];
      if (ch === "(") depth++; if (ch === ")") depth = Math.max(0, depth - 1);
      if (ch === ";" || ch === "=" || ch === "," || ch === ":" || (depth === 0 && ch === "|")) { segs.push(cur); cur = ""; } else cur += ch;
    }
    segs.push(cur);
    var out = [], seen = {};
    segs.forEach(function (seg) {
      if (seg.indexOf("\u00a7") >= 0) return;                      // symbolic (unknown letter/command): not a plain number
      seg = seg.replace(/[^0-9a-z.+\-*\/^()!%| ]/g, " ").replace(/\s+/g, " ").trim();
      seg = balanceParens(seg);
      if (!seg || !/\d|pi|\be\b/.test(seg)) return;
      var p = parseSegment(seg);
      if (!p) return;
      var key = p.v.toPrecision(10); if (seen[key]) return; seen[key] = 1;
      p.src = seg; p.approx = p.plain && p.rt > 0 && ((p.pct && /\./.test(seg)) || /\.\d{3,}|e/.test(seg)); out.push(p);
    });
    return out;
  }

  function sameNumber(t, c) {
    var a = t.v, b = c.v, scale = Math.max(Math.abs(b), 1e-300);
    var tol = 1e-9 * Math.max(1, Math.abs(b));
    if (c.rt > 0 && c.approx) tol = Math.max(tol, c.rt * 1.001);                                  // answer text was a rounded value
    if (t.rt > 0) tol = Math.max(tol, Math.min(t.rt * 1.001, 0.025 * scale));                     // typed value was rounded
    return Math.abs(a - b) <= tol;
  }
  // returns {ok, matched:c} for typed text vs list of candidates
  function check(typedRaw, cands) {
    var ts = parseTyped(typedRaw);
    for (var i = 0; i < ts.length; i++) for (var j = 0; j < cands.length; j++) {
      if (sameNumber(ts[i], cands[j])) return { ok: true, matched: cands[j], parsed: ts[i] };
      // answers written as probabilities vs percent
      if (cands[j].v >= 1 && cands[j].v <= 100 && /%/.test(typedRaw) === false && false) return null;
    }
    return { ok: false, parsed: ts.length ? ts[0] : null };
  }
  function pureNumeric(html) {
    var t = latexToPlain(String(html)).toLowerCase();
    t = t.replace(/sqrt|ln|log|exp|abs|pi|\be(?=\^)|\bc(?=\()/g, "");
    return !/[a-z\u00a7]/.test(t);
  }
  function pretty(v) { if (Math.abs(v - Math.round(v)) < 1e-12) return String(Math.round(v)); return String(parseFloat(v.toPrecision(6))); }

  root.NumCheck = { evalExpr: evalExpr, parseTyped: parseTyped, candidates: candidates, check: check, pureNumeric: pureNumeric, pretty: pretty, latexToPlain: latexToPlain };
  if (typeof module !== "undefined" && module.exports) module.exports = root.NumCheck;
})(typeof window !== "undefined" ? window : globalThis);
