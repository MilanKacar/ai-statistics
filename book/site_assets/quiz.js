// Chapter-end quiz engine. Data comes from <script type="application/json" id="quizdata">.
(function () {
  var holder = document.getElementById("quiz");
  var dataEl = document.getElementById("quizdata");
  if (!holder || !dataEl) return;
  var Q = JSON.parse(dataEl.textContent);
  var chap = document.body.getAttribute("data-chapter");
  var KEY = "quiz:" + chap;
  var state = { answers: {}, best: 0 };
  var AKEY = "quizans:" + chap;
  var restored = {};
  try { restored = JSON.parse(SAStore.get(AKEY) || "{}") || {}; } catch (e) { restored = {}; }
  try { var s = JSON.parse(SAStore.get(KEY) || "null"); if (s) state.best = s.best || 0; } catch (e) {}
  var letters = ["A", "B", "C", "D", "E"];

  function numOptions(q) {
    if (!window.NumCheck || q._no !== undefined) return q._no;
    var vals = [];
    q.options.forEach(function (o) {
      var c = NumCheck.pureNumeric(o) ? NumCheck.candidates(o) : [];
      vals.push(c.length === 1 ? c : null);
    });
    var ok = vals.filter(function (v) { return v; }).length;
    q._no = ok >= 3 && ok === q.options.length ? vals : null;
    return q._no;
  }
  function esc(t) { return t; } // content is trusted, may contain $math$ and <code>
  function render() {
    var h = '<h2 id="quiz-title">Check your understanding - ' + Q.length + '-question quiz</h2>' +
      '<p class="quizintro">Tap an answer for instant feedback and a worked explanation. If you let the book remember your quiz answers, they and your best score are still here next time.</p>' +
      '<div class="quizscore" id="quizscore"></div>';
    Q.forEach(function (q, i) {
      h += '<div class="quizq" data-i="' + i + '"><div class="quizqtext"><span class="quizn">' + (i + 1) + '</span><div>' + esc(q.q) + '</div></div><div class="quizopts">';
      q.options.forEach(function (o, j) {
        h += '<button class="quizopt" data-j="' + j + '"><span class="quizlet">' + letters[j] + '</span><span class="quizotext">' + esc(o) + '</span></button>';
      });
      h += '</div>';
      if (numOptions(q)) h += '<div class="quiztype"><input class="quizInput" type="text" autocomplete="off" autocapitalize="off" spellcheck="false" placeholder="Or type your answer (1/6, 0.1667, 16.7% ...)"><button class="quizCheck">Check</button><span class="quizfb" aria-live="polite"></span></div>';
      h += '<div class="quizexp" hidden></div></div>';
    });
    h += '<div class="labrow"><button class="labbtn" id="quizReset">Retry quiz</button></div>';
    holder.innerHTML = h;
    holder.querySelectorAll(".quizopt").forEach(function (b) { b.addEventListener("click", onPick); });
    holder.querySelectorAll(".quizCheck").forEach(function (b) { b.addEventListener("click", onTyped); });
    holder.querySelectorAll(".quizInput").forEach(function (inp) { inp.addEventListener("keydown", function (e) { if (e.key === "Enter") onTyped({ currentTarget: inp }); }); });
    document.getElementById("quizReset").addEventListener("click", function () { state.answers = {}; SAStore.remove(AKEY); render(); updScore(); });
    Object.keys(restored).forEach(function (i) {
      var qe = holder.querySelector('.quizq[data-i="' + i + '"]'), jb = qe && qe.querySelector('.quizopt[data-j="' + restored[i] + '"]');
      if (jb) jb.click();
    });
    restored = {};
    updScore();
    if (window.MathJax && MathJax.typesetPromise) MathJax.typesetPromise([holder]);
  }
  function onTyped(ev) {
    var qEl = ev.currentTarget.closest(".quizq"), i = +qEl.getAttribute("data-i"), q = Q[i];
    if (state.answers[i] !== undefined) return;
    var inp = qEl.querySelector(".quizInput"), fb = qEl.querySelector(".quizfb"), vals = numOptions(q), t = inp.value.trim();
    if (!t) return;
    var parsed = NumCheck.parseTyped(t);
    if (!parsed.length) { fb.textContent = "I could not read that as a number."; return; }
    for (var k = 0; k < vals.length; k++) {
      if (NumCheck.check(t, vals[k]).ok) { qEl.querySelector('.quizopt[data-j="' + k + '"]').click(); return; }
    }
    fb.textContent = "None of the options equals " + NumCheck.pretty(parsed[0].v) + ". Re-check your calculation, or just pick an option.";
  }
  function onPick(ev) {
    var b = ev.currentTarget, qEl = b.closest(".quizq"), i = +qEl.getAttribute("data-i"), j = +b.getAttribute("data-j");
    if (state.answers[i] !== undefined) return;
    state.answers[i] = j;
    try { SAStore.set(AKEY, JSON.stringify(state.answers)); } catch (e) {}
    var q = Q[i];
    qEl.querySelectorAll(".quizopt").forEach(function (ob, k) {
      ob.disabled = true; var ti = qEl.querySelector(".quizInput"); if (ti) { ti.disabled = true; qEl.querySelector(".quizCheck").disabled = true; }
      if (k === q.answer) ob.classList.add("right");
      else if (k === j) ob.classList.add("wrong");
    });
    var ex = qEl.querySelector(".quizexp");
    ex.innerHTML = '<b>' + (j === q.answer ? "Correct. " : "Not quite - the answer is " + letters[q.answer] + ". ") + '</b>' + q.explain;
    ex.hidden = false;
    if (window.MathJax && MathJax.typesetPromise) MathJax.typesetPromise([ex]);
    updScore();
  }
  function updScore() {
    var done = Object.keys(state.answers).length, right = 0;
    Object.keys(state.answers).forEach(function (i) { if (state.answers[i] === Q[i].answer) right++; });
    if (done === Q.length && right > state.best) { state.best = right; try { SAStore.set(KEY, JSON.stringify({ best: right, total: Q.length })); } catch (e) {} }
    var el = document.getElementById("quizscore");
    el.innerHTML = 'Answered <b>' + done + '/' + Q.length + '</b> &middot; correct <b>' + right + '</b>' +
      (state.best ? ' &middot; best saved: <b>' + state.best + '/' + Q.length + '</b>' : '') +
      (done === Q.length ? ' &middot; <b>' + (right === Q.length ? "Perfect score!" : right >= Q.length * 0.7 ? "Solid - review the misses above." : "Re-read the chapter, then retry.") + '</b>' : '');
  }
  render();
})();
