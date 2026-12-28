// Chapter-end quiz engine. Data comes from <script type="application/json" id="quizdata">.
(function () {
  var holder = document.getElementById("quiz");
  var dataEl = document.getElementById("quizdata");
  if (!holder || !dataEl) return;
  var Q = JSON.parse(dataEl.textContent);
  var chap = document.body.getAttribute("data-chapter");
  var KEY = "quiz:" + chap;
  var state = { answers: {}, best: 0 };
  try { var s = JSON.parse(localStorage.getItem(KEY) || "null"); if (s) state.best = s.best || 0; } catch (e) {}
  var letters = ["A", "B", "C", "D", "E"];

  function esc(t) { return t; } // content is trusted, may contain $math$ and <code>
  function render() {
    var h = '<h2 id="quiz-title">Check your understanding - ' + Q.length + '-question quiz</h2>' +
      '<p class="quizintro">Tap an answer for instant feedback and a worked explanation. Your best score is saved in this browser.</p>' +
      '<div class="quizscore" id="quizscore"></div>';
    Q.forEach(function (q, i) {
      h += '<div class="quizq" data-i="' + i + '"><div class="quizqtext"><span class="quizn">' + (i + 1) + '</span><div>' + esc(q.q) + '</div></div><div class="quizopts">';
      q.options.forEach(function (o, j) {
        h += '<button class="quizopt" data-j="' + j + '"><span class="quizlet">' + letters[j] + '</span><span class="quizotext">' + esc(o) + '</span></button>';
      });
      h += '</div><div class="quizexp" hidden></div></div>';
    });
    h += '<div class="labrow"><button class="labbtn" id="quizReset">Retry quiz</button></div>';
    holder.innerHTML = h;
    holder.querySelectorAll(".quizopt").forEach(function (b) { b.addEventListener("click", onPick); });
    document.getElementById("quizReset").addEventListener("click", function () { state.answers = {}; render(); updScore(); });
    updScore();
    if (window.MathJax && MathJax.typesetPromise) MathJax.typesetPromise([holder]);
  }
  function onPick(ev) {
    var b = ev.currentTarget, qEl = b.closest(".quizq"), i = +qEl.getAttribute("data-i"), j = +b.getAttribute("data-j");
    if (state.answers[i] !== undefined) return;
    state.answers[i] = j;
    var q = Q[i];
    qEl.querySelectorAll(".quizopt").forEach(function (ob, k) {
      ob.disabled = true;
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
    if (done === Q.length && right > state.best) { state.best = right; try { localStorage.setItem(KEY, JSON.stringify({ best: right, total: Q.length })); } catch (e) {} }
    var el = document.getElementById("quizscore");
    el.innerHTML = 'Answered <b>' + done + '/' + Q.length + '</b> &middot; correct <b>' + right + '</b>' +
      (state.best ? ' &middot; best saved: <b>' + state.best + '/' + Q.length + '</b>' : '') +
      (done === Q.length ? ' &middot; <b>' + (right === Q.length ? "Perfect score!" : right >= Q.length * 0.7 ? "Solid - review the misses above." : "Re-read the chapter, then retry.") + '</b>' : '');
  }
  render();
})();
