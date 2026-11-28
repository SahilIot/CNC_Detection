/* Optional live-video / connection diagnostics panel.
 *
 * Hidden by default so the normal interface stays clean. Show it with Shift+D, or open any page with
 * ?diag=1 (the choice is remembered in this browser). Data comes from the "video_diagnostics" events
 * the backend already pushes over the WebSocket (every 2 s) plus CNCRealtime.diagnostics().
 *
 * Frame age = now - camera capture time, measured on the backend with its monotonic clock, so it is
 * not affected by differences between the clocks of the browser and the server machine.
 */
(function () {
  "use strict";
  if (window.CNCDiagnostics || !window.CNCRealtime) return;
  var KEY = "cnc-diagnostics";
  var video = {};
  var panel = null;
  var timer = null;

  function enabled() {
    try {
      if (/[?&]diag=1/.test(location.search)) localStorage.setItem(KEY, "1");
      return localStorage.getItem(KEY) === "1";
    } catch (e) { return /[?&]diag=1/.test(location.search); }
  }
  function remember(on) { try { localStorage.setItem(KEY, on ? "1" : "0"); } catch (e) { /* private mode */ } }
  function num(v, unit, digits) { return v === null || v === undefined ? "–" : Number(v).toFixed(digits || 0) + (unit || ""); }

  function browserLine() {
    var s = window.CNCLive && CNCLive.stats();
    if (!s) return "";
    return "<div class='diag-line'>Browser video: <b>" + s.state + "</b> &middot; " + num(s.fps, " fps", 1) +
      " &middot; capture-to-display " + num(s.displayLatencyMs, " ms") + " (max " + num(s.displayLatencyMax, " ms") + ")" +
      " &middot; frame gap " + num(s.receiveGapMs, " ms") + " &middot; decode+paint " + num(s.paintMs, " ms") +
      " &middot; skipped in browser " + s.droppedInBrowser + " &middot; stream reconnects " + s.reconnects + "</div>";
  }

  function render() {
    if (!panel) return;
    var rt = CNCRealtime.diagnostics();
    var rows = Object.keys(video).sort().map(function (id) {
      var d = video[id];
      var age = d.frame_age_ms;
      var cls = age === null || age === undefined ? "" : age > 2000 ? "bad" : age > 800 ? "warn" : "ok";
      return "<tr><td>" + id.replace("camera_", "cam ") + "</td>" +
        "<td class='" + cls + "'>" + num(age, " ms") + "</td>" +
        "<td>" + num(d.stream_lag_s, " s", 1) + "</td>" +
        "<td>" + num(d.inference_ms, " ms") + "</td>" +
        "<td>" + num(d.encode_ms, " ms") + "</td>" +
        "<td>" + num(d.capture_fps, "", 1) + "/" + num(d.processing_fps, "", 1) + "</td>" +
        "<td>" + (d.reader_skipped || 0) + "/" + (d.worker_dropped || 0) + "</td>" +
        "<td>" + (d.resyncs || 0) + "</td><td>" + (d.stream_clients || 0) + "</td></tr>";
    }).join("");
    var any = Object.keys(video).length ? video[Object.keys(video)[0]] : null;
    panel.querySelector("[data-diag-body]").innerHTML =
      "<div class='diag-line'>WebSocket: <b>" + rt.state + "</b>" + (rt.backendOnline === false ? " (backend offline)" : "") +
      " &middot; reconnects " + rt.reconnects +
      " &middot; last message " + num(rt.lastMessageAgoMs === null ? null : rt.lastMessageAgoMs / 1000, " s", 1) + " ago" +
      " &middot; round trip " + num(rt.rttMs, " ms") +
      (rt.lastCloseCode !== null ? " &middot; last close " + rt.lastCloseCode + (rt.lastCloseReason ? " (" + rt.lastCloseReason + ")" : "") : "") +
      (any && any.loop_lag_ms !== undefined ? " &middot; backend loop lag " + num(any.loop_lag_ms, " ms") + " (max " + num(any.loop_lag_max_ms, " ms") + ")" : "") +
      "</div>" + browserLine() +
      (rows ? "<table><thead><tr><th>Camera</th><th>Frame age</th><th>Stream lag</th><th>Inference</th><th>Encode</th>" +
              "<th>FPS cap/proc</th><th>Skipped rd/wk</th><th>Resyncs</th><th>Viewers</th></tr></thead><tbody>" + rows + "</tbody></table>"
            : "<div class='diag-line'>No camera is running.</div>");
  }

  function show() {
    if (panel) return;
    panel = document.createElement("div");
    panel.className = "cnc-diag";
    panel.innerHTML = "<div class='diag-title'>Live diagnostics <button type='button' data-diag-close aria-label='Close'>&times;</button></div>" +
                      "<div data-diag-body></div><div class='diag-note'>Frame age = now &minus; camera capture time (backend monotonic clock). " +
                      "Stream lag = how far the camera stream trails real time. Shift+D toggles this panel.</div>";
    document.body.appendChild(panel);
    panel.querySelector("[data-diag-close]").addEventListener("click", function () { hide(); remember(false); });
    timer = setInterval(render, 1000);
    render();
  }
  function hide() {
    if (timer) clearInterval(timer);
    timer = null;
    if (panel && panel.parentNode) panel.parentNode.removeChild(panel);
    panel = null;
  }

  CNCRealtime.on("snapshot", function (m) { video = (m.data && m.data.video) || {}; });
  CNCRealtime.on("video_diagnostics", function (m) { if (m.camera_id) video[m.camera_id] = m.data || {}; });
  document.addEventListener("keydown", function (e) {
    if (e.shiftKey && (e.key === "D" || e.key === "d") && !/INPUT|TEXTAREA|SELECT/.test((e.target || {}).tagName || "")) {
      if (panel) { hide(); remember(false); } else { show(); remember(true); }
    }
  });
  window.CNCDiagnostics = { show: show, hide: hide };
  function init() { if (enabled()) show(); }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init); else init();
})();
