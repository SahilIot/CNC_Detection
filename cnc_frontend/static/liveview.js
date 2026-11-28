/* Live camera view (MJPEG) that always shows the NEWEST frame.
 *
 * A plain <img src=".../stream"> lets the browser queue and paint frames at its own pace and hides
 * stalls. This reads the same multipart stream with fetch(), keeps only the most recent complete
 * frame while the previous one is still being decoded, and re-opens the stream if no data arrives for
 * a while. It also measures what the browser sees (reception gap, decode+paint time, dropped frames).
 *
 * Usage: <img data-live-src="/backend/detection/camera_01/stream">. Falls back to a normal <img src>
 * when fetch streaming is unavailable or the server does not send Content-Length per frame.
 */
(function () {
  "use strict";
  var STALL_MS = 8000;          // no bytes for this long = dead stream, re-open it
  var RETRY_MIN_MS = 1000, RETRY_MAX_MS = 10000;
  var HEADER_END = [13, 10, 13, 10];

  function indexOfHeaderEnd(buf) {
    for (var i = 0; i + 3 < buf.length; i++) {
      if (buf[i] === 13 && buf[i + 1] === 10 && buf[i + 2] === 13 && buf[i + 3] === 10) return i;
    }
    return -1;
  }
  function concat(a, b) {
    if (!a.length) return b;
    var out = new Uint8Array(a.length + b.length);
    out.set(a, 0); out.set(b, a.length);
    return out;
  }

  function LiveView(img) {
    var url = img.dataset.liveSrc;
    var decoder = new TextDecoder("ascii");
    var controller = null, retryTimer = null, watchdog = null, stopped = false;
    var delay = RETRY_MIN_MS;
    var buf = new Uint8Array(0);
    var pending = null, rendering = false, objectUrl = null;
    var lastByteAt = 0, lastFrameAt = 0;
    var stats = { frames: 0, droppedInBrowser: 0, receiveGapMs: null, paintMs: null, reconnects: 0,
                  fps: 0, state: "connecting", displayLatencyMs: null, displayLatencyMax: 0, latencySamples: [] };
    var fpsFrames = 0, fpsSince = performance.now();

    function fallback() {
      stopped = true;
      stats.state = "native";
      img.src = url;       // behaves exactly like the old plain <img>
    }

    function paintNext() {
      if (rendering || !pending) return;
      var item = pending; pending = null; rendering = true;
      var next = URL.createObjectURL(item.blob);
      img.src = next;
      var done = function () {
        stats.paintMs = Math.round((performance.now() - item.receivedAt) * 10) / 10;
        // capture-to-display latency: browser wall clock now, minus camera capture time (backend clock),
        // corrected by the clock offset measured over the WebSocket (0 when both run on one machine).
        if (item.capturedMs) {
          var rt = window.CNCRealtime && CNCRealtime.diagnostics();
          var offset = rt && rt.clockOffsetMs ? rt.clockOffsetMs : 0;
          var latency = Math.round(Date.now() + offset - item.capturedMs);
          stats.displayLatencyMs = latency;
          stats.displayLatencyMax = Math.max(stats.displayLatencyMax, latency);
          stats.latencySamples.push(latency);
          if (stats.latencySamples.length > 600) stats.latencySamples.shift();
        }
        if (objectUrl) URL.revokeObjectURL(objectUrl);
        objectUrl = next;
        rendering = false;
        paintNext();                       // a newer frame arrived meanwhile: show it, skip the rest
      };
      (img.decode ? img.decode() : Promise.resolve()).then(done, done);
    }

    function onFrame(bytes, capturedMs) {
      var now = performance.now();
      if (lastFrameAt) stats.receiveGapMs = Math.round(now - lastFrameAt);
      lastFrameAt = now;
      stats.frames += 1; fpsFrames += 1;
      if (now - fpsSince >= 1000) { stats.fps = Math.round(fpsFrames * 1000 / (now - fpsSince) * 10) / 10; fpsFrames = 0; fpsSince = now; }
      if (pending) stats.droppedInBrowser += 1;   // replaced before it was ever shown
      pending = { blob: new Blob([bytes], { type: "image/jpeg" }), receivedAt: now, capturedMs: capturedMs };
      paintNext();
    }

    function parse() {
      for (;;) {
        var end = indexOfHeaderEnd(buf);
        if (end < 0) return true;
        var header = decoder.decode(buf.subarray(0, end));
        var match = /content-length:\s*(\d+)/i.exec(header);
        if (!match) return false;                      // server without per-frame length
        var length = parseInt(match[1], 10), start = end + 4;
        if (buf.length < start + length) return true;  // wait for the rest of the frame
        var cap = /x-captured-ms:\s*(\d+)/i.exec(header);
        onFrame(buf.slice(start, start + length), cap ? parseInt(cap[1], 10) : 0);
        buf = buf.subarray(start + length);
        // drop the CRLF that follows the body before the next "--frame" line
        if (buf.length >= 2 && buf[0] === 13 && buf[1] === 10) buf = buf.subarray(2);
      }
    }

    function scheduleRetry() {
      if (stopped || retryTimer) return;
      stats.state = "reconnecting";
      retryTimer = setTimeout(function () { retryTimer = null; connect(); }, delay);
      delay = Math.min(delay * 2, RETRY_MAX_MS);
    }

    function connect() {
      if (stopped) return;
      if (controller) { try { controller.abort(); } catch (e) {} }   // never keep two connections open
      controller = new AbortController();
      var mine = controller;
      buf = new Uint8Array(0); lastByteAt = performance.now(); lastFrameAt = 0;
      fetch(url, { cache: "no-store", signal: mine.signal }).then(function (res) {
        if (!res.ok || !res.body) throw new Error("HTTP " + res.status);
        stats.state = "streaming"; delay = RETRY_MIN_MS;
        var reader = res.body.getReader();
        return (function pump() {
          return reader.read().then(function (r) {
            if (mine !== controller) return;
            if (r.done) throw new Error("stream ended");
            lastByteAt = performance.now();
            buf = concat(buf, r.value);
            if (!parse()) { mine.abort(); fallback(); return; }
            if (buf.length > 8 * 1024 * 1024) buf = new Uint8Array(0);   // safety: garbage, resync
            return pump();
          });
        })();
      }).catch(function () {
        if (mine !== controller || stopped) return;
        stats.reconnects += 1;
        scheduleRetry();
      });
    }

    watchdog = setInterval(function () {
      if (stopped || !controller) return;
      if (stats.state === "streaming" && performance.now() - lastByteAt > STALL_MS) {
        try { controller.abort(); } catch (e) {}
        stats.reconnects += 1;
        scheduleRetry();
      }
    }, 2000);

    function stop() {
      stopped = true;
      if (controller) { try { controller.abort(); } catch (e) {} }
      clearTimeout(retryTimer); clearInterval(watchdog);
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    }
    window.addEventListener("pagehide", stop);
    document.addEventListener("visibilitychange", function () {
      if (!document.hidden && !stopped && stats.state !== "streaming") { clearTimeout(retryTimer); retryTimer = null; delay = RETRY_MIN_MS; connect(); }
    });

    this.stats = function () { return stats; };
    this.latencyReport = function () {
      var xs = stats.latencySamples.slice().sort(function (a, b) { return a - b; });
      if (!xs.length) return null;
      return { samples: xs.length, p50: xs[Math.floor(xs.length * 0.5)], p95: xs[Math.floor(xs.length * 0.95)], max: xs[xs.length - 1] };
    };
    this.stop = stop;
    if (!window.fetch || !window.AbortController || !window.ReadableStream || !window.TextDecoder) fallback();
    else connect();
  }

  var views = [];
  function init() {
    document.querySelectorAll("img[data-live-src]").forEach(function (img) {
      if (!img.__live) { img.__live = new LiveView(img); views.push(img.__live); }
    });
  }
  window.CNCLive = {
    stats: function () { return views.length ? views[0].stats() : null; },
    latencyReport: function () { return views.length ? views[0].latencyReport() : null; },
    init: init
  };
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init); else init();
})();
