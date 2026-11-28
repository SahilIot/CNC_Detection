/* Real-time status client (WebSocket).
 *
 * One connection per page: a second <script> include or a re-run of page code
 * reuses window.CNCRealtime instead of opening another socket.
 *
 *   CNCRealtime.on("person_detection", msg => ...)   // one event type
 *   CNCRealtime.on("*", msg => ...)                  // everything
 *   CNCRealtime.onStatus((state, info) => ...)       // connected | reconnecting | disconnected
 *   CNCRealtime.requestSnapshot()
 *
 * On every (re)connect the server sends a full "snapshot" message first, so
 * the page can rebuild its state and never shows stale data after a drop.
 */
(function () {
  "use strict";
  if (window.CNCRealtime) return;

  var BACKOFF_MIN_MS = 1000;
  var BACKOFF_MAX_MS = 30000;
  var STALE_AFTER_MS = 45000;       // server heartbeats every 15 s; silence this long = dead link
  var DISCONNECTED_AFTER_ATTEMPTS = 4;

  var handlers = {};
  var statusHandlers = [];
  var socket = null;
  var state = "connecting";
  var info = { backend: true, backendReason: "", attempt: 0, nextRetryMs: 0 };
  var attempts = 0;
  var retryTimer = null;
  var neverOpened = 0;
  var lastMessageAt = 0;
  var pageClosing = false;
  var diag = { reconnects: 0, openedAt: 0, lastCloseCode: null, lastCloseReason: "", lastCloseAt: 0,
               rttMs: null, messages: 0, clockOffsetMs: null };
  var PING_EVERY_MS = 10000;

  var LABELS = { connected: "Connected", connecting: "Connecting…",
                 reconnecting: "Reconnecting…", disconnected: "Disconnected" };

  function paintIndicators() {
    var offlineBackend = state === "connected" && info.backend === false;
    var shown = offlineBackend ? "disconnected" : state;
    var label = offlineBackend ? "Disconnected" : LABELS[state];
    // Say WHICH link is down: browser <-> dashboard, or dashboard <-> backend (cameras are separate).
    var title = offlineBackend
      ? "Dashboard <-> backend link is down" + (info.backendReason ? " (" + info.backendReason + ")" : "") +
        ". The browser connection is fine; cameras keep running on the backend. Last known values are shown."
      : state === "connected" ? "Live updates are being pushed to this page"
      : "Browser <-> dashboard WebSocket is down" + (diag.lastCloseCode !== null ? " (last close code " + diag.lastCloseCode + ")" : "") +
        ". Retrying automatically; cameras and monitoring are not affected. Last known values are shown.";
    document.querySelectorAll("[data-rt-indicator]").forEach(function (el) {
      el.dataset.state = shown;
      el.title = title;
      var text = el.querySelector("[data-rt-label]");
      if (text) text.textContent = label;
    });
    if (document.body) {
      document.body.dataset.backend = offlineBackend ? "offline" : "online";
      // "off" = shown numbers may be older than the video; styles dim them (see realtime.css)
      document.body.dataset.live = (state === "connected" && !offlineBackend) ? "on" : "off";
    }
  }

  function setState(next) {
    if (next === state) { paintIndicators(); return; }
    state = next;
    paintIndicators();
    statusHandlers.slice().forEach(function (fn) { try { fn(state, info); } catch (e) { console.error(e); } });
  }

  function dispatch(message) {
    [message.type, "*"].forEach(function (key) {
      (handlers[key] || []).slice().forEach(function (fn) {
        try { fn(message); } catch (e) { console.error("realtime handler failed", e); }
      });
    });
  }

  function onMessage(event) {
    lastMessageAt = Date.now();
    diag.messages += 1;
    var message;
    try { message = JSON.parse(event.data); } catch (e) { return; }
    if (!message || !message.type) return;
    if (message.type === "snapshot") {
      info.backend = message.data ? message.data.backend_connected !== false : true;
      if (info.backend) info.backendReason = "";
      paintIndicators();
    } else if (message.type === "backend_status") {
      info.backend = !!(message.data && message.data.connected);
      info.backendReason = info.backend ? "" : ((message.data && message.data.reason) || "");
      paintIndicators();
    }
    if (message.type === "pong") {
      var sent = message.data && Number(message.data.client_time);
      if (sent) {
        diag.rttMs = Date.now() - sent;   // browser -> dashboard -> browser, same clock
        // NTP-style estimate of (server clock - browser clock), assuming a symmetric path.
        var serverMs = Date.parse(message.timestamp);
        if (serverMs) {
          var offset = serverMs - (sent + diag.rttMs / 2);
          diag.clockOffsetMs = diag.clockOffsetMs === null ? offset : diag.clockOffsetMs * 0.7 + offset * 0.3;
        }
      }
      return;
    }
    if (message.type === "heartbeat") return;
    dispatch(message);
  }

  function scheduleReconnect() {
    if (pageClosing || retryTimer) return;
    // Exponential backoff with jitter: 1s, 2s, 4s ... capped at 30s.
    var ceiling = Math.min(BACKOFF_MAX_MS, BACKOFF_MIN_MS * Math.pow(2, attempts));
    var delay = Math.round(ceiling / 2 + Math.random() * ceiling / 2);
    attempts += 1;
    info.attempt = attempts;
    info.nextRetryMs = delay;
    // Only real failed connection attempts decide this. navigator.onLine is NOT consulted: on a LAN
    // without internet (camera network) several browsers report "offline" while localhost works fine.
    setState(attempts >= DISCONNECTED_AFTER_ATTEMPTS ? "disconnected" : "reconnecting");
    retryTimer = setTimeout(function () { retryTimer = null; open(); }, delay);
  }

  function open() {
    if (pageClosing) return;
    if (socket && (socket.readyState === WebSocket.OPEN || socket.readyState === WebSocket.CONNECTING)) return;
    var url = (location.protocol === "https:" ? "wss://" : "ws://") + location.host + "/ws";
    var ws;
    try { ws = new WebSocket(url); } catch (e) { scheduleReconnect(); return; }
    socket = ws;
    var opened = false;
    ws.onopen = function () {
      if (socket !== ws) return;
      opened = true; neverOpened = 0;
      if (diag.openedAt) diag.reconnects += 1;   // not the first connection of this page
      diag.openedAt = Date.now();
      attempts = 0; info.attempt = 0; info.nextRetryMs = 0;
      lastMessageAt = Date.now();
      setState("connected");          // the server now sends a snapshot
    };
    ws.onmessage = function (event) { if (socket === ws) onMessage(event); };
    ws.onclose = function (event) {
      if (socket !== ws) return;
      ws.onopen = ws.onmessage = ws.onclose = ws.onerror = null;   // release the dead socket
      diag.lastCloseCode = event ? event.code : null;
      diag.lastCloseReason = event ? (event.reason || "") : "";
      diag.lastCloseAt = Date.now();
      if (window.console && opened) {
        console.info("[CNCRealtime] socket closed (code " + diag.lastCloseCode + ")" +
                     (diag.lastCloseReason ? ": " + diag.lastCloseReason : "") +
                     "; last message " + Math.round((Date.now() - lastMessageAt) / 1000) + " s earlier");
      }
      socket = null;
      if (!opened) {
        neverOpened += 1;
        if (neverOpened === 3 && window.console) {
          console.warn("[CNCRealtime] " + url + " was refused " + neverOpened + " times before opening. " +
            "If the server log shows 'WebSocket /ws 403', restart the dashboard and backend so they run the " +
            "current code; if the page is opened through a proxy/alias, set CNC_WS_ALLOWED_ORIGINS.");
        }
      }
      if (event && event.code === 1008) {
        // Policy refusal (origin not allowed): fast retries cannot succeed, so wait the maximum.
        attempts = Math.max(attempts, 5);
      }
      scheduleReconnect();
    };
    ws.onerror = function () { /* onclose follows and schedules the retry */ };
  }

  function reconnectNow() {
    if (pageClosing) return;
    if (socket && socket.readyState <= WebSocket.OPEN) return;
    if (retryTimer) { clearTimeout(retryTimer); retryTimer = null; }
    attempts = 0;
    open();
  }

  // Round-trip probe: also keeps the link measurably alive and feeds the diagnostics panel.
  setInterval(function () {
    if (socket && socket.readyState === WebSocket.OPEN) {
      try { socket.send(JSON.stringify({ type: "ping", t: Date.now() })); } catch (e) { /* closing */ }
    }
  }, PING_EVERY_MS);

  // Detect half-open links (laptop sleep, Wi-Fi switch) that never fire onclose.
  setInterval(function () {
    if (socket && socket.readyState === WebSocket.OPEN && Date.now() - lastMessageAt > STALE_AFTER_MS) {
      try { socket.close(); } catch (e) { /* ignore */ }
    }
  }, 10000);

  // The browser's online/offline flag is unreliable (it flickers on LAN-only networks and says nothing
  // about the dashboard). A healthy socket must never be closed because of it; real failures are caught by
  // the socket itself (close/error) and by the stale-link watchdog below.
  window.addEventListener("online", reconnectNow);
  window.addEventListener("offline", function () {
    if (window.console) console.info("[CNCRealtime] browser reported 'offline'; keeping the WebSocket (it closes by itself if the link is really down)");
  });
  document.addEventListener("visibilitychange", function () { if (!document.hidden) reconnectNow(); });
  // Close cleanly on navigation so the server frees the connection immediately;
  // reopen if the page comes back from the back/forward cache.
  window.addEventListener("pagehide", function () {
    pageClosing = true;
    if (retryTimer) { clearTimeout(retryTimer); retryTimer = null; }
    if (socket) { try { socket.close(1000); } catch (e) {} }
  });
  window.addEventListener("pageshow", function (event) {
    if (event.persisted) { pageClosing = false; reconnectNow(); }
  });

  window.CNCRealtime = {
    on: function (type, fn) { (handlers[type] = handlers[type] || []).push(fn); },
    onStatus: function (fn) { statusHandlers.push(fn); fn(state, info); },
    status: function () { return state; },
    requestSnapshot: function () {
      if (socket && socket.readyState === WebSocket.OPEN) socket.send(JSON.stringify({ type: "snapshot_request" }));
    },
    connect: open,
    diagnostics: function () {
      return { state: state, backendOnline: info.backend, reconnects: diag.reconnects,
               lastMessageAgoMs: lastMessageAt ? Date.now() - lastMessageAt : null,
               rttMs: diag.rttMs, clockOffsetMs: diag.clockOffsetMs, lastCloseCode: diag.lastCloseCode, lastCloseReason: diag.lastCloseReason,
               lastCloseAgoMs: diag.lastCloseAt ? Date.now() - diag.lastCloseAt : null,
               messages: diag.messages, attempt: info.attempt };
    }
  };

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", function () { paintIndicators(); open(); });
  } else {
    paintIndicators();
    open();
  }
})();
