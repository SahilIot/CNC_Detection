// Drives the REAL static/realtime.js with a scripted fake WebSocket and fake timers.
const fs = require("fs"), path = require("path"), assert = require("assert");
const source = fs.readFileSync(path.join(__dirname, "../../static/realtime.js"), "utf8");

function boot() {
  const sockets = [], handlers = {}, timers = [];
  let now = 1e6;
  const env = {
    sockets, handlers, timers,
    fire: (n, ev) => (handlers[n] || []).forEach(f => f(ev || {})),
    advance(ms) { // run due timers in order
      const end = now + ms;
      for (;;) {
        const due = timers.filter(t => !t.done && t.at <= end).sort((a, b) => a.at - b.at)[0];
        if (!due) break;
        now = due.at; due.fn();
        if (due.every) due.at += due.every; else due.done = true;
      }
      now = end;
    },
  };
  class FakeWS {
    constructor(url) { this.url = url; this.readyState = 0; this.sent = []; sockets.push(this); }
    send(d) { this.sent.push(d); }
    close(code) { this.readyState = 3; this.onclose && this.onclose({ code: code || 1005, reason: "" }); }
    open() { this.readyState = 1; this.onopen(); }
    msg(o) { this.onmessage({ data: JSON.stringify(o) }); }
    drop(code, reason) { this.readyState = 3; this.onclose({ code, reason: reason || "" }); }
  }
  FakeWS.CONNECTING = 0; FakeWS.OPEN = 1; FakeWS.CLOSED = 3;
  const g = {};
  g.window = g; g.WebSocket = FakeWS; g.navigator = { onLine: true };
  g.location = { protocol: "http:", host: "dash:8000" };
  g.document = { readyState: "complete", hidden: false, body: { dataset: {} }, querySelectorAll: () => [],
                 addEventListener: (n, f) => { (handlers["doc:" + n] = handlers["doc:" + n] || []).push(f); } };
  g.addEventListener = (n, f) => { (handlers[n] = handlers[n] || []).push(f); };
  g.setTimeout = (fn, ms) => { const t = { fn, at: now + ms, done: false }; timers.push(t); return t; };
  g.clearTimeout = t => { if (t) t.done = true; };
  g.setInterval = (fn, ms) => { const t = { fn, at: now + ms, every: ms, done: false }; timers.push(t); return t; };
  g.clearInterval = t => { if (t) t.done = true; };
  g.Date = class extends Date { static now() { return now; } };
  g.console = { info() {}, warn() {}, error() {}, log() {} };
  new Function(...Object.keys(g), source).call(g, ...Object.values(g));
  env.rt = g.CNCRealtime; env.navigator = g.navigator;
  env.states = []; env.rt.onStatus(s => env.states.push(s));
  return env;
}
const snapshot = { type: "snapshot", data: { cameras: {}, backend_connected: true } };
const tests = {
  "healthy socket survives browser 'offline' event"() {
    const e = boot(); e.sockets[0].open(); e.sockets[0].msg(snapshot);
    e.fire("offline");
    assert.strictEqual(e.sockets.length, 1); assert.strictEqual(e.rt.status(), "connected");
  },
  "navigator.onLine=false does not mark a single real drop as disconnected"() {
    const e = boot(); e.sockets[0].open(); e.sockets[0].msg(snapshot);
    e.navigator.onLine = false;          // LAN without internet: the flag lies
    e.sockets[0].drop(1006);
    assert.strictEqual(e.rt.status(), "reconnecting");
  },
  "four consecutive failed attempts => disconnected, then recovers automatically with a fresh snapshot"() {
    const e = boot();
    for (let i = 0; i < 4; i++) { e.sockets[e.sockets.length - 1].drop(1006); e.advance(31000); }
    assert.ok(e.states.includes("disconnected"), e.states.join());
    const s = e.sockets[e.sockets.length - 1]; s.open(); s.msg(snapshot);
    assert.strictEqual(e.rt.status(), "connected");
  },
  "never more than one live socket and one retry timer while the server is down"() {
    const e = boot();
    for (let i = 0; i < 6; i++) {
      e.fire("online"); e.fire("doc:visibilitychange");        // events that call reconnectNow
      const live = e.sockets.filter(s => s.readyState < 2).length;
      assert.ok(live <= 1, "live sockets: " + live);
      e.sockets[e.sockets.length - 1].drop(1006); e.advance(31000);
    }
    assert.ok(e.timers.filter(t => !t.done && !t.every).length <= 1);
  },
  "no new data for a while does not drop a healthy connection (only a silent 45 s+ link does)"() {
    const e = boot(); e.sockets[0].open(); e.sockets[0].msg(snapshot);
    e.advance(30000);                   // quiet but < stale limit: no closes
    assert.strictEqual(e.rt.status(), "connected");
    e.sockets[0].msg({ type: "heartbeat", data: {} }); e.advance(30000);
    assert.strictEqual(e.rt.status(), "connected");
  },
  "silent dead link (no messages for >45 s) is detected and reconnected"() {
    const e = boot(); e.sockets[0].open(); e.sockets[0].msg(snapshot);
    e.advance(60000);
    assert.ok(e.states.includes("reconnecting"), e.states.join());
  },
  "backend_status false keeps the socket and reports the reason"() {
    const e = boot(); e.sockets[0].open(); e.sockets[0].msg(snapshot);
    e.sockets[0].msg({ type: "backend_status", data: { connected: false, reason: "ConnectionRefusedError" } });
    assert.strictEqual(e.rt.status(), "connected"); assert.strictEqual(e.sockets.length, 1);
    assert.strictEqual(e.rt.diagnostics().backendOnline, false);
    e.sockets[0].msg(snapshot); assert.strictEqual(e.rt.diagnostics().backendOnline, true);
  },
  "origin refusal (1008) backs off instead of looping"() {
    const e = boot(); e.sockets[0].open(); e.sockets[0].drop(1008, "origin not allowed");
    e.advance(5000); assert.strictEqual(e.sockets.length, 1);
  },
};
let failed = 0;
for (const [name, fn] of Object.entries(tests)) {
  try { fn(); console.log("ok   " + name); } catch (err) { failed++; console.log("FAIL " + name + "\n     " + err.message); }
}
process.exit(failed ? 1 : 0);
