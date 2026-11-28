/* AI Model Management page (continuous learning). No framework; talks to
   /ai-models/api/* which the dashboard proxies to the backend /learning/*. */
(() => {
  "use strict";

  // ---------------------------------------------------------------- helpers
  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
  const TASKS = ["person", "phone", "pose"];
  const TASK_LABEL = { person: "Person detection", phone: "Phone detection", pose: "Pose / people" };
  const TRIGGER_LABEL = {
    low_person_confidence: "Low person confidence", uncertain_phone: "Uncertain phone detection",
    unreliable_pose: "Unreliable pose keypoints", partially_visible: "Person partly out of frame",
    occlusion: "Overlapping people (occlusion)", tracking_inconsistent: "Tracking inconsistent",
    lighting_change: "Lighting change", unusual_box_shape: "Unusual pose / box shape",
  };
  const CAMERA_NAMES = window.CAMERA_NAMES || {};

  const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const camName = (id) => (CAMERA_NAMES[id] ? `${CAMERA_NAMES[id]} (${id})` : id);
  const fmtBytes = (b) => {
    if (b == null) return "–";
    const u = ["B", "KB", "MB", "GB", "TB"]; let i = 0; let n = Number(b);
    while (n >= 1024 && i < u.length - 1) { n /= 1024; i++; }
    return `${n.toFixed(i ? 1 : 0)} ${u[i]}`;
  };
  const fmtDate = (s) => {
    if (!s) return "–";
    const d = new Date(s);
    return isNaN(d) ? esc(s) : d.toLocaleString();
  };
  const num = (v, d = 3) => (v == null || isNaN(v) ? "–" : Number(v).toFixed(d));
  const badge = (state, label) => `<span class="badge ${esc(state)}">${esc(label || state)}</span>`;

  function store(key, value) {
    try { if (value === undefined) return localStorage.getItem(key); localStorage.setItem(key, value); } catch (_) { return null; }
    return null;
  }

  const actorInput = $("#actor-name");
  actorInput.value = store("cl_actor") || "";
  actorInput.addEventListener("change", () => store("cl_actor", actorInput.value.trim()));
  function actor() {
    const name = actorInput.value.trim();
    if (!name) {
      toast("Enter your name at the top of the page first; it is recorded in the audit log.", true);
      actorInput.focus();
      throw new Error("no-actor");
    }
    store("cl_actor", name);
    return name;
  }

  async function api(path, { method = "GET", body, raw = false } = {}) {
    const headers = {};
    if (method !== "GET") {
      headers["X-Requested-With"] = "fetch";
      headers["Content-Type"] = "application/json";
      headers["X-Admin-User"] = actor();
    } else if (actorInput.value.trim()) {
      headers["X-Admin-User"] = actorInput.value.trim();
    }
    const res = await fetch(`/ai-models/api/${path}`, { method, headers, body: body === undefined ? undefined : JSON.stringify(body), cache: "no-store" });
    if (raw) return res;
    const text = await res.text();
    let data = null;
    try { data = text ? JSON.parse(text) : null; } catch (_) { data = text; }
    if (!res.ok) {
      const msg = (data && data.detail) || `${res.status} ${res.statusText}`;
      throw new Error(typeof msg === "string" ? msg : JSON.stringify(msg));
    }
    return data;
  }

  function toast(message, isError = false) {
    const el = document.createElement("div");
    el.textContent = message;
    if (isError) el.className = "error";
    $("#toast").appendChild(el);
    setTimeout(() => el.remove(), isError ? 8000 : 4000);
  }

  async function guarded(fn) {
    try { return await fn(); } catch (err) {
      if (err.message !== "no-actor") toast(err.message, true);
      return undefined;
    }
  }

  const dialog = $("#confirm-dialog");
  function confirmAction({ title, text, reason = false, reasonRequired = false, live = false, okLabel = "Confirm" }) {
    $("#confirm-title").textContent = title;
    $("#confirm-text").textContent = text;
    $("#confirm-reason-wrap").hidden = !reason;
    $("#confirm-reason").value = "";
    $("#confirm-live-wrap").hidden = !live;
    $("#confirm-live").checked = true;
    $("#confirm-ok").textContent = okLabel;
    return new Promise((resolve) => {
      dialog.onclose = () => {
        const ok = dialog.returnValue === "ok";
        const reasonText = $("#confirm-reason").value.trim();
        if (ok && reasonRequired && !reasonText) { toast("A reason is required.", true); resolve(null); return; }
        resolve(ok ? { reason: reasonText || null, live: $("#confirm-live").checked } : null);
      };
      dialog.returnValue = "";
      dialog.showModal();
    });
  }

  // ---------------------------------------------------------------- tabs
  let currentTab = "overview";
  const loaders = {};
  function showTab(name) {
    currentTab = name;
    $$(".tabs [data-tab]").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.tab === name)));
    $$(".tab-panel").forEach((p) => { p.hidden = p.id !== `tab-${name}`; });
    store("cl_tab", name);
    if (loaders[name]) guarded(loaders[name]);
  }
  $$(".tabs [data-tab]").forEach((b) => b.addEventListener("click", () => showTab(b.dataset.tab)));

  // ---------------------------------------------------------------- A. overview
  // full=false (periodic refresh) leaves the camera settings table alone so
  // values being typed are not overwritten.
  loaders.overview = async (full = true) => {
    const [ov, camSettings] = await Promise.all([api("overview"), full ? api("cameras") : Promise.resolve(null)]);
    const c = ov.collection || {};
    const pct = c.storage_limit_bytes ? Math.round((100 * c.storage_bytes) / c.storage_limit_bytes) : null;
    const card = (value, label, cls = "") => `<div class="stat-card ${cls}"><div><div class="stat-value">${esc(value)}</div><div class="stat-label">${esc(label)}</div></div></div>`;
    $("#ov-stats").innerHTML = [
      card(c.total ?? 0, "Collected images"), card(c.today ?? 0, "Collected today"),
      card(c.pending ?? 0, "Awaiting review", c.pending ? "warn" : ""), card(c.approved ?? 0, "Approved", "ok"),
      card(c.rejected ?? 0, "Rejected"), card(`${fmtBytes(c.storage_bytes)}${pct != null ? ` (${pct}%)` : ""}`, `Storage of ${fmtBytes(c.storage_limit_bytes)}`),
    ].join("");

    if (full) renderCameraTable(c, camSettings, ov.settings);
    renderTriggersAndModels(c, ov);
  };

  function renderCameraTable(c, camSettings, appSettings) {
    const settings = Object.fromEntries((camSettings || []).map((s) => [s.camera_id, s]));
    const rows = Object.fromEntries((c.per_camera || []).map((r) => [r.camera_id, r]));
    const ids = [...new Set([...Object.keys(CAMERA_NAMES), ...Object.keys(rows), ...Object.keys(settings)])].sort();
    $("#ov-cameras").innerHTML = ids.length ? ids.map((id) => {
      const r = rows[id] || {}; const s = settings[id] || {};
      const enabled = s.collection_enabled === undefined ? true : Boolean(s.collection_enabled);
      return `<tr data-camera="${esc(id)}">
        <td>${esc(camName(id))}</td><td class="num">${r.total || 0}</td><td class="num">${r.pending || 0}</td>
        <td class="num">${r.approved || 0}</td><td class="num">${r.uncertain || 0}</td><td class="num">${fmtBytes(r.bytes || 0)}</td>
        <td><input type="checkbox" data-f="collection_enabled" ${enabled ? "checked" : ""} aria-label="Collect from ${esc(id)}"></td>
        <td><input type="number" min="0" step="5" data-f="routine_interval" value="${s.routine_interval ?? ""}" placeholder="${appSettings.routine_sample_interval}" style="width:80px"></td>
        <td><input type="number" min="0" data-f="max_per_hour" value="${s.max_per_hour ?? ""}" placeholder="${appSettings.max_images_per_camera_per_hour}" style="width:70px"></td>
        <td><button class="secondary btn-sm" data-save-camera>Save</button></td></tr>`;
    }).join("") : `<tr><td colspan="10" class="muted">No cameras yet.</td></tr>`;
  }

  function renderTriggersAndModels(c, ov) {
    const trig = Object.entries(c.uncertainty_triggers || {}).sort((a, b) => b[1] - a[1]);
    const maxT = Math.max(1, ...trig.map((t) => t[1]));
    $("#ov-triggers").innerHTML = trig.length ? trig.map(([k, v]) => `
      <div style="margin:6px 0"><div class="row" style="justify-content:space-between"><span>${esc(TRIGGER_LABEL[k] || k)}</span><span class="muted-sm">${v}</span></div>
      <div class="progress"><span style="width:${(100 * v) / maxT}%"></span></div></div>`).join("") : `<p class="muted">No uncertain frames collected yet.</p>`;

    $("#ov-models").innerHTML = TASKS.map((t) => {
      const p = ov.production[t];
      const note = t === "person" ? `<div class="muted-sm">Not used by live monitoring (people come from the pose model).</div>` : "";
      return `<div style="margin-bottom:8px"><b>${TASK_LABEL[t]}</b> &middot; ${p ? `v${p.version} ${badge("production", "Active")} <span class="muted-sm">${esc((p.path || "").split("/").pop())}</span>` : `<span class="muted">not configured</span>`}${note}</div>`;
    }).join("");
    const st = ov.settings;
    $("#ov-settings").textContent = `Collection ${c.enabled ? "on" : "off"} · routine every ${st.routine_sample_interval}s · max ${st.max_images_per_camera_per_hour}/camera/hour · queue ${c.queue_size ?? 0}`;
  }

  $("#ov-cameras").addEventListener("click", (e) => {
    const btn = e.target.closest("[data-save-camera]");
    if (!btn) return;
    const tr = btn.closest("tr");
    const get = (f) => $(`[data-f="${f}"]`, tr);
    guarded(async () => {
      await api(`cameras/${encodeURIComponent(tr.dataset.camera)}`, { method: "POST", body: {
        collection_enabled: get("collection_enabled").checked,
        routine_interval: get("routine_interval").value === "" ? 0 : Number(get("routine_interval").value),
        max_per_hour: get("max_per_hour").value === "" ? 0 : Number(get("max_per_hour").value),
      } });
      toast(`Saved collection settings for ${camName(tr.dataset.camera)}`);
    });
  });
  $("#run-retention").addEventListener("click", () => guarded(async () => {
    const ok = await confirmAction({ title: "Apply retention policy", text: "Delete collected images older than the configured retention periods? Approved images are kept unless RETENTION_APPROVED_DAYS is set. Dataset versions keep their own copies.", okLabel: "Delete old images" });
    if (!ok) return;
    const res = await api("retention/run", { method: "POST" });
    toast(`Retention removed: ${Object.entries(res).map(([k, v]) => `${v} ${k}`).join(", ")}`);
    loaders.overview();
  }));

  // ---------------------------------------------------------------- B. review list
  const review = { items: [], total: 0, offset: 0, limit: 48, index: -1 };
  const filterForm = $("#review-filters");
  function filters() {
    const params = new URLSearchParams();
    $$("select, input", filterForm).forEach((el) => { if (el.name && el.value) params.set(el.name, el.value); });
    params.set("limit", review.limit); params.set("offset", review.offset);
    return params;
  }
  loaders.review = async () => {
    const data = await api(`images?${filters()}`);
    review.items = data.items; review.total = data.total;
    const camSel = $('select[name="camera_id"]', filterForm);
    const current = camSel.value;
    camSel.innerHTML = `<option value="">All cameras</option>` + data.cameras.map((c) => `<option value="${esc(c)}">${esc(camName(c))}</option>`).join("");
    camSel.value = current;
    $("#review-count").textContent = `${data.total} image(s) · showing ${data.total ? review.offset + 1 : 0}–${review.offset + data.items.length}`;
    $("#thumbs").innerHTML = data.items.length ? data.items.map((it, i) => `
      <div class="thumb${editor.image && editor.image.id === it.id ? " selected" : ""}" data-index="${i}" tabindex="0" role="button" aria-label="Open image ${it.id}">
        <img loading="lazy" src="/ai-models/api/images/${it.id}/file" alt="">
        <div class="meta">
          <label onclick="event.stopPropagation()"><input type="checkbox" data-check="${it.id}"> #${it.id} ${badge(it.status)}</label>
          <span>${esc(camName(it.camera_id))}</span>
          <span class="muted-sm">${fmtDate(it.captured_at)} · ${esc(it.reason)}</span>
          <span class="muted-sm">${it.n_person} people · ${it.n_phone} phones · ${it.n_pose} poses</span>
        </div></div>`).join("") : `<p class="muted">No images match these filters.</p>`;
  };
  $("#review-load").addEventListener("click", () => { review.offset = 0; guarded(loaders.review); });
  $("#review-next").addEventListener("click", () => { if (review.offset + review.limit < review.total) { review.offset += review.limit; guarded(loaders.review); } });
  $("#review-prev").addEventListener("click", () => { review.offset = Math.max(0, review.offset - review.limit); guarded(loaders.review); });
  $("#thumbs").addEventListener("click", (e) => {
    const t = e.target.closest(".thumb");
    if (t && !e.target.closest("label")) openEditor(Number(t.dataset.index));
  });
  $("#thumbs").addEventListener("keydown", (e) => {
    const t = e.target.closest(".thumb");
    if (t && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); openEditor(Number(t.dataset.index)); }
  });
  async function bulk(action) {
    const ids = $$("[data-check]:checked").map((c) => Number(c.dataset.check));
    if (!ids.length) return toast("Tick the images first.", true);
    const ok = await confirmAction({ title: `${action === "approve" ? "Approve" : "Reject"} ${ids.length} image(s)`, text: action === "approve" ? "Approve these images with their current annotations? Only do this if you have checked them." : "Reject these images? They will not be used for training.", reason: true });
    if (!ok) return;
    const res = await api("images-bulk", { method: "POST", body: { image_ids: ids, action, note: ok.reason } });
    toast(`${res.done.length} done${Object.keys(res.errors).length ? `, ${Object.keys(res.errors).length} skipped` : ""}`);
    loaders.review();
  }
  $("#bulk-approve").addEventListener("click", () => guarded(() => bulk("approve")));
  $("#bulk-reject").addEventListener("click", () => guarded(() => bulk("reject")));

  // ---------------------------------------------------------------- B. editor
  const canvas = $("#editor-canvas");
  const ctx = canvas.getContext("2d");
  const SKELETON = [[15, 13], [13, 11], [16, 14], [14, 12], [11, 12], [5, 11], [6, 12], [5, 6], [5, 7], [6, 8], [7, 9], [8, 10], [1, 2], [0, 1], [0, 2], [1, 3], [2, 4], [3, 5], [4, 6]];
  const KP_TEMPLATE = [[.5, .08], [.54, .06], [.46, .06], [.58, .08], [.42, .08], [.66, .22], [.34, .22], [.72, .38], [.28, .38], [.74, .52], [.26, .52], [.6, .55], [.4, .55], [.6, .75], [.4, .75], [.6, .95], [.4, .95]];
  const COLORS = { person: "#3b82f6", phone: "#f59e0b" };
  const editor = { image: null, img: new Image(), items: [], selected: -1, tool: "select", drag: null, dirty: false, layers: { person: true, phone: true, pose: true } };

  const iou = (a, b) => {
    const w = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
    const h = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
    const inter = w * h; const ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
    return ua > 0 ? inter / ua : 0;
  };

  function itemsFromAnnotations(anns) {
    const people = anns.filter((a) => a.task === "person").map((a) => ({ kind: "person", box: [a.x1, a.y1, a.x2, a.y2], keypoints: null, source: a.source, kpSource: null, confidence: a.confidence, model_version: a.model_version }));
    for (const pose of anns.filter((a) => a.task === "pose")) {
      const box = [pose.x1, pose.y1, pose.x2, pose.y2];
      let best = null; let bestIou = 0.85;
      for (const p of people) { if (!p.keypoints) { const v = iou(p.box, box); if (v > bestIou) { best = p; bestIou = v; } } }
      if (best) { best.keypoints = pose.keypoints.map((k) => [...k]); best.kpSource = pose.source; }
      else people.push({ kind: "person", box, keypoints: pose.keypoints.map((k) => [...k]), source: pose.source, kpSource: pose.source, confidence: pose.confidence, model_version: pose.model_version });
    }
    const phones = anns.filter((a) => a.task === "phone").map((a) => ({ kind: "phone", box: [a.x1, a.y1, a.x2, a.y2], class_id: a.class_id, source: a.source, confidence: a.confidence, model_version: a.model_version }));
    return [...people, ...phones];
  }

  function annotationsFromItems() {
    const out = [];
    for (const it of editor.items) {
      const box = it.box.map((v) => Math.round(v * 10) / 10);
      if (it.kind === "phone") {
        out.push({ task: "phone", box, class_id: it.class_id, source: it.source, confidence: it.confidence, model_version: it.model_version });
        continue;
      }
      out.push({ task: "person", box, source: it.source, confidence: it.confidence, model_version: it.model_version });
      if (it.keypoints) out.push({ task: "pose", box, keypoints: it.keypoints, source: it.kpSource || "human", confidence: it.confidence, model_version: it.model_version });
    }
    return out;
  }

  async function openEditor(index) {
    if (editor.dirty && !window.confirm("Discard unsaved annotation changes?")) return;
    const it = review.items[index];
    if (!it) return;
    review.index = index;
    const image = await guarded(() => api(`images/${it.id}`));
    if (!image) return;
    editor.image = image;
    editor.items = itemsFromAnnotations(image.annotations);
    editor.selected = -1; editor.dirty = false; setTool("select");
    $("#editor-panel").hidden = false;
    $("#editor-title").textContent = `Image #${image.id} · ${camName(image.camera_id)}`;
    $("#editor-sub").textContent = `${fmtDate(image.captured_at)} · ${image.width}×${image.height} · ${image.reason}${image.triggers.length ? ` (${image.triggers.map((t) => TRIGGER_LABEL[t] || t).join(", ")})` : ""}`;
    $("#editor-status").innerHTML = `${badge(image.status)} <span class="muted-sm">sharpness ${num(image.blur, 0)} · brightness ${num(image.brightness, 0)} · ${esc(image.lighting || "")}</span>`;
    $("#editor-history").innerHTML = image.history.length ? "History: " + image.history.map((h) => `${esc(h.action)} by ${esc(h.actor)} ${fmtDate(h.created_at)}${h.note ? ` – “${esc(h.note)}”` : ""}`).join("<br>") : "";
    $("#review-note").value = "";
    const pending = image.status === "pending";
    $("#save-ann").hidden = !pending; $("#approve-img").hidden = !pending; $("#reject-img").hidden = !pending;
    $("#reannotate").disabled = !pending; $("#reopen-img").hidden = pending || image.status === "corrupt";
    editor.img.onload = () => { canvas.width = editor.img.naturalWidth; canvas.height = editor.img.naturalHeight; draw(); };
    editor.img.onerror = () => toast("Image could not be loaded (it may be corrupt).", true);
    editor.img.src = `/ai-models/api/images/${image.id}/file`;
    $$(".thumb").forEach((t) => t.classList.toggle("selected", Number(t.dataset.index) === index));
    renderList();
    $("#editor-panel").scrollIntoView({ behavior: "smooth", block: "start" });
  }

  const editable = () => editor.image && editor.image.status === "pending";
  const scale = () => canvas.width / Math.max(1, canvas.getBoundingClientRect().width);

  function draw() {
    if (!editor.img.complete || !canvas.width) return;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(editor.img, 0, 0);
    const s = scale(); const lw = 2 * s;
    editor.items.forEach((it, i) => {
      if (!editor.layers[it.kind]) return;
      const [x1, y1, x2, y2] = it.box; const sel = i === editor.selected;
      ctx.lineWidth = sel ? lw * 1.8 : lw;
      ctx.strokeStyle = sel ? "#22d3ee" : COLORS[it.kind];
      ctx.setLineDash(it.source === "model" ? [6 * s, 4 * s] : []);
      ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
      ctx.setLineDash([]);
      ctx.font = `${12 * s}px sans-serif`; ctx.fillStyle = ctx.strokeStyle;
      const conf = it.confidence != null && it.source === "model" ? ` ${(it.confidence * 100).toFixed(0)}%` : "";
      ctx.fillText(`${it.kind}${conf}`, x1 + 3 * s, Math.max(12 * s, y1 - 4 * s));
      if (sel && editable()) for (const [hx, hy] of corners(it.box)) { ctx.fillStyle = "#22d3ee"; ctx.fillRect(hx - 4 * s, hy - 4 * s, 8 * s, 8 * s); }
      if (it.kind === "person" && it.keypoints && editor.layers.pose) {
        ctx.strokeStyle = "rgba(34,211,238,.8)"; ctx.lineWidth = 1.5 * s;
        for (const [a, b] of SKELETON) {
          const p = it.keypoints[a]; const q = it.keypoints[b];
          if (p && q && p[2] > 0 && q[2] > 0) { ctx.beginPath(); ctx.moveTo(p[0], p[1]); ctx.lineTo(q[0], q[1]); ctx.stroke(); }
        }
        it.keypoints.forEach((k) => {
          if (k[2] === 0 && !sel) return;
          ctx.beginPath(); ctx.arc(k[0], k[1], 4 * s, 0, Math.PI * 2);
          if (k[2] === 2) { ctx.fillStyle = "#22c55e"; ctx.fill(); }
          else if (k[2] === 1) { ctx.strokeStyle = "#fcd34d"; ctx.lineWidth = 2 * s; ctx.stroke(); }
          else { ctx.strokeStyle = "rgba(148,163,184,.7)"; ctx.lineWidth = 1 * s; ctx.stroke(); }
        });
      }
    });
    if (editor.drag && editor.drag.type === "new") {
      const d = editor.drag; ctx.strokeStyle = COLORS[editor.tool]; ctx.lineWidth = lw;
      ctx.strokeRect(d.x0, d.y0, d.x - d.x0, d.y - d.y0);
    }
  }
  const corners = (b) => [[b[0], b[1]], [b[2], b[1]], [b[0], b[3]], [b[2], b[3]]];

  function renderList() {
    $("#ann-list").innerHTML = editor.items.length ? editor.items.map((it, i) => `
      <div class="ann-item${i === editor.selected ? " selected" : ""}" data-i="${i}">
        <span><span class="swatch" style="background:${COLORS[it.kind]}"></span>${it.kind}${it.kind === "person" && it.keypoints ? " + keypoints" : ""}
        <span class="muted-sm">${it.source === "model" ? `AI ${it.confidence != null ? (it.confidence * 100).toFixed(0) + "%" : ""}` : "edited"}</span></span>
        ${editable() ? `<button class="delete-button btn-sm" data-del="${i}" aria-label="Remove">✕</button>` : ""}
      </div>`).join("") : `<p class="muted-sm">No annotations – approving marks this as an image with no people or phones.</p>`;
  }
  $("#ann-list").addEventListener("click", (e) => {
    const del = e.target.closest("[data-del]");
    if (del) { removeItem(Number(del.dataset.del)); return; }
    const row = e.target.closest("[data-i]");
    if (row) { editor.selected = Number(row.dataset.i); draw(); renderList(); }
  });
  function removeItem(i) {
    if (!editable() || i < 0) return;
    editor.items.splice(i, 1); editor.selected = -1; editor.dirty = true; draw(); renderList();
  }
  function touch(it, keypoints = false) { if (keypoints) it.kpSource = "human"; else it.source = "human"; editor.dirty = true; }

  function setTool(tool) {
    editor.tool = tool;
    $$("[data-tool]").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.tool === tool)));
  }
  $$("[data-tool]").forEach((b) => b.addEventListener("click", () => setTool(b.dataset.tool)));
  $$("[data-layer]").forEach((c) => c.addEventListener("change", () => { editor.layers[c.dataset.layer] = c.checked; draw(); }));

  function point(e) {
    const r = canvas.getBoundingClientRect();
    return [(e.clientX - r.left) * (canvas.width / r.width), (e.clientY - r.top) * (canvas.height / r.height)];
  }
  function hitKeypoint(x, y) {
    const rad = 8 * scale();
    const order = editor.selected >= 0 ? [editor.selected, ...editor.items.keys()] : [...editor.items.keys()];
    for (const i of order) {
      const it = editor.items[i];
      if (!it || it.kind !== "person" || !it.keypoints || !editor.layers.pose) continue;
      for (let k = 0; k < it.keypoints.length; k++) {
        const kp = it.keypoints[k];
        if ((kp[2] > 0 || i === editor.selected) && Math.hypot(kp[0] - x, kp[1] - y) <= rad) return { i, k };
      }
    }
    return null;
  }
  function hitBox(x, y) {
    let best = -1; let bestArea = Infinity;
    editor.items.forEach((it, i) => {
      if (!editor.layers[it.kind]) return;
      const [x1, y1, x2, y2] = it.box;
      if (x >= x1 && x <= x2 && y >= y1 && y <= y2) { const a = (x2 - x1) * (y2 - y1); if (a < bestArea) { best = i; bestArea = a; } }
    });
    return best;
  }

  canvas.addEventListener("pointerdown", (e) => {
    if (!editable() || e.button !== 0) return;
    const [x, y] = point(e);
    canvas.setPointerCapture(e.pointerId);
    if (editor.tool !== "select") { editor.drag = { type: "new", x0: x, y0: y, x, y }; return; }
    const kp = hitKeypoint(x, y);
    if (kp) { editor.selected = kp.i; editor.drag = { type: "kp", ...kp }; renderList(); draw(); return; }
    if (editor.selected >= 0) {
      const it = editor.items[editor.selected]; const rad = 8 * scale();
      const c = corners(it.box).findIndex(([hx, hy]) => Math.hypot(hx - x, hy - y) <= rad);
      if (c >= 0) { editor.drag = { type: "resize", corner: c }; return; }
    }
    const i = hitBox(x, y);
    editor.selected = i;
    editor.drag = i >= 0 ? { type: "move", x, y } : null;
    renderList(); draw();
  });
  canvas.addEventListener("pointermove", (e) => {
    const d = editor.drag; if (!d) return;
    const [x, y] = point(e).map((v, idx) => Math.max(0, Math.min(idx ? canvas.height : canvas.width, v)));
    if (d.type === "new") { d.x = x; d.y = y; }
    else if (d.type === "kp") { const kp = editor.items[d.i].keypoints[d.k]; kp[0] = x; kp[1] = y; if (kp[2] === 0) kp[2] = 2; touch(editor.items[d.i], true); }
    else if (d.type === "move") {
      const it = editor.items[editor.selected]; const dx = x - d.x; const dy = y - d.y;
      it.box = [it.box[0] + dx, it.box[1] + dy, it.box[2] + dx, it.box[3] + dy];
      if (it.keypoints) it.keypoints.forEach((k) => { if (k[2] > 0) { k[0] += dx; k[1] += dy; } });
      d.x = x; d.y = y; touch(it);
    } else if (d.type === "resize") {
      const it = editor.items[editor.selected]; const b = it.box;
      if (d.corner === 0 || d.corner === 2) b[0] = x; else b[2] = x;
      if (d.corner === 0 || d.corner === 1) b[1] = y; else b[3] = y;
      touch(it);
    }
    draw();
  });
  canvas.addEventListener("pointerup", () => {
    const d = editor.drag; editor.drag = null;
    if (!d) return;
    if (d.type === "new") {
      const box = [Math.min(d.x0, d.x), Math.min(d.y0, d.y), Math.max(d.x0, d.x), Math.max(d.y0, d.y)];
      if (box[2] - box[0] > 4 && box[3] - box[1] > 4) {
        editor.items.push(editor.tool === "phone" ? { kind: "phone", box, source: "human" } : { kind: "person", box, keypoints: null, source: "human" });
        editor.selected = editor.items.length - 1; editor.dirty = true;
      }
      setTool("select");
    } else if (d.type === "resize") {
      const it = editor.items[editor.selected]; const b = it.box;
      it.box = [Math.min(b[0], b[2]), Math.min(b[1], b[3]), Math.max(b[0], b[2]), Math.max(b[1], b[3])];
    }
    renderList(); draw();
  });
  canvas.addEventListener("dblclick", (e) => {
    if (!editable()) return;
    const [x, y] = point(e); const kp = hitKeypoint(x, y);
    if (!kp) return;
    const k = editor.items[kp.i].keypoints[kp.k];
    k[2] = k[2] === 2 ? 1 : k[2] === 1 ? 0 : 2;
    touch(editor.items[kp.i], true); draw();
  });
  window.addEventListener("resize", draw);

  $("#add-keypoints").addEventListener("click", () => {
    const it = editor.items[editor.selected];
    if (!editable() || !it || it.kind !== "person") return toast("Select a person box first.", true);
    if (it.keypoints) return toast("This person already has keypoints.", true);
    const [x1, y1, x2, y2] = it.box;
    it.keypoints = KP_TEMPLATE.map(([fx, fy]) => [x1 + fx * (x2 - x1), y1 + fy * (y2 - y1), 2, null]);
    touch(it, true); renderList(); draw();
    toast("Template added – drag each keypoint onto the person; double-click hidden ones to mark them occluded or unlabelled.");
  });
  $("#remove-keypoints").addEventListener("click", () => {
    const it = editor.items[editor.selected];
    if (!editable() || !it || !it.keypoints) return;
    it.keypoints = null; editor.dirty = true; renderList(); draw();
  });

  async function save() {
    if (!editor.dirty) return true;
    const image = await api(`images/${editor.image.id}/annotations`, { method: "PUT", body: { annotations: annotationsFromItems() } });
    editor.image = image; editor.items = itemsFromAnnotations(image.annotations); editor.dirty = false;
    renderList(); draw();
    return true;
  }
  async function decide(action) {
    if (action === "approve" && editor.dirty) await save();
    await api(`images/${editor.image.id}/${action}`, { method: "POST", body: { note: $("#review-note").value.trim() || null } });
    editor.dirty = false;
    toast(`Image #${editor.image.id} ${action === "reopen" ? "reopened" : action + "d"}`);
    const index = review.index;
    await loaders.review();
    if (action === "reopen") { const i = review.items.findIndex((x) => x.id === editor.image.id); if (i >= 0) openEditor(i); }
    else if (review.items.length) openEditor(Math.min(index, review.items.length - 1));
    else $("#editor-panel").hidden = true;
  }
  $("#save-ann").addEventListener("click", () => guarded(async () => { await save(); toast("Annotations saved"); }));
  $("#approve-img").addEventListener("click", () => guarded(() => decide("approve")));
  $("#reject-img").addEventListener("click", () => guarded(() => decide("reject")));
  $("#reopen-img").addEventListener("click", () => guarded(() => decide("reopen")));
  $("#reannotate").addEventListener("click", () => guarded(async () => {
    if (editor.dirty) await save();
    const btn = $("#reannotate"); btn.disabled = true; btn.textContent = "Running models…";
    try {
      const image = await api(`images/${editor.image.id}/reannotate/run`, { method: "POST", body: { tasks: TASKS } });
      editor.image = image; editor.items = itemsFromAnnotations(image.annotations); renderList(); draw();
      toast("AI suggestions refreshed with the production models");
    } finally { btn.disabled = false; btn.textContent = "Re-run AI suggestions"; }
  }));
  $("#editor-close").addEventListener("click", () => { if (!editor.dirty || window.confirm("Discard unsaved changes?")) { editor.dirty = false; $("#editor-panel").hidden = true; } });
  $("#editor-next").addEventListener("click", () => openEditor(review.index + 1));
  $("#editor-prev").addEventListener("click", () => openEditor(review.index - 1));
  document.addEventListener("keydown", (e) => {
    if (currentTab !== "review" || $("#editor-panel").hidden || dialog.open) return;
    if (e.target.matches("input, textarea, select")) return;
    const k = e.key.toLowerCase();
    if ((k === "delete" || k === "backspace") && editor.selected >= 0) { e.preventDefault(); removeItem(editor.selected); }
    else if (k === "arrowright") openEditor(review.index + 1);
    else if (k === "arrowleft") openEditor(review.index - 1);
    else if (k === "a" && editable()) guarded(() => decide("approve"));
    else if (k === "r" && editable()) guarded(() => decide("reject"));
    else if (k === "v") setTool("select");
    else if (k === "p") setTool("person");
    else if (k === "f") setTool("phone");
  });
  window.addEventListener("beforeunload", (e) => { if (editor.dirty) { e.preventDefault(); e.returnValue = ""; } });

  // ---------------------------------------------------------------- C. datasets
  let datasetsCache = { tasks: {}, versions: [] };
  loaders.datasets = async () => {
    datasetsCache = await api("datasets");
    $("#ds-tasks").innerHTML = TASKS.map((t) => {
      const d = datasetsCache.tasks[t] || {}; const latest = datasetsCache.versions.find((v) => v.task === t);
      const skipped = Object.entries(d.skipped || {}).map(([k, v]) => `${v} ${k.replace(/_/g, " ")}`).join(", ");
      return `<section class="panel"><div class="panel-head"><div><h2>${TASK_LABEL[t]}</h2>
        <p class="panel-sub">${latest ? `Latest: v${latest.version} · ${fmtDate(latest.created_at)}` : "No dataset version yet"}</p></div></div>
        <div class="kv"><div>Approved workplace images: <b>${d.approved_images ?? 0}</b></div>
        <div>Original examples available: <b>${d.base_examples ?? 0}</b>${d.base_dataset ? "" : ` <span class="muted-sm">(set LEARNING_BASE_DATASET_${t.toUpperCase()})</span>`}</div>
        ${skipped ? `<div class="muted-sm">Skipped: ${esc(skipped)}</div>` : ""}</div>
        <div class="row" style="margin-top:10px"><button class="btn-sm" data-build="${t}">Build new version</button></div></section>`;
    }).join("");
    $("#ds-versions").innerHTML = datasetsCache.versions.length ? datasetsCache.versions.map((v) => {
      const s = v.stats || {}; const sp = s.splits || {}; const ses = s.sessions || {};
      const sum = (o) => Object.values(o || {}).reduce((a, b) => a + b, 0);
      return `<tr><td><b>${TASK_LABEL[v.task]}</b> v${v.version}${v.notes ? `<div class="muted-sm">${esc(v.notes)}</div>` : ""}</td>
        <td>${fmtDate(v.created_at)}<div class="muted-sm">${esc(v.created_by || "")}</div></td>
        <td class="num">${sp.train ?? 0}</td><td class="num">${sp.val ?? 0}</td><td class="num">${sp.test ?? 0}${s.test_split_is_val ? `<div class="muted-sm">uses val</div>` : ""}</td>
        <td class="num">${sum(s.new_images)}</td><td class="num">${sum(s.base_images)}</td>
        <td>${ses.train ?? 0} / ${ses.val ?? 0} / ${ses.test ?? 0}</td>
        <td><button class="secondary btn-sm" data-export="${v.id}" data-name="${v.task}_v${String(v.version).padStart(3, "0")}.zip">Export</button></td></tr>`;
    }).join("") : `<tr><td colspan="9" class="muted">No dataset versions yet. Approve images in Annotation review, then build a version.</td></tr>`;
  };
  $("#ds-tasks").addEventListener("click", (e) => {
    const b = e.target.closest("[data-build]"); if (!b) return;
    guarded(async () => {
      const ok = await confirmAction({ title: `Build ${TASK_LABEL[b.dataset.build]} dataset`, text: "Creates a new, versioned YOLO dataset from all approved images (plus original examples if configured). Existing versions are not changed.", reason: true, okLabel: "Build" });
      if (!ok) return;
      b.disabled = true; b.textContent = "Building…";
      try {
        const ds = await api("datasets", { method: "POST", body: { task: b.dataset.build, notes: ok.reason } });
        toast(`Built ${b.dataset.build} v${ds.version}: ${ds.stats.splits.train} train / ${ds.stats.splits.val} val / ${ds.stats.splits.test} test`);
      } finally { await loaders.datasets(); }
    });
  });
  $("#ds-versions").addEventListener("click", (e) => {
    const b = e.target.closest("[data-export]"); if (!b) return;
    guarded(async () => {
      b.disabled = true; b.textContent = "Preparing…";
      try {
        const res = await fetch(`/ai-models/api/datasets/${b.dataset.export}/export`, { headers: { "X-Admin-User": actor() } });
        if (!res.ok) throw new Error((await res.json()).detail || res.statusText);
        const url = URL.createObjectURL(await res.blob());
        const a = Object.assign(document.createElement("a"), { href: url, download: b.dataset.name });
        document.body.appendChild(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(url), 5000);
      } finally { b.disabled = false; b.textContent = "Export"; }
    });
  });

  // ---------------------------------------------------------------- D. training
  const trainForm = $("#train-form");
  let detailJob = null;
  function fillDatasetSelect() {
    const task = trainForm.task.value; const sel = trainForm.dataset_version_id;
    const versions = datasetsCache.versions.filter((v) => v.task === task);
    sel.innerHTML = versions.length ? versions.map((v) => `<option value="${v.id}">v${v.version} (${(v.stats.splits || {}).train || 0} train)</option>`).join("") : `<option value="">No dataset – build one first</option>`;
  }
  trainForm.task.addEventListener("change", fillDatasetSelect);
  trainForm.addEventListener("submit", (e) => {
    e.preventDefault();
    guarded(async () => {
      const f = trainForm; const val = (n) => (f[n].value === "" ? null : f[n].value);
      if (!f.dataset_version_id.value) throw new Error("Build a dataset version for this model first (Datasets tab).");
      const body = { task: f.task.value, dataset_version_id: Number(f.dataset_version_id.value), epochs: val("epochs") && Number(val("epochs")),
        batch: val("batch"), imgsz: val("imgsz") && Number(val("imgsz")), workers: val("workers"), device: val("device"),
        half: val("half") === null ? null : val("half") === "true", run_after: val("run_after") };
      const job = await api("training", { method: "POST", body });
      toast(`Training job #${job.id} queued${job.run_after ? ` for ${fmtDate(job.run_after)}` : " – it starts within a few seconds"}`);
      loaders.training();
    });
  });

  loaders.training = async () => {
    if (!datasetsCache.versions.length) datasetsCache = await api("datasets");
    if (!trainForm.dataset_version_id.options.length || trainForm.dataset_version_id.value === "") fillDatasetSelect();
    const [tr, hw] = await Promise.all([api("training"), api("hardware")]);
    const run = tr.running;
    if (run) {
      const p = run.progress || {}; const pct = p.epochs ? (100 * (p.epoch || 0)) / p.epochs : 0;
      $("#tr-current-sub").textContent = `Job #${run.id} · ${TASK_LABEL[run.task]} · device ${p.device ?? "?"} · batch ${p.batch ?? "?"}${p.amp ? " · AMP" : ""}${p.stage ? ` · ${p.stage}` : ""}`;
      $("#tr-progress").style.width = `${pct}%`;
      $("#tr-epoch").textContent = `Epoch ${p.epoch || 0} / ${p.epochs || "?"}`;
      const m = p.metrics || {};
      $("#tr-metrics").textContent = Object.keys(m).length ? `mAP50-95 ${num(m["metrics/mAP50-95(B)"] ?? m["metrics/mAP50-95(P)"])} · loss ${num(m.train_loss)}${p.gpu_memory_mb ? ` · ${Math.round(p.gpu_memory_mb)} MB` : ""}` : "";
      $("#tr-stop").hidden = false; $("#tr-stop").dataset.job = run.id;
    } else {
      $("#tr-current-sub").textContent = "No training running.";
      $("#tr-progress").style.width = "0"; $("#tr-epoch").textContent = ""; $("#tr-metrics").textContent = ""; $("#tr-stop").hidden = true;
    }
    $("#tr-gpu").innerHTML = hw.gpus && hw.gpus.length ? hw.gpus.map((g) => `GPU ${g.index}: ${esc(g.name)} · ${g.utilization != null ? `${g.utilization}% busy · ` : ""}${g.memory_used_mb != null ? `${Math.round(g.memory_used_mb)} / ${Math.round(g.memory_total_mb)} MB` : ""}${g.temperature != null ? ` · ${g.temperature}°C` : ""}`).join("<br>") : `No CUDA GPU detected – training runs on CPU (slower). ${esc(hw.note || "")}`;
    const note = $("#tr-note"); note.hidden = !tr.scheduler_note; note.textContent = tr.scheduler_note || "";
    $("#tr-jobs").innerHTML = tr.jobs.length ? tr.jobs.map((j) => {
      const p = j.progress || {};
      const actions = [
        j.status === "running" ? `<button class="delete-button btn-sm" data-job-action="stop" data-job="${j.id}">Stop</button>` : "",
        j.status === "queued" ? `<button class="secondary btn-sm" data-job-action="cancel" data-job="${j.id}">Cancel</button>` : "",
        ["interrupted", "failed"].includes(j.status) ? `<button class="secondary btn-sm" data-job-action="resume" data-job="${j.id}">Resume</button>` : "",
        `<button class="secondary btn-sm" data-job-detail="${j.id}">Details</button>`,
      ].join(" ");
      const ds = datasetsCache.versions.find((v) => v.id === j.dataset_version_id);
      return `<tr><td>#${j.id}</td><td>${TASK_LABEL[j.task]}</td><td>${badge(j.status, j.status === "running" ? "Training" : j.status)}${j.error ? `<div class="muted-sm bad-text" title="${esc(j.error)}">${esc(j.error.slice(0, 80))}</div>` : ""}</td>
        <td>${ds ? `v${ds.version}` : `#${j.dataset_version_id}`}</td><td>${p.epoch || 0} / ${p.epochs || (j.config || {}).epochs || "?"}</td>
        <td>${fmtDate(j.created_at)}${j.run_after ? `<div class="muted-sm">starts ${fmtDate(j.run_after)}</div>` : ""}</td><td>${fmtDate(j.finished_at)}</td>
        <td>${j.candidate_version_id ? `<a href="#" data-goto-compare="${j.candidate_version_id}">view</a>` : "–"}</td><td>${actions}</td></tr>`;
    }).join("") : `<tr><td colspan="9" class="muted">No training jobs yet.</td></tr>`;
    if (detailJob) await showJobDetail(detailJob);
  };
  async function showJobDetail(id) {
    detailJob = id;
    const job = await api(`training/${id}`);
    $("#tr-detail").hidden = false;
    $("#tr-detail-title").textContent = `Job #${job.id} · ${TASK_LABEL[job.task]}`;
    $("#tr-detail-sub").textContent = `${job.status} · base ${String(job.base_model_path || "").split("/").pop()} · ${JSON.stringify(job.config)}`;
    const key = (m, k) => m[`metrics/${k}(P)`] ?? m[`metrics/${k}(B)`];
    $("#tr-detail-metrics").innerHTML = job.metrics.length ? job.metrics.map((r) => {
      const m = r.metrics || {};
      return `<tr><td>${r.epoch}</td><td class="num">${num(key(m, "precision"))}</td><td class="num">${num(key(m, "recall"))}</td><td class="num">${num(key(m, "mAP50"))}</td><td class="num">${num(key(m, "mAP50-95"))}</td><td class="num">${num(m.train_loss)}</td></tr>`;
    }).join("") : `<tr><td colspan="6" class="muted">No epochs finished yet.</td></tr>`;
    const log = $("#tr-log"); const atBottom = log.scrollTop + log.clientHeight >= log.scrollHeight - 20;
    log.textContent = job.log || "(no log yet)";
    if (atBottom) log.scrollTop = log.scrollHeight;
  }
  $("#tr-jobs").addEventListener("click", (e) => {
    const act = e.target.closest("[data-job-action]"); const det = e.target.closest("[data-job-detail]"); const go = e.target.closest("[data-goto-compare]");
    if (det) guarded(() => showJobDetail(Number(det.dataset.jobDetail)));
    if (go) { e.preventDefault(); compareSelect = Number(go.dataset.gotoCompare); showTab("compare"); }
    if (act) guarded(async () => {
      const a = act.dataset.jobAction;
      if (a === "stop") {
        const ok = await confirmAction({ title: "Stop training", text: "Training stops cleanly at the end of the current epoch. No candidate model is registered for a stopped job.", okLabel: "Stop" });
        if (!ok) return;
      }
      await api(`training/${act.dataset.job}/${a}`, { method: "POST" });
      toast(`Job #${act.dataset.job}: ${a} requested`);
      loaders.training();
    });
  });
  $("#tr-stop").addEventListener("click", () => {
    const b = document.createElement("button"); b.dataset.jobAction = "stop"; b.dataset.job = $("#tr-stop").dataset.job;
    $("#tr-jobs").appendChild(b); b.click(); b.remove();
  });

  // ---------------------------------------------------------------- E. comparison
  let compareSelect = null;
  let modelsCache = null;
  loaders.compare = async () => {
    modelsCache = await api("models");
    if (!datasetsCache.versions.length) datasetsCache = await api("datasets");
    const trained = modelsCache.versions.filter((v) => v.version > 0);
    const sel = $("#cmp-select");
    sel.innerHTML = trained.map((v) => `<option value="${v.id}">${TASK_LABEL[v.task]} v${v.version} – ${v.state_label}</option>`).join("");
    if (!trained.length) { $("#cmp-body").innerHTML = `<p class="muted">No trained models yet. Train a model first.</p>`; return; }
    if (compareSelect && trained.some((v) => v.id === compareSelect)) sel.value = String(compareSelect);
    await renderCompare(Number(sel.value));
  };
  $("#cmp-select").addEventListener("change", (e) => { compareSelect = Number(e.target.value); guarded(() => renderCompare(compareSelect)); });

  async function renderCompare(id) {
    const v = await api(`models/${id}`);
    const rep = v.validation;
    const head = `<div class="row" style="justify-content:space-between"><div><h2>${TASK_LABEL[v.task]} v${v.version} ${badge(v.state, v.state_label)}</h2>
      <p class="panel-sub">Trained ${fmtDate(v.created_at)} · dataset ${datasetLabel(v.dataset_version_id)} · compared with the model that was active when it was validated</p></div>
      <button class="secondary btn-sm" id="cmp-to-deploy">Go to deployment</button></div>`;
    if (!rep || !rep.candidate || !rep.candidate.primary) {
      $("#cmp-body").innerHTML = head + `<p class="notice warn">Validation results are not available yet.</p>`;
      bindToDeploy(); return;
    }
    const c = rep.candidate; const p = rep.production;
    const row = (label, pv, cv, digits = 3, lowerIsBetter = false) => {
      let d = pv != null && cv != null ? cv - pv : null;
      if (d != null && Math.abs(d) < 0.5 * 10 ** -digits) d = 0;  // no "-0.000"
      const good = !d ? "" : (d > 0) !== lowerIsBetter ? "delta-up" : "delta-down";
      return `<tr><td>${label}</td><td class="num">${num(pv, digits)}</td><td class="num">${num(cv, digits)}</td><td class="num ${good}">${d == null ? "–" : (d > 0 ? "+" : "") + Number(d).toFixed(digits)}</td></tr>`;
    };
    const rows = [
      row("Precision", p.primary.precision, c.primary.precision), row("Recall", p.primary.recall, c.primary.recall),
      row("mAP50", p.primary.map50, c.primary.map50), row("mAP50-95", p.primary.map50_95, c.primary.map50_95),
    ];
    if (v.task === "pose" && c.box) rows.push(row("Box mAP50-95 (people)", p.box.map50_95, c.box.map50_95));
    if (c.errors && p.errors) {
      rows.push(row("False positives", p.errors.false_positives, c.errors.false_positives, 0, true));
      rows.push(row("False negatives (missed)", p.errors.false_negatives, c.errors.false_negatives, 0, true));
    }
    rows.push(row("Inference time (ms / image)", p.speed && p.speed.latency_ms, c.speed && c.speed.latency_ms, 1, true));
    rows.push(row("Peak GPU memory (MB)", p.speed && p.speed.gpu_memory_mb, c.speed && c.speed.gpu_memory_mb, 0, true));
    const subsets = Object.entries(rep.subsets || {});
    $("#cmp-body").innerHTML = head + `
      <p class="${rep.passed ? "notice" : "notice bad"}" style="margin-top:10px">${rep.passed ? "Passed all validation checks." : "Failed validation – this model was rejected and cannot be deployed."}
        Evaluated on the ${esc(rep.split)} split of dataset v${esc(rep.dataset_version)}${v.task === "pose" ? " (keypoint OKS metrics)" : ""}.</p>
      <div class="grid-2" style="margin-top:12px">
        <div class="table-wrap"><table style="min-width:0"><thead><tr><th>Metric</th><th class="num">Active</th><th class="num">Candidate</th><th class="num">Change</th></tr></thead><tbody>${rows.join("")}</tbody></table></div>
        <div><h3 style="font-size:14px; margin-bottom:6px">Acceptance checks</h3><div class="checks">${(rep.checks || []).map((ch) => `<div><span class="${ch.passed ? "ok-text" : "bad-text"}">${ch.passed ? "✔" : "✘"}</span> <b>${esc(ch.name)}</b> <span class="muted-sm">${esc(ch.detail)}</span></div>`).join("")}</div></div>
      </div>
      <h3 style="font-size:14px; margin:14px 0 6px">By camera, lighting and original data (mAP50-95)</h3>
      <div class="table-wrap"><table style="min-width:0"><thead><tr><th>Group</th><th class="num">Images</th><th class="num">Active</th><th class="num">Candidate</th><th class="num">Change</th></tr></thead><tbody>
      ${subsets.length ? subsets.map(([name, s]) => { const d = s.candidate.map50_95 - s.production.map50_95; const label = name.startsWith("camera:") ? `Camera ${camName(name.slice(7))}` : name.startsWith("lighting:") ? `Lighting: ${name.slice(9)}` : "Original training data"; return `<tr><td>${esc(label)}</td><td class="num">${s.images}</td><td class="num">${num(s.production.map50_95)}</td><td class="num">${num(s.candidate.map50_95)}</td><td class="num ${d >= 0 ? "delta-up" : "delta-down"}">${d >= 0 ? "+" : ""}${d.toFixed(3)}</td></tr>`; }).join("") : `<tr><td colspan="5" class="muted">Not enough test images per group (minimum 3).</td></tr>`}
      </tbody></table></div>
      <details style="margin-top:12px"><summary class="muted-sm">Training configuration</summary><pre class="log">${esc(JSON.stringify(v.train_config, null, 2))}</pre></details>`;
    bindToDeploy();
  }
  function bindToDeploy() { const b = $("#cmp-to-deploy"); if (b) b.onclick = () => showTab("deploy"); }
  function datasetLabel(id) { const d = datasetsCache.versions.find((x) => x.id === id); return d ? `v${d.version}` : id ? `#${id}` : "–"; }

  // ---------------------------------------------------------------- F. deployment
  loaders.deploy = async () => {
    modelsCache = await api("models");
    if (!datasetsCache.versions.length) datasetsCache = await api("datasets");
    const byId = Object.fromEntries(modelsCache.versions.map((v) => [v.id, v]));
    $("#dp-production").innerHTML = TASKS.map((t) => {
      const p = modelsCache.production[t];
      const prev = p && p.previous_version_id ? byId[p.previous_version_id] : null;
      return `<section class="panel"><h2>${TASK_LABEL[t]}</h2>
        ${p ? `<p style="margin:8px 0">Active: <b>v${p.version}</b> ${badge("production", "Active")}<br><span class="muted-sm">${esc((p.path || "").split("/").pop())} · since ${fmtDate(p.deployed_at || p.created_at)}</span></p>` : `<p class="muted">No model configured.</p>`}
        ${t === "person" ? `<p class="muted-sm">Not used by live monitoring; people are detected by the pose model.</p>` : ""}
        ${prev && modelsCache.rollback_enabled ? `<button class="secondary btn-sm" data-rollback="${t}" data-prev="${prev.version}">Roll back to v${prev.version}</button>` : `<span class="muted-sm">No previous version to roll back to.</span>`}</section>`;
    }).join("");
    const candidates = modelsCache.versions.filter((v) => v.version > 0 && v.status !== "production");
    $("#dp-candidates").innerHTML = candidates.length ? candidates.map((v) => {
      const val = v.validation_passed == null ? `<span class="muted-sm">pending</span>` : v.validation_passed ? `<span class="ok-text">passed</span>` : `<span class="bad-text">failed</span>`;
      const actions = [
        v.status === "candidate" && v.validation_passed ? `<button class="btn-start btn-sm" data-model-action="approve" data-id="${v.id}">Approve</button>` : "",
        ["candidate", "approved"].includes(v.status) ? `<button class="delete-button btn-sm" data-model-action="reject" data-id="${v.id}">Reject</button>` : "",
        v.status === "approved" ? `<button class="btn-sm" data-model-action="deploy" data-id="${v.id}">Deploy</button>` : "",
        `<button class="secondary btn-sm" data-model-compare="${v.id}">Compare</button>`,
      ].join(" ");
      return `<tr><td><b>${TASK_LABEL[v.task]}</b> v${v.version}</td><td>${badge(v.state, v.state_label)}</td><td>${val}</td><td>${datasetLabel(v.dataset_version_id)}</td>
        <td>${fmtDate(v.created_at)}</td><td>${esc(v.approved_by || "–")}</td><td>${actions}</td></tr>`;
    }).join("") : `<tr><td colspan="7" class="muted">No trained models yet.</td></tr>`;
    $("#dp-history").innerHTML = modelsCache.history.length ? modelsCache.history.map((h) => {
      const from = byId[h.from_version_id]; const to = byId[h.to_version_id];
      return `<tr><td>${fmtDate(h.created_at)}</td><td>${TASK_LABEL[h.task]}</td><td>${esc(h.action)}</td><td>${from ? `v${from.version}` : "–"}</td><td>${to ? `v${to.version}` : "–"}</td>
        <td>${esc(h.actor)}</td><td>${badge(h.status === "success" ? "completed" : "failed", h.status)}</td><td class="muted-sm">${esc(String(h.detail || "").slice(0, 120))}</td></tr>`;
    }).join("") : `<tr><td colspan="8" class="muted">No deployments yet.</td></tr>`;
  };
  $("#tab-deploy").addEventListener("click", (e) => {
    const cmp = e.target.closest("[data-model-compare]");
    if (cmp) { compareSelect = Number(cmp.dataset.modelCompare); showTab("compare"); return; }
    const rb = e.target.closest("[data-rollback]");
    const act = e.target.closest("[data-model-action]");
    if (rb) guarded(async () => {
      const ok = await confirmAction({ title: `Roll back ${TASK_LABEL[rb.dataset.rollback]}`, text: `Restore v${rb.dataset.prev} as the active model? The current model is archived (it can be redeployed later by approving a new candidate).`, live: rb.dataset.rollback !== "person", okLabel: "Roll back" });
      if (!ok) return;
      const res = await api(`models/rollback/${rb.dataset.rollback}`, { method: "POST", body: { apply_to_running_cameras: ok.live } });
      toast(`Rolled back to v${res.restored.version}${liveSummary(res.live_reload)}`);
      loaders.deploy();
    });
    if (act) guarded(async () => {
      const id = Number(act.dataset.id); const a = act.dataset.modelAction; const v = modelsCache.versions.find((x) => x.id === id);
      const name = `${TASK_LABEL[v.task]} v${v.version}`;
      const opts = {
        approve: { title: `Approve ${name}`, text: "Approve this validated candidate for deployment? This does not deploy it yet.", reason: true, okLabel: "Approve" },
        reject: { title: `Reject ${name}`, text: "Reject this model? It will not be deployable.", reason: true, reasonRequired: true, okLabel: "Reject" },
        deploy: { title: `Deploy ${name}`, text: "The candidate is loaded and tested first; the current model is archived and stays available for rollback. If anything fails, the current model is restored.", live: v.task !== "person", okLabel: "Deploy" },
      }[a];
      const ok = await confirmAction(opts);
      if (!ok) return;
      if (a === "deploy") {
        const res = await api(`models/${id}/deploy`, { method: "POST", body: { apply_to_running_cameras: ok.live } });
        toast(`${name} is now active${liveSummary(res.live_reload)}`);
      } else {
        await api(`models/${id}/${a}`, { method: "POST", body: { reason: ok.reason } });
        toast(`${name} ${a}d`);
      }
      loaders.deploy();
    });
  });
  function liveSummary(live) {
    if (!live) return " (running cameras use it after their next restart)";
    if (live.note) return ` – ${live.note}`;
    const entries = Object.entries(live);
    if (!entries.length) return " (no cameras running)";
    const ok = entries.filter(([, s]) => s === "reloaded").length;
    return ` – reloaded on ${ok}/${entries.length} running camera(s)`;
  }

  // ---------------------------------------------------------------- audit
  loaders.audit = async () => {
    const rows = await api("audit?limit=300");
    $("#audit-rows").innerHTML = rows.length ? rows.map((r) => `<tr><td>${fmtDate(r.created_at)}</td><td>${esc(r.actor)}</td><td>${esc(r.action)}</td><td>${esc(r.target || "")}</td>
      <td class="muted-sm">${esc(r.detail ? JSON.stringify(r.detail).slice(0, 160) : "")}</td></tr>`).join("") : `<tr><td colspan="5" class="muted">Nothing recorded yet.</td></tr>`;
  };

  // ---------------------------------------------------------------- live updates (WebSocket)
  // Replaces the old 4-second timer-based refresh. The backend pushes a message
  // when training, a model, or image collection changes; this page then updates
  // only what is affected. REST is still used to load full tables on demand.
  const GPU_HTML = (hw) => hw && hw.gpus && hw.gpus.length
    ? hw.gpus.map((g) => `GPU ${g.index}: ${esc(g.name)} · ${g.utilization != null ? `${g.utilization}% busy · ` : ""}${g.memory_used_mb != null ? `${Math.round(g.memory_used_mb)} / ${Math.round(g.memory_total_mb)} MB` : ""}${g.temperature != null ? ` · ${g.temperature}°C` : ""}`).join("<br>")
    : null;
  const pendingRefresh = new Set();
  const timers = {};
  function later(key, fn, ms = 400) {
    clearTimeout(timers[key]);
    timers[key] = setTimeout(() => { if (document.hidden) pendingRefresh.add(key); else guarded(fn); }, ms);
  }
  const refreshTab = (...tabs) => { if (tabs.includes(currentTab) && loaders[currentTab]) later(`tab:${currentTab}`, () => currentTab === "overview" ? loaders.overview(false) : loaders[currentTab]()); };

  function applyTrainingProgress(job) {
    if (currentTab !== "training" || job.status !== "running") return;
    const pct = job.epochs ? (100 * (job.epoch || 0)) / job.epochs : 0;
    $("#tr-current-sub").textContent = `Job #${job.id} · ${TASK_LABEL[job.task]} · device ${job.device ?? "?"} · batch ${job.batch ?? "?"}${job.amp ? " · AMP" : ""}${job.stage ? ` · ${job.stage}` : ""}`;
    $("#tr-progress").style.width = `${pct}%`;
    $("#tr-epoch").textContent = `Epoch ${job.epoch || 0} / ${job.epochs || "?"}`;
    const m = job.metrics || {};
    $("#tr-metrics").textContent = Object.keys(m).length ? `mAP50-95 ${num(m["metrics/mAP50-95(B)"] ?? m["metrics/mAP50-95(P)"])} · loss ${num(m.train_loss)}${job.gpu_memory_mb ? ` · ${Math.round(job.gpu_memory_mb)} MB` : ""}` : "";
    $("#tr-stop").hidden = false; $("#tr-stop").dataset.job = job.id;
    const row = [...$("#tr-jobs").rows].find((r) => r.cells[0] && r.cells[0].textContent === `#${job.id}`);
    if (row && row.cells[4]) row.cells[4].textContent = `${job.epoch || 0} / ${job.epochs || "?"}`;
    if (detailJob === job.id) later("job-detail", () => showJobDetail(job.id), 800);
  }

  if (window.CNCRealtime) {
    let firstSnapshot = true;
    CNCRealtime.on("snapshot", () => {
      // The first snapshot arrives right after page load (data is already loading).
      // Later ones follow a reconnect: reload what is on screen so nothing is stale.
      if (firstSnapshot) { firstSnapshot = false; return; }
      refreshTab("overview", "training", "compare", "deploy");
    });
    CNCRealtime.on("training_status", (msg) => {
      const job = msg.data;
      applyTrainingProgress(job);
      if (job.previous_status !== job.status) {
        const label = { running: "started", completed: "finished", failed: "failed", stopped: "stopped", interrupted: "was interrupted", queued: "queued" }[job.status] || job.status;
        toast(`Training job #${job.id} (${TASK_LABEL[job.task]}) ${label}${job.status === "failed" && job.error ? `: ${job.error.slice(0, 120)}` : ""}`, job.status === "failed");
        refreshTab("overview", "training", "compare", "deploy");
      }
    });
    CNCRealtime.on("training_hardware", (msg) => {
      if (currentTab !== "training") return;
      const html = GPU_HTML(msg.data);
      if (html) $("#tr-gpu").innerHTML = html;
      if (detailJob) later("job-detail", () => showJobDetail(detailJob), 200);   // refresh the log tail
    });
    CNCRealtime.on("model_status", (msg) => {
      const v = msg.data;
      if (v.previous_status !== v.status || v.previous_state !== v.state) {
        toast(`${TASK_LABEL[v.task]} v${v.version}: ${v.state_label}`);
      }
      refreshTab("overview", "compare", "deploy");
    });
    CNCRealtime.on("model_deployment", (msg) => {
      const d = msg.data || {};
      toast(`${TASK_LABEL[d.task] || d.task}: ${d.action || "deployment"} ${d.status || ""}`.trim(), d.status === "failed");
      refreshTab("overview", "compare", "deploy");
    });
    CNCRealtime.on("collection_status", () => refreshTab("overview"));
    document.addEventListener("visibilitychange", () => {
      if (document.hidden || !pendingRefresh.size) return;
      pendingRefresh.clear();
      refreshTab("overview", "training", "compare", "deploy");
    });
  }

  const startTab = store("cl_tab");
  showTab(startTab && $(`#tab-${startTab}`) ? startTab : "overview");
})();
