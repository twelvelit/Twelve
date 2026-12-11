(() => {
  "use strict";

  const KIND_COLORS = {
    host: "#f59e0b",
    process: "#ff7a45",
    socket: "#f472b6",
    mount: "#a78bfa",
    user: "#facc15",
    dir: "#2dd4bf",
    file: "#4ea1ff",
    pipe: "#94a3b8",
    unknown: "#64748b",
  };

  const KIND_RADIUS = {
    host: 20,
    process: 10,
    socket: 8,
    mount: 8,
    user: 8,
    dir: 6,
    file: 5,
    pipe: 5,
    unknown: 5,
  };

  const KIND_ORDER = [
    "host",
    "process",
    "socket",
    "mount",
    "user",
    "dir",
    "file",
    "pipe",
    "unknown",
  ];

  const $ = (id) => document.getElementById(id);
  const canvas = $("graph");
  const ctx = canvas.getContext("2d");

  const state = {
    graph: { nodes: [], edges: [], metadata: {}, stats: {} },
    nodes: [],
    edges: [],
    byId: new Map(),
    visible: [],
    visibleSet: new Set(),
    filters: new Set(KIND_ORDER),
    knownKinds: new Set(),
    filtersInitialized: false,
    selectedId: null,
    hoveredId: null,
    search: "",
    transform: { x: 0, y: 0, k: 1 },
    alpha: 0,
    simRunning: false,
    frameRequested: false,
    pointer: null,
    panning: null,
    width: 0,
    height: 0,
    dpr: 1,
    busy: false,
    status: null,
    delta: { id: null, added: new Set(), changed: new Set(), info: null },
    deltas: [],
  };

  function esc(value) {
    return String(value).replace(/[&<>"']/g, (char) => ({
      "&": "&amp;",
      "<": "&lt;",
      ">": "&gt;",
      '"': "&quot;",
      "'": "&#39;",
    }[char]));
  }

  function pretty(value) {
    if (value === null || value === undefined || value === "") return "—";
    if (Array.isArray(value)) {
      if (!value.length) return "[]";
      return value.map((item) => (typeof item === "object" ? JSON.stringify(item) : String(item))).join(", ");
    }
    if (typeof value === "object") return JSON.stringify(value);
    return String(value);
  }

  async function api(path, options = {}) {
    const response = await fetch(path, {
      headers: { "content-type": "application/json", ...(options.headers || {}) },
      ...options,
    });
    let payload = null;
    try {
      payload = await response.json();
    } catch (_) {
      payload = { ok: false, error: `HTTP ${response.status}` };
    }
    if (!response.ok) {
      throw new Error(payload.error || `HTTP ${response.status}`);
    }
    return payload;
  }

  function setLog(message, kind = "info") {
    const line = $("log-line");
    line.textContent = message;
    line.style.color = kind === "error" ? "var(--danger)" : kind === "good" ? "var(--accent)" : "";
  }

  function setBusy(value) {
    state.busy = value;
    $("scan-btn").disabled = value;
    $("snapshot-btn").disabled = value;
    document.body.style.cursor = value ? "progress" : "";
  }

  function colorFor(kind) {
    return KIND_COLORS[kind] || KIND_COLORS.unknown;
  }

  function radiusFor(kind) {
    return KIND_RADIUS[kind] || KIND_RADIUS.unknown;
  }

  function renderPills() {
    const root = $("status-pills");
    root.replaceChildren();
    const status = state.status;
    if (!status) {
      root.innerHTML = '<span class="pill muted">offline</span>';
      return;
    }
    const sandbox = status.sandbox || {};
    const stats = state.graph.stats || {};
    const budget = status.actions || {};
    const pills = [
      {
        text: sandbox.kernel_sandbox ? `sandbox: ${sandbox.mode}` : "sandbox: policy-only",
        cls: sandbox.kernel_sandbox ? "good" : "warn",
      },
      { text: `nodes: ${stats.nodes ?? 0}`, cls: "" },
      { text: `edges: ${stats.edges ?? 0}`, cls: "" },
      {
        text: `actions: ${budget.used ?? 0}/${budget.limit ?? "?"}`,
        cls: budget.remaining === 0 ? "bad" : "",
      },
    ];
    if (status.graph?.snapshot_id) {
      pills.push({ text: `snap: ${status.graph.snapshot_id}`, cls: "muted" });
    }
    const delta = status.graph?.last_delta;
    if (delta?.id) {
      pills.push({
        text: `Δ ${delta.significant ? "significant" : "idle"} · ${delta.score ?? 0}`,
        cls: delta.significant ? "warn" : "muted",
      });
    }
    if (status.graph?.version) {
      pills.push({ text: `graph v${status.graph.version}`, cls: "muted" });
    }
    if (status.graph?.delta_count) {
      pills.push({ text: `deltas: ${status.graph.delta_count}`, cls: "muted" });
    }
    for (const pill of pills) {
      const el = document.createElement("span");
      el.className = `pill ${pill.cls}`.trim();
      el.textContent = pill.text;
      root.appendChild(el);
    }
    $("budget-line").textContent = `action budget: ${budget.used ?? 0}/${budget.limit ?? "?"}`;
  }

  function renderSandbox() {
    const root = $("sandbox-info");
    const sandbox = state.status?.sandbox;
    if (!sandbox) {
      root.innerHTML = '<span class="muted">unknown</span>';
      return;
    }
    const rows = [
      ["mode", sandbox.mode],
      ["kernel", sandbox.kernel_sandbox ? "bwrap" : "no"],
      ["network", sandbox.network ? "enabled" : "disabled"],
      ["writable", sandbox.writable_root],
      ["read cap", `${Math.round((sandbox.max_read_bytes || 0) / 1024)} KiB`],
      ["roots", (sandbox.allowed_roots || []).join("  ·  ")],
    ];
    root.innerHTML = rows.map(([key, value]) => `
      <div class="kv"><span class="k">${esc(key)}</span><span class="v">${esc(value)}</span></div>
    `).join("");
  }

  function renderStats() {
    const root = $("stats");
    const stats = state.graph.stats || {};
    const kinds = stats.node_kinds || {};
    const kindChips = KIND_ORDER
      .filter((kind) => kinds[kind])
      .map((kind) => `
        <span class="kind-chip"><span class="swatch" style="background:${colorFor(kind)}"></span>${esc(kind)} ${kinds[kind]}</span>
      `).join("");
    root.innerHTML = `
      <div class="stat-line"><span>nodes</span><b>${stats.nodes ?? 0}</b></div>
      <div class="stat-line"><span>edges</span><b>${stats.edges ?? 0}</b></div>
      <div class="stat-line"><span>visible</span><b>${state.visible.length}</b></div>
      <div class="kind-list">${kindChips || '<span class="muted">no data</span>'}</div>
    `;
    renderLegend();
  }

  function renderLegend() {
    const root = $("legend");
    const kinds = state.graph.stats?.node_kinds || {};
    root.innerHTML = KIND_ORDER
      .filter((kind) => kinds[kind])
      .map((kind) => `<span><i style="background:${colorFor(kind)}"></i>${esc(kind)}</span>`)
      .join("");
  }

  function renderFilters() {
    const root = $("filters");
    const kinds = Object.keys(state.graph.stats?.node_kinds || {});
    kinds.sort((a, b) => {
      const ai = KIND_ORDER.indexOf(a);
      const bi = KIND_ORDER.indexOf(b);
      return (ai < 0 ? 99 : ai) - (bi < 0 ? 99 : bi) || a.localeCompare(b);
    });
    if (!state.filtersInitialized) {
      state.filters = new Set(kinds);
      state.filtersInitialized = true;
    } else {
      for (const kind of kinds) {
        if (!state.knownKinds.has(kind)) state.filters.add(kind);
      }
    }
    state.knownKinds = new Set(kinds);
    root.replaceChildren();
    if (!kinds.length) {
      root.innerHTML = '<span class="muted">scan to populate</span>';
      return;
    }
    for (const kind of kinds) {
      const label = document.createElement("label");
      label.className = "filter";
      const checkbox = document.createElement("input");
      checkbox.type = "checkbox";
      checkbox.checked = state.filters.has(kind);
      checkbox.addEventListener("change", () => {
        if (checkbox.checked) state.filters.add(kind);
        else state.filters.delete(kind);
        updateVisible();
      });
      const dot = document.createElement("span");
      dot.className = "dot";
      dot.style.background = colorFor(kind);
      const name = document.createElement("span");
      name.textContent = kind;
      const count = document.createElement("span");
      count.className = "count";
      count.textContent = String(state.graph.stats?.node_kinds?.[kind] ?? "");
      label.append(checkbox, dot, name, count);
      root.appendChild(label);
    }
  }

  function matchesSearch(node) {
    if (!state.search) return true;
    const haystack = [
      node.label,
      node.kind,
      node.id,
      node.features?.path,
      node.features?.comm,
      node.features?.pid,
      node.features?.exe,
      node.features?.address,
      node.features?.target,
    ].filter((value) => value !== undefined && value !== null).join(" ").toLowerCase();
    return haystack.includes(state.search);
  }

  function updateVisible() {
    state.visible = state.nodes.filter((node) => state.filters.has(node.kind) && matchesSearch(node));
    state.visibleSet = new Set(state.visible.map((node) => node.id));
    if (state.selectedId && !state.visibleSet.has(state.selectedId)) {
      state.selectedId = null;
      renderNodeDetails();
    }
    renderStats();
    startSim();
  }

  function initializePositions() {
    const count = state.nodes.length;
    state.nodes.forEach((node, index) => {
      if (typeof node.x !== "number" || Number.isNaN(node.x)) {
        const angle = index * 2.399963229728653;
        const radius = 28 + Math.sqrt(index + 1) * 34;
        node.x = Math.cos(angle) * radius;
        node.y = Math.sin(angle) * radius;
        node.vx = 0;
        node.vy = 0;
      }
    });
    if (count > 0) {
      state.transform = { x: state.width / 2, y: state.height / 2, k: 1 };
    }
  }

  function applyDelta(summary) {
    state.delta = {
      id: summary?.id || null,
      added: new Set(summary?.added_ids || []),
      changed: new Set(summary?.changed_ids || []),
      info: summary || null,
    };
    renderDelta();
    renderChain();
    if (state.selectedId) renderNodeDetails();
  }

  async function loadVersions() {
    try {
      const payload = await api("/api/versions?limit=14");
      state.deltas = payload.versions || [];
    } catch (_) {
      state.deltas = [];
    }
    renderChain();
  }

  function renderChain() {
    const root = $("delta-chain");
    if (!root) return;
    if (!state.deltas.length) {
      root.innerHTML = "";
      return;
    }
    const rows = [...state.deltas].reverse().map((row) => {
      const marker = row.initial ? "initial" : row.significant ? "significant" : "idle";
      const active = row.id && row.id === state.delta.id ? " active" : "";
      const kind = row.significant ? "warn" : "muted";
      return `<div class="delta-version${active}" data-id="${esc(row.id || "")}">
        <span class="version-tag">v${row.version ?? 0}</span>
        <span class="version-summary">${esc(row.summary || marker)}</span>
        <span class="pill ${kind}">${row.score ?? 0}</span>
      </div>`;
    }).join("");
    root.innerHTML = `<div class="delta-chain-head">version chain</div>${rows}`;
    for (const element of root.querySelectorAll(".delta-version")) {
      element.addEventListener("click", () => {
        const row = state.deltas.find((item) => item.id === element.dataset.id);
        if (row) applyDelta(row);
      });
    }
  }

  function renderDelta() {
    const root = $("delta-info");
    if (!root) return;
    const info = state.delta.info;
    if (!info || !info.id) {
      root.innerHTML = '<span class="muted">scan twice to compute a delta</span>';
      return;
    }
    const counts = info.counts || {};
    const flag = info.significant ? "significant" : "idle";
    const cls = info.significant ? "warn" : "muted";
    const rows = (info.highlights || []).slice(0, 8).map((row) => {
      const color = row.change === "added" ? "#6ee7b7" : row.change === "removed" ? "#f87171" : "#fbbf24";
      const fields = (row.fields || []).join(", ");
      return `<div class="delta-row" data-id="${esc(row.id || "")}">
        <span class="dot" style="background:${color}"></span>
        <span class="delta-label">${esc(row.label || row.id || "")}</span>
        <span class="delta-kind">${esc(row.change)}${fields ? ` · ${esc(fields)}` : ""}</span>
      </div>`;
    }).join("");
    root.innerHTML = `
      <div class="stat-line"><span>delta</span><b>${esc(info.id)}</b></div>
      <div class="stat-line"><span>score</span><b class="pill ${cls}">${info.score ?? 0} · ${flag}</b></div>
      <div class="stat-line"><span>nodes</span><b>+${counts.added_nodes ?? 0} −${counts.removed_nodes ?? 0} ~${counts.changed_nodes ?? 0}</b></div>
      <div class="stat-line"><span>edges</span><b>+${counts.added_edges ?? 0} −${counts.removed_edges ?? 0} ~${counts.changed_edges ?? 0}</b></div>
      <div class="delta-summary">${esc(info.summary || "no graph change")}</div>
      <div class="delta-list">${rows || '<span class="muted">no highlighted changes</span>'}</div>
    `;
    for (const element of root.querySelectorAll(".delta-row")) {
      element.addEventListener("click", () => {
        const target = state.byId.get(element.dataset.id);
        if (target) {
          selectNode(target.id);
          focusNode(target);
        }
      });
    }
  }

  function deltaTag(nodeId) {
    if (state.delta.changed.has(nodeId)) return "changed";
    if (state.delta.added.has(nodeId)) return "added";
    return null;
  }

  async function loadGraph({ fit = true } = {}) {
    const payload = await api("/api/graph");
    state.graph = payload;
    state.nodes = payload.nodes || [];
    state.edges = payload.edges || [];
    state.byId = new Map(state.nodes.map((node) => [node.id, node]));
    initializePositions();
    applyDelta(payload.metadata?.last_delta);
    await loadVersions();
    renderFilters();
    renderPills();
    updateVisible();
    if (fit) fitGraph();
    $("empty-state").classList.toggle("hidden", state.nodes.length > 0);
    if (state.selectedId && !state.byId.has(state.selectedId)) {
      state.selectedId = null;
      renderNodeDetails();
    }
    requestDraw();
  }

  async function loadStatus() {
    state.status = await api("/api/status");
    renderPills();
    renderSandbox();
    return state.status;
  }

  async function scan() {
    if (state.busy) return;
    setBusy(true);
    setLog("scanning /proc, sockets, mounts, filesystem…");
    try {
      await api("/api/scan", {
        method: "POST",
        body: JSON.stringify({
          include_proc: $("scan-proc").checked,
          include_fs: $("scan-fs").checked,
          include_sys: $("scan-sys").checked,
        }),
      });
      await loadStatus();
      await loadGraph({ fit: true });
      setLog("scan complete", "good");
    } catch (error) {
      setLog(`scan failed: ${error.message}`, "error");
    } finally {
      setBusy(false);
    }
  }

  async function snapshot() {
    if (state.busy) return;
    setBusy(true);
    try {
      await api("/api/snapshot", { method: "POST", body: "{}" });
      await loadStatus();
      setLog("snapshot persisted", "good");
    } catch (error) {
      setLog(`snapshot failed: ${error.message}`, "error");
    } finally {
      setBusy(false);
    }
  }

  function resizeCanvas() {
    const rect = canvas.getBoundingClientRect();
    state.width = Math.max(1, rect.width);
    state.height = Math.max(1, rect.height);
    state.dpr = window.devicePixelRatio || 1;
    canvas.width = Math.floor(state.width * state.dpr);
    canvas.height = Math.floor(state.height * state.dpr);
    requestDraw();
  }

  function worldFromScreen(x, y) {
    return {
      x: (x - state.transform.x) / state.transform.k,
      y: (y - state.transform.y) / state.transform.k,
    };
  }

  function screenFromWorld(x, y) {
    return {
      x: x * state.transform.k + state.transform.x,
      y: y * state.transform.k + state.transform.y,
    };
  }

  function localPoint(event) {
    const rect = canvas.getBoundingClientRect();
    return { x: event.clientX - rect.left, y: event.clientY - rect.top };
  }

  function findNodeAt(sx, sy) {
    let best = null;
    let bestDistance = Infinity;
    for (const node of state.visible) {
      const point = screenFromWorld(node.x, node.y);
      const radius = Math.max(7, radiusFor(node.kind) * state.transform.k);
      const dx = point.x - sx;
      const dy = point.y - sy;
      const distance = Math.hypot(dx, dy);
      if (distance <= radius + 4 && distance < bestDistance) {
        best = node;
        bestDistance = distance;
      }
    }
    return best;
  }

  function fitGraph() {
    if (!state.visible.length) return;
    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    for (const node of state.visible) {
      minX = Math.min(minX, node.x);
      maxX = Math.max(maxX, node.x);
      minY = Math.min(minY, node.y);
      maxY = Math.max(maxY, node.y);
    }
    const padding = 80;
    const width = Math.max(40, maxX - minX);
    const height = Math.max(40, maxY - minY);
    const scale = Math.max(0.12, Math.min(2.4, Math.min(
      (state.width - padding * 2) / width,
      (state.height - padding * 2) / height,
    )));
    state.transform.k = scale;
    state.transform.x = state.width / 2 - ((minX + maxX) / 2) * scale;
    state.transform.y = state.height / 2 - ((minY + maxY) / 2) * scale;
    requestDraw();
  }

  function focusNode(node) {
    state.transform.k = Math.max(1.4, state.transform.k);
    state.transform.x = state.width / 2 - node.x * state.transform.k;
    state.transform.y = state.height / 2 - node.y * state.transform.k;
    selectNode(node.id);
    requestDraw();
  }

  function simulate() {
    const nodes = state.visible;
    if (nodes.length === 0) {
      state.alpha = 0;
      return;
    }
    const count = nodes.length;
    const maxPairs = 600;
    const pairCount = Math.min(count, maxPairs);
    for (let i = 0; i < pairCount; i += 1) {
      const a = nodes[i];
      for (let j = i + 1; j < pairCount; j += 1) {
        const b = nodes[j];
        let dx = b.x - a.x;
        let dy = b.y - a.y;
        let d2 = dx * dx + dy * dy;
        if (d2 > 240000) continue;
        if (d2 < 1) {
          dx = (Math.random() - 0.5) * 2;
          dy = (Math.random() - 0.5) * 2;
          d2 = dx * dx + dy * dy;
        }
        const distance = Math.sqrt(d2);
        const force = Math.min(1.8, 720 / Math.max(160, d2));
        const fx = (dx / distance) * force;
        const fy = (dy / distance) * force;
        a.vx -= fx;
        a.vy -= fy;
        b.vx += fx;
        b.vy += fy;
      }
    }

    const byId = state.byId;
    for (const edge of state.edges) {
      if (!state.visibleSet.has(edge.src) || !state.visibleSet.has(edge.dst)) continue;
      const a = byId.get(edge.src);
      const b = byId.get(edge.dst);
      if (!a || !b) continue;
      const dx = b.x - a.x;
      const dy = b.y - a.y;
      const distance = Math.hypot(dx, dy) || 0.01;
      const desired = edge.kind === "contains" ? 74 : 96;
      const force = (distance - desired) * 0.006;
      const fx = (dx / distance) * force;
      const fy = (dy / distance) * force;
      a.vx += fx;
      a.vy += fy;
      b.vx -= fx;
      b.vy -= fy;
    }

    for (const node of nodes) {
      if (typeof node.fx === "number" && typeof node.fy === "number") {
        node.x = node.fx;
        node.y = node.fy;
        node.vx = 0;
        node.vy = 0;
        continue;
      }
      node.vx += -node.x * 0.0009;
      node.vy += -node.y * 0.0009;
      node.vx *= 0.82;
      node.vy *= 0.82;
      node.x += node.vx;
      node.y += node.vy;
    }
    state.alpha *= 0.985;
  }

  function startSim() {
    state.alpha = 1;
    if (!state.simRunning) {
      state.simRunning = true;
      requestAnimationFrame(simTick);
    }
  }

  function simTick() {
    simulate();
    draw();
    if (state.alpha > 0.006) {
      requestAnimationFrame(simTick);
    } else {
      state.simRunning = false;
      requestDraw();
    }
  }

  function requestDraw() {
    if (state.frameRequested) return;
    state.frameRequested = true;
    requestAnimationFrame(() => {
      state.frameRequested = false;
      draw();
    });
  }

  function draw() {
    if (!state.width || !state.height) return;
    ctx.setTransform(state.dpr, 0, 0, state.dpr, 0, 0);
    ctx.clearRect(0, 0, state.width, state.height);
    drawGrid();

    ctx.save();
    ctx.translate(state.transform.x, state.transform.y);
    ctx.scale(state.transform.k, state.transform.k);

    const selected = state.selectedId;
    const hovered = state.hoveredId;
    const neighborIds = new Set();
    if (selected) {
      for (const edge of state.edges) {
        if (edge.src === selected) neighborIds.add(edge.dst);
        if (edge.dst === selected) neighborIds.add(edge.src);
      }
    }

    ctx.lineCap = "round";
    for (const edge of state.edges) {
      if (!state.visibleSet.has(edge.src) || !state.visibleSet.has(edge.dst)) continue;
      const a = state.byId.get(edge.src);
      const b = state.byId.get(edge.dst);
      if (!a || !b) continue;
      const highlighted = selected && (edge.src === selected || edge.dst === selected);
      const faint = selected && !highlighted;
      ctx.beginPath();
      ctx.moveTo(a.x, a.y);
      ctx.lineTo(b.x, b.y);
      ctx.strokeStyle = highlighted
        ? "rgba(110,231,183,0.62)"
        : faint
          ? "rgba(56,189,248,0.035)"
          : "rgba(56,189,248,0.13)";
      ctx.lineWidth = (highlighted ? 1.7 : 0.8) / state.transform.k;
      ctx.stroke();
    }

    for (const node of state.visible) {
      const selectedNode = node.id === selected;
      const hoveredNode = node.id === hovered;
      const neighbor = neighborIds.has(node.id);
      const baseRadius = radiusFor(node.kind);
      const radius = baseRadius + (selectedNode ? 4 : hoveredNode ? 2 : 0);
      const color = colorFor(node.kind);
      const dim = selected && !selectedNode && !neighbor;
      ctx.globalAlpha = dim ? 0.26 : 1;
      ctx.beginPath();
      ctx.arc(node.x, node.y, radius, 0, Math.PI * 2);
      ctx.fillStyle = color;
      ctx.fill();
      ctx.lineWidth = (selectedNode ? 2.4 : 1.4) / state.transform.k;
      ctx.strokeStyle = selectedNode ? "#eafff8" : hoveredNode ? "#d7e0ea" : "rgba(4,12,18,0.9)";
      ctx.stroke();
      const dtag = deltaTag(node.id);
      if (dtag) {
        ctx.beginPath();
        ctx.arc(
          node.x,
          node.y,
          radius + 4 / state.transform.k,
          0,
          Math.PI * 2,
        );
        ctx.strokeStyle = dtag === "added" ? "#6ee7b7" : "#fbbf24";
        ctx.lineWidth = 1.6 / state.transform.k;
        ctx.stroke();
      }
      if (node.features?.suid) {
        ctx.beginPath();
        ctx.arc(node.x, node.y, radius + 3 / state.transform.k, 0, Math.PI * 2);
        ctx.strokeStyle = "#fbbf24";
        ctx.lineWidth = 1.2 / state.transform.k;
        ctx.stroke();
      }
      ctx.globalAlpha = 1;
    }

    if (state.transform.k > 1.25 || selected || hovered) {
      const font = `${11 / state.transform.k}px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace`;
      ctx.font = font;
      ctx.textBaseline = "middle";
      for (const node of state.visible) {
        const selectedNode = node.id === selected;
        const hoveredNode = node.id === hovered;
        if (!(selectedNode || hoveredNode || state.transform.k > 1.55)) continue;
        const radius = radiusFor(node.kind) + (selectedNode ? 4 : hoveredNode ? 2 : 0);
        const label = node.label.length > 42 ? `${node.label.slice(0, 40)}…` : node.label;
        ctx.fillStyle = selectedNode ? "#eafff8" : "rgba(215,224,234,0.78)";
        ctx.fillText(label, node.x + radius + 5 / state.transform.k, node.y);
      }
    }

    ctx.restore();
    $("hud").textContent = `zoom ${Math.round(state.transform.k * 100)}% · visible ${state.visible.length}/${state.nodes.length}`;
  }

  function drawGrid() {
    const step = 44;
    const offsetX = state.transform.x % step;
    const offsetY = state.transform.y % step;
    ctx.save();
    ctx.strokeStyle = "rgba(56,189,248,0.035)";
    ctx.lineWidth = 1;
    for (let x = offsetX; x < state.width; x += step) {
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, state.height);
      ctx.stroke();
    }
    for (let y = offsetY; y < state.height; y += step) {
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(state.width, y);
      ctx.stroke();
    }
    ctx.restore();
  }

  function selectNode(nodeId) {
    state.selectedId = nodeId;
    renderNodeDetails();
    requestDraw();
    window.dispatchEvent(
      new CustomEvent("twelve:select", {
        detail: nodeId ? { id: nodeId, node: state.byId.get(nodeId) || null } : null,
      }),
    );
  }

  async function bisectNode(nodeId) {
    const out = $("bisect-result");
    const button = $("node-bisect");
    if (button) button.disabled = true;
    if (out) out.textContent = "searching…";
    try {
      const result = await api("/api/bisect", {
        method: "POST",
        body: JSON.stringify({
          mode: "graph",
          target: { kind: "node", id: nodeId },
        }),
      });
      const first = result.first_true;
      const message = first
        ? `first present at v${first.version} (${first.snapshot_id})`
        : "not present in the retained chain";
      if (out) out.textContent = message;
      setLog(`bisect ${nodeId}: ${message}`, first ? "good" : "muted");
    } catch (error) {
      if (out) out.textContent = `error: ${error.message}`;
      setLog(`bisect failed: ${error.message}`, "error");
    } finally {
      if (button) button.disabled = false;
    }
  }

  function renderNodeDetails() {
    const root = $("node-details");
    const neighborRoot = $("neighbors");
    const node = state.selectedId ? state.byId.get(state.selectedId) : null;
    if (!node) {
      root.innerHTML = '<span class="muted">Click a node in the graph.</span>';
      neighborRoot.innerHTML = '<span class="muted">—</span>';
      return;
    }
    const featureKeys = Object.keys(node.features || {}).sort((a, b) => {
      const priority = ["path", "name", "pid", "ppid", "comm", "state", "uid", "gid", "mode", "size", "inode", "source", "target", "fstype", "protocol", "local", "remote", "cmdline", "exe", "cwd"];
      const ai = priority.indexOf(a);
      const bi = priority.indexOf(b);
      return (ai < 0 ? 99 : ai) - (bi < 0 ? 99 : bi) || a.localeCompare(b);
    }).slice(0, 48);
    root.innerHTML = `
      <div class="node-title">
        <span class="dot" style="background:${colorFor(node.kind)}"></span>
        <h3>${esc(node.label)}</h3>
      </div>
      <div class="node-sub">${esc(node.kind)} · ${esc(node.id)}</div>
      ${deltaTag(node.id) ? `<div class="pill warn delta-badge">Δ ${esc(deltaTag(node.id))} in latest scan</div>` : ""}
      <div class="node-bisect">
        <button class="ghost" id="node-bisect">Bisect presence</button>
        <span id="bisect-result" class="muted"></span>
      </div>
      <div class="feature-table">
        ${featureKeys.map((key) => `
          <div class="feature"><span class="k">${esc(key)}</span><span class="v">${esc(pretty(node.features[key]))}</span></div>
        `).join("")}
      </div>
    `;
    $("node-bisect")?.addEventListener("click", () => bisectNode(node.id));

    const neighbors = [];
    for (const edge of state.edges) {
      if (edge.src === node.id) {
        const other = state.byId.get(edge.dst);
        if (other) neighbors.push({ edge, other, direction: "→" });
      } else if (edge.dst === node.id) {
        const other = state.byId.get(edge.src);
        if (other) neighbors.push({ edge, other, direction: "←" });
      }
    }
    neighbors.sort((a, b) => a.edge.kind.localeCompare(b.edge.kind) || a.other.label.localeCompare(b.other.label));
    if (!neighbors.length) {
      neighborRoot.innerHTML = '<span class="muted">no edges</span>';
      return;
    }
    neighborRoot.innerHTML = neighbors.slice(0, 60).map(({ edge, other, direction }) => `
      <div class="neighbor" data-id="${esc(other.id)}">
        <span class="dot" style="background:${colorFor(other.kind)}"></span>
        <span class="label">${esc(other.label)}</span>
        <span class="edge-kind">${esc(direction)} ${esc(edge.kind)}</span>
      </div>
    `).join("");
    for (const element of neighborRoot.querySelectorAll(".neighbor")) {
      element.addEventListener("click", () => {
        const target = state.byId.get(element.dataset.id);
        if (target) {
          selectNode(target.id);
          focusNode(target);
        }
      });
    }
  }

  async function runAction(action, target, modifier = {}) {
    $("action-run").disabled = true;
    $("action-output").textContent = "running…";
    if (action === "write") {
      modifier = {
        content: $("action-content")?.value ?? "",
        append: Boolean($("action-append")?.checked),
      };
    } else if (action === "search") {
      modifier = {
        pattern: $("action-content")?.value || "twelve",
        ignore_case: true,
      };
    }
    setLog(`${action} ${target}`);
    try {
      const result = await api("/api/action", {
        method: "POST",
        body: JSON.stringify({ action, target, modifier }),
      });
      $("action-output").textContent = JSON.stringify(result, null, 2);
      if (result.ok) setLog(`${action} ok · ${result.elapsed_ms ?? "?"} ms`, "good");
      else setLog(`${action} blocked · ${result.error}`, "error");
      await loadStatus();
    } catch (error) {
      $("action-output").textContent = `error: ${error.message}`;
      setLog(`action failed: ${error.message}`, "error");
    } finally {
      $("action-run").disabled = false;
    }
  }

  function bindEvents() {
    $("scan-btn").addEventListener("click", scan);
    $("snapshot-btn").addEventListener("click", snapshot);
    $("fit-btn").addEventListener("click", fitGraph);

    $("search-input").addEventListener("input", (event) => {
      state.search = event.target.value.trim().toLowerCase();
      updateVisible();
    });

    $("action-kind").addEventListener("change", (event) => {
      const kind = event.target.value;
      const target = $("action-target");
      $("write-row").hidden = kind !== "write";
      if (kind === "exec" && !target.value.includes(" ")) target.value = "uname -a";
      if (kind !== "exec" && target.value === "uname -a") target.value = "/proc/self/status";
      if (kind === "write" && target.value === "/proc/self/status") target.value = "ui-write.txt";
      if (kind !== "write" && target.value === "ui-write.txt") target.value = "/proc/self/status";
    });

    $("action-run").addEventListener("click", () => {
      const action = $("action-kind").value;
      const target = $("action-target").value.trim();
      if (!target) {
        setLog("target is empty", "error");
        return;
      }
      runAction(action, target);
    });

    $("action-target").addEventListener("keydown", (event) => {
      if (event.key === "Enter") $("action-run").click();
    });

    for (const chip of document.querySelectorAll(".chip")) {
      chip.addEventListener("click", () => {
        const action = chip.dataset.action;
        const target = chip.dataset.target;
        $("action-kind").value = action;
        $("action-target").value = target;
        $("write-row").hidden = action !== "write";
        if (chip.dataset.content !== undefined) $("action-content").value = chip.dataset.content;
        runAction(action, target);
      });
    }

    canvas.addEventListener("pointerdown", (event) => {
      const point = localPoint(event);
      const node = findNodeAt(point.x, point.y);
      canvas.setPointerCapture(event.pointerId);
      if (node) {
        selectNode(node.id);
        const world = worldFromScreen(point.x, point.y);
        state.pointer = {
          id: node.id,
          dx: node.x - world.x,
          dy: node.y - world.y,
        };
        node.fx = node.x;
        node.fy = node.y;
      } else {
        state.panning = {
          sx: point.x,
          sy: point.y,
          tx: state.transform.x,
          ty: state.transform.y,
        };
      }
      canvas.classList.add("dragging");
    });

    canvas.addEventListener("pointermove", (event) => {
      const point = localPoint(event);
      if (state.pointer) {
        const world = worldFromScreen(point.x, point.y);
        const node = state.byId.get(state.pointer.id);
        if (node) {
          node.x = world.x + state.pointer.dx;
          node.y = world.y + state.pointer.dy;
          node.fx = node.x;
          node.fy = node.y;
          startSim();
        }
        return;
      }
      if (state.panning) {
        state.transform.x = state.panning.tx + (point.x - state.panning.sx);
        state.transform.y = state.panning.ty + (point.y - state.panning.sy);
        requestDraw();
        return;
      }
      const node = findNodeAt(point.x, point.y);
      const nextHovered = node ? node.id : null;
      if (nextHovered !== state.hoveredId) {
        state.hoveredId = nextHovered;
        requestDraw();
      }
    });

    const endPointer = () => {
      if (state.pointer) {
        const node = state.byId.get(state.pointer.id);
        if (node) {
          delete node.fx;
          delete node.fy;
        }
        state.pointer = null;
        startSim();
      }
      state.panning = null;
      canvas.classList.remove("dragging");
    };
    canvas.addEventListener("pointerup", endPointer);
    canvas.addEventListener("pointercancel", endPointer);

    canvas.addEventListener("wheel", (event) => {
      event.preventDefault();
      const point = localPoint(event);
      const world = worldFromScreen(point.x, point.y);
      const factor = Math.exp(-event.deltaY * 0.0012);
      const nextScale = Math.max(0.12, Math.min(4, state.transform.k * factor));
      state.transform.k = nextScale;
      state.transform.x = point.x - world.x * nextScale;
      state.transform.y = point.y - world.y * nextScale;
      requestDraw();
    }, { passive: false });

    canvas.addEventListener("dblclick", (event) => {
      const point = localPoint(event);
      const node = findNodeAt(point.x, point.y);
      if (node) focusNode(node);
      else fitGraph();
    });

    window.addEventListener("resize", resizeCanvas);
    if (window.ResizeObserver) {
      new ResizeObserver(() => resizeCanvas()).observe(canvas.parentElement);
    }
    window.addEventListener("keydown", (event) => {
      if (event.key === "Escape") {
        selectNode(null);
      }
      if (event.key.toLowerCase() === "f" && !event.target.matches("input, select, textarea")) {
        fitGraph();
      }
    });
  }

  window.twelve = {
    getSelectedNode: () => (state.selectedId ? state.byId.get(state.selectedId) : null),
    getSelectedNodeId: () => state.selectedId,
    getStatus: () => state.status,
    refreshStatus: loadStatus,
    getGraphStats: () => state.graph.stats || {},
    selectNode,
    focusNodeById: (nodeId) => {
      const node = state.byId.get(nodeId);
      if (node) {
        selectNode(node.id);
        focusNode(node);
        return true;
      }
      return false;
    },
  };

  async function init() {
    bindEvents();
    resizeCanvas();
    try {
      await loadStatus();
      await loadGraph({ fit: true });
      if (!state.nodes.length) {
        await scan();
      } else {
        setLog("graph loaded", "good");
      }
    } catch (error) {
      setLog(`startup failed: ${error.message}`, "error");
      $("empty-state").classList.remove("hidden");
    }
  }

  init();
})();
