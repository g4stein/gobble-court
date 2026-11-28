/* The Gobble Court Gazette: courtroom UI for gobble-clerk.
 *
 * Vanilla ES6, no build step. Every string that comes from the API (repo
 * metadata, LLM briefs, exhibits) is inserted with textContent / DOM nodes,
 * never parsed as HTML.
 *
 * SSE: /api/cases/{id}/stream sends default "message" events whose JSON
 * payload carries the event type, so we only use EventSource.onmessage. The
 * stream is opened only while a case is queued/running and is closed on
 * DONE/ERROR (otherwise the browser would reconnect to a finished stream
 * every 3 s forever).
 */
(() => {
  "use strict";

  // ------------------------------------------------------------------ //
  // Constants
  // ------------------------------------------------------------------ //
  const SIGNALS = [
    "days_idle_norm",
    "lifecycle_script_risk",
    "egress_risk",
    "cve_evidence_risk",
    "todo_shame_norm",
    "typosquat_risk",
  ];
  const STEPS = [
    "CHECKPOINT_CREATED",
    "DETONATING",
    "CHECKPOINT_RESTORED",
    "SYSTEM1_GATE",
    "DELIBERATING",
    "VERDICT_STAMPED",
    "DONE",
  ];
  const ACTIVE = new Set(["queued", "running"]);
  const TERMINAL = new Set(["DONE", "ERROR"]);
  const RELOAD_EVENTS = new Set([
    "DOCKET_LOADED",
    "DETONATING",
    "CHECKPOINT_RESTORED",
    "APIFY_EVIDENCE",
    "PINECONE_PRECEDENT",
    "SYSTEM1_GATE",
    "VERDICT_STAMPED",
    "ARCHIVED",
  ]);
  const BUDGET_BUCKETS = ["openrouter", "apify", "pinecone_rerank"];
  const CONNECTOR_BUCKET = { openrouter: "openrouter", apify: "apify", pinecone: "pinecone_rerank" };
  const AUTO_CLEAR_BELOW = 0.25;
  const HARD_STOP_ABOVE = 0.72;
  const REBUTTAL_MAX = 2000;
  const CASES_POLL_MS = 5000;
  const STATUS_POLL_MS = 10000;
  const TOKEN_KEY = "gobble-court.admin-token";

  const enc = encodeURIComponent;
  const ROUTES = {
    health: () => "/health",
    hud: () => "/api/hud",
    cases: () => "/api/cases",
    docket: () => "/api/docket",
    docketPoll: () => "/api/docket/poll",
    caseDetail: (id) => `/api/cases/${enc(id)}`,
    caseStream: (id) => `/api/cases/${enc(id)}/stream`,
    mugshot: (id, v) => `/api/cases/${enc(id)}/mugshot.svg?v=${enc(v)}`,
    appeal: (id) => `/api/appeal/${enc(id)}`,
    archiveGithub: (id) => `/api/archive-github/${enc(id)}`,
  };

  const ERROR_TITLES = {
    0: "The Wire Is Down",
    400: "Objection: Malformed Filing",
    403: "Chambers Closed: Admin Token Required",
    404: "Not Found in the Record",
    409: "Out of Order: Case Still in Session",
    422: "Filing Rejected by the Clerk",
    429: "Budget Recess: Too Many Requests",
    500: "The Bench Has Fainted",
    502: "Gateway Dispute",
    503: "Clerk Unavailable",
  };

  // ------------------------------------------------------------------ //
  // State
  // ------------------------------------------------------------------ //
  const state = {
    mode: "repo",
    cases: [],
    docketSig: "",
    selectedId: null,
    record: null,
    viewVersion: null,
    events: [],
    seen: new Set(),
    es: null,
    esCaseId: null,
    reloadTimer: null,
    stampKey: null,
    mugshotSrc: null,
  };

  // ------------------------------------------------------------------ //
  // Small helpers
  // ------------------------------------------------------------------ //
  const $ = (id) => document.getElementById(id);

  function h(tag, props, ...children) {
    const node = document.createElement(tag);
    if (props) {
      for (const [key, value] of Object.entries(props)) {
        if (value === null || value === undefined || value === false) continue;
        if (key === "class") node.className = value;
        else if (key === "text") node.textContent = String(value);
        else if (key === "dataset") Object.assign(node.dataset, value);
        else if (key.startsWith("on") && typeof value === "function") node.addEventListener(key.slice(2), value);
        else node.setAttribute(key, value === true ? "" : String(value));
      }
    }
    for (const child of children.flat()) {
      if (child === null || child === undefined || child === false) continue;
      node.append(child instanceof Node ? child : String(child));
    }
    return node;
  }

  /** replaceChildren that drops null/false children instead of printing "null". */
  function put(node, ...children) {
    node.replaceChildren(...children.flat().filter((c) => c !== null && c !== undefined && c !== false));
    return node;
  }

  const svgNS = "http://www.w3.org/2000/svg";
  function s(tag, attrs, text) {
    const node = document.createElementNS(svgNS, tag);
    for (const [k, v] of Object.entries(attrs || {})) node.setAttribute(k, String(v));
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function fmt(value, digits = 2) {
    const n = Number(value);
    return value === null || value === undefined || Number.isNaN(n) ? "—" : n.toFixed(digits);
  }

  function pct(value) {
    const n = Number(value);
    return value === null || value === undefined || Number.isNaN(n) ? "—" : `${n.toFixed(1)}%`;
  }

  function clamp01(value) {
    const n = Number(value);
    return Number.isFinite(n) ? Math.min(1, Math.max(0, n)) : 0;
  }

  function timeOf(ts) {
    const d = new Date(ts);
    return Number.isNaN(d.getTime()) ? "--:--:--" : d.toLocaleTimeString("en-GB", { hour12: false });
  }

  function dateOf(ts) {
    const d = new Date(ts);
    return Number.isNaN(d.getTime()) ? "—" : d.toISOString().slice(0, 10);
  }

  /** Absolute http(s) URL or null: exhibits and GitHub links only. */
  function externalUrl(url) {
    if (typeof url !== "string" || !/^https?:\/\//i.test(url.trim())) return null;
    try {
      return new URL(url.trim()).href;
    } catch {
      return null;
    }
  }

  /** Local archive URL (/archive/<file>) or null. Decrees never leave this host. */
  function archiveUrl(url) {
    return typeof url === "string" && /^\/archive\/[A-Za-z0-9][A-Za-z0-9._-]*\.(pdf|md)$/.test(url) ? url : null;
  }

  function reducedMotion() {
    return window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  }

  function plural(n, word) {
    return `${n} ${word}${n === 1 ? "" : "s"}`;
  }

  // ------------------------------------------------------------------ //
  // API
  // ------------------------------------------------------------------ //
  class ApiError extends Error {
    constructor(status, message) {
      super(message);
      this.status = status;
    }
  }

  function formatDetail(data) {
    if (data === null || data === undefined) return "";
    if (typeof data === "string") return data.slice(0, 400);
    const detail = data.detail;
    if (typeof detail === "string") return detail;
    if (Array.isArray(detail)) {
      return detail
        .map((e) => {
          const loc = (e.loc || []).filter((p) => p !== "body").join(".");
          return `${loc ? `${loc}: ` : ""}${e.msg || ""}`;
        })
        .join("; ");
    }
    return JSON.stringify(detail ?? data).slice(0, 400);
  }

  async function api(url, { method = "GET", body, headers = {} } = {}) {
    const opts = { method, headers: { Accept: "application/json", ...headers } };
    if (body !== undefined) {
      opts.headers["Content-Type"] = "application/json";
      opts.body = JSON.stringify(body);
    }
    let resp;
    try {
      resp = await fetch(url, opts);
    } catch {
      throw new ApiError(0, "the clerk could not be reached (network error)");
    }
    const text = await resp.text();
    let data = null;
    if (text) {
      try {
        data = JSON.parse(text);
      } catch {
        data = text;
      }
    }
    if (!resp.ok) throw new ApiError(resp.status, formatDetail(data) || resp.statusText || "request failed");
    return data;
  }

  // ------------------------------------------------------------------ //
  // Ink banners (inline, never a browser popup)
  // ------------------------------------------------------------------ //
  function banner(kind, code, title, message, { key, timeout } = {}) {
    const host = $("banners");
    if (key) dismissBanner(key);
    for (const existing of host.children) {
      if (existing.dataset.sig === `${title}|${message}`) return existing;
    }
    const node = h(
      "div",
      {
        class: `banner banner-${kind}`,
        role: kind === "error" ? "alert" : "status",
        dataset: { sig: `${title}|${message}`, key: key || "" },
      },
      h("span", { class: "banner-code", text: code }),
      h("div", null, h("p", { class: "banner-title", text: title }), message ? h("p", { class: "banner-msg", text: message }) : null),
      h("button", { type: "button", class: "banner-close", "aria-label": "Dismiss", text: "×", onclick: () => node.remove() }),
    );
    host.prepend(node);
    while (host.children.length > 4) host.lastElementChild.remove();
    if (timeout) setTimeout(() => node.remove(), timeout);
    return node;
  }

  function dismissBanner(key) {
    for (const node of [...$("banners").children]) if (node.dataset.key === key) node.remove();
  }

  function errorBanner(err, context, opts = {}) {
    const status = err instanceof ApiError ? err.status : 0;
    const kind = status === 429 || status === 409 ? "warn" : "error";
    banner(
      kind,
      status ? `HTTP ${status}` : "NET",
      ERROR_TITLES[status] || "The Court Encountered an Error",
      `${context}: ${err && err.message ? err.message : String(err)}`,
      opts,
    );
  }

  function notice(title, message, timeout = 7000) {
    banner("info", "CLERK", title, message, { timeout });
  }

  async function withBusy(button, fn) {
    if (button.disabled) return;
    button.disabled = true;
    button.classList.add("is-busy");
    button.setAttribute("aria-busy", "true");
    try {
      await fn();
    } finally {
      button.disabled = false;
      button.classList.remove("is-busy");
      button.removeAttribute("aria-busy");
    }
  }

  // ------------------------------------------------------------------ //
  // Masthead, status strip, HUD
  // ------------------------------------------------------------------ //
  function renderMastheadDate() {
    const today = new Date().toLocaleDateString("en-US", {
      weekday: "long",
      year: "numeric",
      month: "long",
      day: "numeric",
    });
    $("issue-date").textContent = today.toUpperCase();
  }

  function ollamaLabel(st) {
    if (!st) return { dot: "dot-unknown", text: "unknown", badge: "badge-neutral", word: "UNKNOWN" };
    const model = st.ollama_model || "gemma3:1b";
    if (st.ollama_ok && st.ollama_model_available) return { dot: "dot-ok", text: `${model} online`, badge: "badge-ok", word: "ONLINE" };
    if (st.ollama_ok) return { dot: "dot-warn", text: `${model} not pulled`, badge: "badge-warn", word: "NO MODEL" };
    return { dot: "dot-bad", text: `${model} offline`, badge: "badge-bad", word: "OFFLINE" };
  }

  function meter(name, budget) {
    const used = Number(budget?.used ?? 0);
    const limit = Number(budget?.limit ?? 0);
    const ratio = limit > 0 ? Math.min(1, used / limit) : 0;
    const fill = h("span", { class: `meter-fill${ratio >= 0.9 ? " bad" : ratio >= 0.6 ? " warn" : ""}` });
    fill.style.width = `${(ratio * 100).toFixed(1)}%`;
    return h(
      "div",
      { class: "meter", title: `${name}: ${used} of ${limit} used today (UTC)` },
      h("span", { class: "meter-name", text: name }),
      h(
        "span",
        {
          class: "meter-track",
          role: "meter",
          "aria-label": `${name} budget used`,
          "aria-valuemin": 0,
          "aria-valuemax": limit,
          "aria-valuenow": used,
        },
        fill,
      ),
      h("span", { class: "meter-text", text: `${used}/${limit}` }),
    );
  }

  function renderStatus(health, hud) {
    const ollama = health
      ? { ollama_ok: health.ollama_ok, ollama_model: health.ollama_model, ollama_model_available: health.ollama_model_available }
      : hud?.ollama;
    const ol = ollamaLabel(ollama);
    put($("st-ollama"), h("span", { class: `dot ${ol.dot}`, "aria-hidden": "true" }), ol.text);

    const cost = health?.total_cost_usd ?? hud?.total_cost_usd ?? 0;
    $("st-cost").textContent = `$${fmt(cost, 2)}`;

    if (!hud) return;
    const budgets = hud.budgets || {};
    put($("st-budgets"), ...BUDGET_BUCKETS.map((b) => meter(b, budgets[b])));

    const cases = Number(hud.cases_total || 0);
    $("st-coverage").textContent = cases ? pct(hud.evidence_coverage_pct) : "— (no verdicts)";
    $("st-schema").textContent = cases ? pct(hud.schema_valid_pct) : "— (no verdicts)";

    const q = hud.queue || {};
    let queueText;
    if (q.worker_alive === false) queueText = "worker down";
    else if (q.running) queueText = `${q.running_job || "trial"} · ${q.pending || 0} waiting`;
    else queueText = q.pending ? `${q.pending} waiting` : "idle";
    $("st-queue").textContent = queueText;

    renderHudTable(hud, ollama, ol);
  }

  function renderHudTable(hud, ollama, ol) {
    const budgets = hud.budgets || {};
    const rows = [];
    for (const [name, stats] of Object.entries(hud.connectors || {})) {
      const bucket = CONNECTOR_BUCKET[name];
      const budget = bucket ? budgets[bucket] : null;
      const calls = Number(stats.calls || 0);
      rows.push(
        h(
          "tr",
          null,
          h("td", { text: name }),
          h("td", { class: "num", text: String(calls) }),
          h("td", { class: "num", text: calls ? fmt(stats.avg_latency_ms, 1) : "—" }),
          h("td", { class: "num", text: calls ? pct(stats.success_pct) : "—" }),
          h("td", { class: "num", text: budget ? `${budget.remaining}/${budget.limit}` : "no cap" }),
        ),
      );
    }
    rows.push(
      h(
        "tr",
        { title: ollama?.ollama_url ? `Local Ollama at ${ollama.ollama_url}` : "Local Ollama" },
        h("td", { text: "ollama" }),
        h("td", { class: "num", text: "—" }),
        h("td", { class: "num", text: "—" }),
        h("td", { class: "num" }, h("span", { class: `badge ${ol.badge}`, text: ol.word })),
        h("td", { class: "num", text: "local · $0" }),
      ),
    );
    put($("hud-rows"), ...rows);

    const s1 = hud.system1 || {};
    $("hud-foot").textContent =
      `Budget day ${hud.budget_day_utc || "—"} UTC · ${plural(Number(hud.cases_total || 0), "verdict")} recorded · ` +
      `System-1 ${s1.engine || "deterministic_local"} ($${fmt(s1.cost_usd ?? 0, 2)}) · total $${fmt(hud.total_cost_usd ?? 0, 2)}`;
  }

  async function refreshStatus() {
    const [health, hud] = await Promise.allSettled([api(ROUTES.health()), api(ROUTES.hud())]);
    const healthVal = health.status === "fulfilled" ? health.value : null;
    const hudVal = hud.status === "fulfilled" ? hud.value : null;
    renderStatus(healthVal, hudVal);
    if (!healthVal && !hudVal) {
      errorBanner(health.reason, "Status check", { key: "poll-status" });
    } else {
      dismissBanner("poll-status");
    }
  }

  // ------------------------------------------------------------------ //
  // Docket (left column)
  // ------------------------------------------------------------------ //
  function stampFor(verdict, status) {
    if (verdict === "ROAST") return { cls: "stamp-roast", text: "ROASTED" };
    if (verdict === "PARDON") return { cls: "stamp-pardon", text: "PARDONED" };
    if (ACTIVE.has(status)) return { cls: "stamp-pending", text: "IN SESSION" };
    if (status === "error") return { cls: "stamp-error", text: "MISTRIAL" };
    return { cls: "stamp-pending", text: "PENDING" };
  }

  function renderDocket(force = false) {
    const sig = JSON.stringify([state.selectedId, state.cases.map((c) => [c.case_id, c.status, c.version, c.verdict])]);
    if (!force && sig === state.docketSig) return;
    state.docketSig = sig;

    const n = state.cases.length;
    $("docket-count").textContent = n ? `${plural(n, "case")} on the docket · newest first` : "The docket is empty.";
    $("docket-number").textContent = `Docket No. ${String(n).padStart(3, "0")}`;

    const list = $("docket-list");
    if (!n) {
      put(list, h("li", { class: "docket-empty", text: "No defendants yet. File a repository above." }));
    } else {
      put(list, 
        ...state.cases.map((c) => {
          const st = stampFor(c.verdict, c.status);
          const version = Number(c.version || 0);
          return h(
            "li",
            null,
            h(
              "button",
              {
                type: "button",
                class: "docket-item",
                "aria-current": c.case_id === state.selectedId ? "true" : "false",
                onclick: () => selectCase(c.case_id, { focus: true }),
              },
              h("span", { class: "docket-repo", text: c.repo || c.case_id }),
              h(
                "span",
                { class: "docket-meta" },
                `${c.case_id} · ${version ? `v${version}` : "v—"} · `,
                h("span", { class: `status-chip status-${c.status}`, text: c.status || "?" }),
              ),
              h("span", { class: `docket-stamp stamp stamp-mini ${st.cls}`, text: st.text }),
            ),
          );
        }),
      );
    }
    renderEmptyState();
  }

  async function refreshCases() {
    let data;
    try {
      data = await api(ROUTES.cases());
    } catch (err) {
      errorBanner(err, "Refreshing the docket", { key: "poll-cases" });
      return;
    }
    dismissBanner("poll-cases");
    state.cases = Array.isArray(data?.cases) ? data.cases : [];
    renderDocket();

    if (!state.selectedId) return;
    const summary = state.cases.find((c) => c.case_id === state.selectedId);
    if (!summary) return;
    // Pick up changes made elsewhere (another tab filed an appeal, etc.).
    if (!state.es && state.record && summary.updated_at !== state.record.updated_at) {
      loadCase(state.selectedId);
    }
  }

  function renderEmptyState() {
    const hasCase = Boolean(state.selectedId && state.record);
    $("empty-state").hidden = hasCase;
    $("case-view").hidden = !hasCase;
    $("empty-hint").textContent = state.cases.length
      ? "Select a case from the docket, or file a new repository above."
      : "Try a quick-fill sample: one click fills the repo box, then File Docket.";
  }

  // ------------------------------------------------------------------ //
  // Case selection + loading
  // ------------------------------------------------------------------ //
  function resetCaseState() {
    detachStream();
    clearTimeout(state.reloadTimer);
    state.record = null;
    state.viewVersion = null;
    state.events = [];
    state.seen = new Set();
    state.stampKey = null;
    state.mugshotSrc = null;
    put($("event-log"));
  }

  async function selectCase(caseId, { focus = false } = {}) {
    if (state.selectedId !== caseId) {
      resetCaseState();
      state.selectedId = caseId;
    }
    try {
      history.replaceState(null, "", `#case=${enc(caseId)}`);
    } catch {
      /* file:// or sandboxed iframe */
    }
    renderDocket(true);
    await loadCase(caseId);
    if (focus && state.record) $("chamber-col").focus({ preventScroll: window.innerWidth > 1180 });
  }

  async function loadCase(caseId) {
    let record;
    try {
      record = await api(ROUTES.caseDetail(caseId));
    } catch (err) {
      if (state.selectedId !== caseId) return;
      errorBanner(err, `Loading case ${caseId}`, { key: "load-case" });
      if (err.status === 404) {
        resetCaseState();
        state.selectedId = null;
        renderDocket(true);
      }
      return;
    }
    if (state.selectedId !== caseId) return; // user moved on
    dismissBanner("load-case");
    state.record = record;
    addEvents(record.events || []);
    renderCase();
    if (ACTIVE.has(record.status)) attachStream(caseId);
    else if (state.es) detachStream();
  }

  function scheduleReload() {
    clearTimeout(state.reloadTimer);
    const id = state.selectedId;
    state.reloadTimer = setTimeout(() => {
      if (id && id === state.selectedId) loadCase(id);
    }, 450);
  }

  // ------------------------------------------------------------------ //
  // SSE
  // ------------------------------------------------------------------ //
  function setStreamStatus(text, live = false) {
    const node = $("stream-status");
    node.textContent = text;
    node.classList.toggle("live", live);
  }

  function detachStream() {
    if (state.es) {
      state.es.onmessage = null;
      state.es.onerror = null;
      state.es.onopen = null;
      state.es.close();
    }
    state.es = null;
    state.esCaseId = null;
    setStreamStatus("idle");
  }

  function attachStream(caseId) {
    if (state.es && state.esCaseId === caseId) return;
    detachStream();
    const es = new EventSource(ROUTES.caseStream(caseId));
    state.es = es;
    state.esCaseId = caseId;
    setStreamStatus("connecting", true);

    es.onopen = () => {
      if (state.es === es) setStreamStatus("live", true);
    };

    es.onmessage = (msg) => {
      if (state.es !== es) return;
      let evt;
      try {
        evt = JSON.parse(msg.data);
      } catch {
        return;
      }
      if (!evt || typeof evt !== "object" || !evt.type) return;
      addEvents([evt]);
      if (TERMINAL.has(evt.type)) {
        detachStream();
        setStreamStatus("closed");
        onTerminal(caseId, evt);
        return;
      }
      if (RELOAD_EVENTS.has(evt.type)) scheduleReload();
    };

    es.onerror = async () => {
      if (state.es !== es) return;
      if (es.readyState === EventSource.CLOSED) {
        detachStream();
        loadCase(caseId);
        return;
      }
      // The browser is about to reconnect with Last-Event-ID. If the case has
      // already finished, stop it from looping on a closed stream.
      setStreamStatus("reconnecting", true);
      try {
        const record = await api(ROUTES.caseDetail(caseId));
        if (state.es === es && !ACTIVE.has(record.status)) {
          detachStream();
          if (state.selectedId === caseId) {
            state.record = record;
            addEvents(record.events || []);
            renderCase();
          }
        }
      } catch {
        /* keep the browser's automatic retry */
      }
    };
  }

  function onTerminal(caseId, evt) {
    if (evt.type === "ERROR") {
      banner("warn", "ERROR", "Mistrial Declared", `${caseId}: ${evt.data?.error || "the trial failed"}`, { key: `err-${caseId}` });
    } else {
      const d = evt.data || {};
      notice("Verdict Stamped", `${caseId} · v${d.version ?? "?"} · ${d.verdict === "ROAST" ? "ROASTED" : d.verdict === "PARDON" ? "PARDONED" : d.verdict || ""}`);
    }
    if (state.selectedId === caseId) {
      state.viewVersion = null;
      loadCase(caseId);
    }
    refreshCases();
    refreshStatus();
  }

  // ------------------------------------------------------------------ //
  // Event log + stepper
  // ------------------------------------------------------------------ //
  function describe(evt) {
    const d = evt.data || {};
    const parts = (...xs) => xs.filter((x) => x !== null && x !== undefined && x !== false && x !== "").join(" · ");
    switch (evt.type) {
      case "DOCKET_LOADED":
        return parts(d.defendant?.full_name, plural((d.exhibits || []).length, "exhibit"), `README ${d.readme_chars ?? 0} chars`);
      case "CHECKPOINT_CREATED":
        return parts(`checkpoint ${d.checkpoint_id || "?"}`);
      case "CHECKPOINT_RESTORED":
        if (d.skipped) return parts("skipped", d.detail);
        return parts(d.checkpoint_id, `restored=${d.restored ? "yes" : "no"}`, d.detail, d.error);
      case "DETONATING":
        return parts(
          d.step,
          d.ecosystem && `ecosystem=${d.ecosystem}`,
          d.trace_mode && `trace=${d.trace_mode}`,
          typeof d.count === "number" && `count=${d.count}`,
          d.exit_code !== undefined && d.exit_code !== null && `exit=${d.exit_code}`,
          Array.isArray(d.lifecycle_scripts) && plural(d.lifecycle_scripts.length, "lifecycle script"),
          Array.isArray(d.exhibits) && plural(d.exhibits.length, "exhibit"),
          d.checkpoint_id && `checkpoint=${d.checkpoint_id}`,
          d.skip_dynamic && "skip_dynamic",
          d.error && `error: ${d.error}`,
        );
      case "APIFY_EVIDENCE":
        return plural(Number(d.count || 0), "web exhibit");
      case "PINECONE_PRECEDENT":
        return plural(Number(d.count || 0), "precedent");
      case "SYSTEM1_GATE":
        return parts(`risk ${fmt(d.risk_score)}`, d.route && `route ${d.route}`);
      case "DELIBERATING":
        return parts(
          d.stage,
          d.engine && `engine=${d.engine}`,
          typeof d.ruling === "string" && `ruling=${d.ruling}`,
          typeof d.schema_valid === "boolean" && `schema_valid=${d.schema_valid}`,
          d.attempts && `attempts=${d.attempts}`,
          d.overridden && "overridden by guardrail",
        );
      case "VERDICT_STAMPED":
        return parts(
          `v${d.version}`,
          d.verdict,
          `model-reported conf ${fmt(d.model_reported_confidence)}`,
          plural((d.charges || []).length, "charge"),
        );
      case "ARCHIVED":
        return parts(`v${d.version} decree filed`, d.precedent_upserted && "precedent upserted");
      case "DONE":
        return parts(`v${d.version}`, d.verdict);
      case "ERROR":
        return d.error || "error";
      default:
        return "";
    }
  }

  function logLine(evt) {
    const job = typeof evt.job === "string" && evt.job.startsWith("appeal") ? `[${evt.job}] ` : "";
    return h(
      "li",
      null,
      h("span", { class: "log-ts", text: timeOf(evt.ts) }),
      h("span", { class: `log-type t-${evt.type}`, text: evt.type }),
      h("span", { class: "log-detail", text: `${job}${describe(evt)}` }),
    );
  }

  function addEvents(events) {
    const log = $("event-log");
    let appended = false;
    let outOfOrder = false;
    for (const evt of events) {
      const seq = Number(evt?.seq);
      if (!Number.isFinite(seq) || state.seen.has(seq)) continue;
      state.seen.add(seq);
      const last = state.events[state.events.length - 1];
      if (last && Number(last.seq) > seq) outOfOrder = true;
      state.events.push(evt);
      if (!outOfOrder) log.append(logLine(evt));
      appended = true;
    }
    if (outOfOrder) {
      state.events.sort((a, b) => Number(a.seq) - Number(b.seq));
      put(log, ...state.events.map(logLine));
    }
    if (!state.events.length) {
      put(log, h("li", { class: "log-empty", text: "No courtroom events yet." }));
    } else if (appended) {
      const empty = log.querySelector(".log-empty");
      if (empty) empty.remove();
      log.scrollTop = log.scrollHeight;
    }
    renderStepper();
  }

  function renderStepper() {
    const record = state.record;
    const lastEvt = state.events[state.events.length - 1];
    const job = lastEvt?.job || record?.job || "trial";
    const evts = state.events.filter((e) => (e.job || "trial") === job);
    const isAppeal = typeof job === "string" && job.startsWith("appeal");
    const ended = evts.some((e) => TERMINAL.has(e.type));
    const errored = evts.some((e) => e.type === "ERROR");
    const active = record ? ACTIVE.has(record.status) : false;

    let lastSeenIdx = -1;
    STEPS.forEach((step, i) => {
      if (evts.some((e) => e.type === step)) lastSeenIdx = i;
    });

    let failedMarked = false;
    const items = STEPS.map((step, i) => {
      const seen = evts.filter((e) => e.type === step);
      let cls = "";
      let label = step;
      if (seen.length) {
        cls = "is-done";
        if (step === "CHECKPOINT_RESTORED") {
          const last = seen[seen.length - 1].data || {};
          if (last.skipped) cls = "is-skipped";
          else if (last.restored === false) {
            cls = "is-failed";
            label = `${step} (FAILED)`;
          }
        }
      } else if (isAppeal && (step === "CHECKPOINT_CREATED" || step === "DETONATING")) {
        cls = "is-skipped";
      } else if (errored && !failedMarked && i > lastSeenIdx) {
        cls = "is-failed";
        failedMarked = true;
      } else if (ended || (!active && evts.length && i < lastSeenIdx)) {
        cls = "is-skipped";
      } else if (active && i === lastSeenIdx + 1) {
        cls = "is-active";
      }
      return h("li", { class: `step ${cls}`, text: label });
    });
    put($("stepper"), ...items);
  }

  // ------------------------------------------------------------------ //
  // Case rendering (center column)
  // ------------------------------------------------------------------ //
  function versionsOf(record) {
    return [...(record?.versions || [])].sort((a, b) => Number(a.version) - Number(b.version));
  }

  function currentView(record) {
    const versions = versionsOf(record);
    let entry = null;
    if (state.viewVersion !== null) entry = versions.find((v) => Number(v.version) === state.viewVersion) || null;
    if (!entry) entry = versions[versions.length - 1] || null;
    const isLatest = !entry || entry === versions[versions.length - 1];
    return { entry, verdict: entry?.verdict || record?.verdict || null, isLatest, versions };
  }

  function renderCase() {
    const record = state.record;
    renderEmptyState();
    if (!record) return;
    const view = currentView(record);
    renderDefendant(record, view);
    renderForensics(record);
    renderGauge(record);
    renderBriefs(record, view);
    renderCharges(record, view);
    renderExhibits(record, view);
    renderPrecedents(record, view);
    renderUncle(record, view);
    renderDecrees(record, view);
    renderAppealForm();
    renderAdmin();
    renderStepper();
  }

  function renderDefendant(record, view) {
    const def = record.defendant || {};
    const name = def.full_name || record.request?.repo || record.case_id;
    const link = $("def-link");
    // Let long slugs break after the slash rather than mid-word.
    const [owner, ...rest] = String(name).split("/");
    put(link, owner, rest.length ? "/" : null, rest.length ? h("wbr") : null, rest.join("/"));
    const href = externalUrl(def.html_url) || externalUrl(`https://github.com/${record.request?.repo || ""}`);
    if (href) link.setAttribute("href", href);
    else link.removeAttribute("href");

    $("def-case-id").textContent = `Case ${record.case_id} · filed ${dateOf(record.created_at)}${record.request?.skip_dynamic ? " · static-only" : ""}`;
    $("def-desc").textContent = def.description || (record.defendant ? "" : "The clerk is fetching the defendant's record…");

    const meta = [
      ["Days idle", def.days_idle ?? "—"],
      ["Language", def.language || "—"],
      ["Stars", def.stars ?? "—"],
      ["Last push", def.pushed_at ? dateOf(def.pushed_at) : "—"],
      ["Archived", record.defendant ? (def.archived ? "yes" : "no") : "—"],
      ["Status", record.status || "—"],
    ];
    if (record.github_archived) meta.push(["Court action", "archived on GitHub"]);
    const dl = $("def-meta");
    put(dl, ...meta.map(([k, v]) => h("div", null, h("dt", { text: k }), h("dd", { text: String(v) }))));
    if (href) {
      dl.append(
        h("div", null, h("dt", { text: "GitHub" }), h("dd", null, h("a", { href, target: "_blank", rel: "noopener noreferrer", text: "view on GitHub" }))),
      );
    }

    // Mugshot (cache-busted by version so an appeal re-stamps it).
    const bust = `${record.version || 0}-${record.verdict?.verdict || record.status || "pending"}`;
    const src = ROUTES.mugshot(record.case_id, bust);
    if (state.mugshotSrc !== src) {
      $("mugshot").src = src;
      state.mugshotSrc = src;
    }
    $("mugshot-caption").textContent = `${record.case_id} · ${record.version ? `v${record.version}` : "unsentenced"}`;

    // Verdict stamp.
    const active = ACTIVE.has(record.status);
    const verdict = view.verdict?.verdict || null;
    const st = active && view.isLatest ? stampFor(null, record.status) : stampFor(verdict, record.status);
    const stamp = $("verdict-stamp");
    stamp.className = `stamp ${st.cls}`;
    stamp.textContent = st.text;
    const key = `${record.case_id}|${view.entry?.version || 0}|${st.text}`;
    if (state.stampKey !== key && !reducedMotion()) {
      void stamp.offsetWidth;
      stamp.classList.add("stamp-slam");
    }
    state.stampKey = key;

    const conf = $("verdict-confidence");
    conf.className = "confidence mono";
    if (view.verdict && !(active && view.isLatest)) {
      conf.textContent = `Model-reported confidence: ${fmt(view.verdict.model_reported_confidence)}${view.entry ? ` · v${view.entry.version}` : ""}`;
    } else if (record.status === "error") {
      conf.textContent = `Mistrial: ${record.error || "unknown error"}`;
      conf.classList.add("ink-roast");
    } else if (active) {
      conf.textContent = record.pending_appeal ? `Appeal v${record.pending_appeal.version} in session…` : "Deliberations in progress…";
    } else {
      conf.textContent = "—";
    }
  }

  function badge(text, kind) {
    return h("span", { class: `badge badge-${kind}`, text });
  }

  function kvList(pairs) {
    return h("dl", { class: "kv" }, ...pairs.flatMap(([k, v]) => [h("dt", { text: k }), h("dd", null, v instanceof Node ? v : String(v))]));
  }

  function monoList(items, emptyText) {
    if (!items || !items.length) return h("p", { class: "placeholder", text: emptyText });
    return h("ul", { class: "mono-list" }, ...items.map((x) => h("li", { text: String(x) })));
  }

  function renderForensics(record) {
    const box = $("forensics");
    const det = record.detonation;
    if (!det) {
      let msg = "The chamber was not convened for this case.";
      if (ACTIVE.has(record.status)) msg = "Awaiting the Stunt Turkey's chamber report…";
      else if (record.status === "error") msg = "The trial ended before the chamber filed a report.";
      put(box, h("h4", { text: "Structured forensics" }), h("p", { class: "placeholder", text: msg }));
      return;
    }

    const restored = det.checkpoint_id
      ? det.checkpoint_restored
        ? badge("RESTORED", "ok")
        : badge("NOT RESTORED", "bad")
      : badge("NO CHECKPOINT", "neutral");
    const traceKind = det.trace_mode === "strace" ? "ok" : det.trace_mode === "logs_only" ? "warn" : "neutral";
    const network = det.network_isolated ? badge("ISOLATED", "ok") : badge("NOT ISOLATED", "bad");

    const egress = det.egress_attempts || [];
    const egressNode = egress.length
      ? h(
          "div",
          { class: "table-scroll" },
          h(
            "table",
            { class: "ledger mono" },
            h(
              "thead",
              null,
              h("tr", null, ...["IP", "Port", "Family", "Result", "Count"].map((t) => h("th", { scope: "col", text: t }))),
            ),
            h(
              "tbody",
              null,
              ...egress.map((a) =>
                h(
                  "tr",
                  null,
                  h("td", { text: a.ip }),
                  h("td", { class: "num", text: a.port ?? "?" }),
                  h("td", { text: a.family || "" }),
                  h("td", { text: a.result || "?" }),
                  h("td", { class: "num", text: a.count ?? 1 }),
                ),
              ),
            ),
          ),
        )
      : h("p", { class: "placeholder", text: "No outbound connect() observed." });

    put(box, 
      h("h4", { text: "Structured forensics" }),
      kvList([
        ["checkpoint_id", det.checkpoint_id || "—"],
        ["checkpoint_restored", restored],
        ["ecosystem", det.ecosystem || "unknown"],
        ["trace_mode", badge(det.trace_mode || "skipped", traceKind)],
        ["network_isolated", network],
        ["todo_shame_count", det.todo_shame_count ?? 0],
        ["exit_code", det.exit_code ?? "—"],
        ["duration", `${fmt(Number(det.duration_ms || 0) / 1000, 1)} s${det.timed_out ? " (timed out)" : ""}`],
        ["sprite", det.sprite_name || "gobble-stunt"],
      ]),
      h("h4", { text: `Lifecycle scripts (${(det.lifecycle_scripts || []).length})` }),
      monoList(det.lifecycle_scripts, "None detected."),
      h("h4", { text: `Egress attempts (${egress.length})` }),
      egressNode,
      h("h4", { text: `Unexpected writes (${(det.unexpected_writes || []).length})` }),
      monoList(det.unexpected_writes, "None outside the trial directory."),
      det.errors && det.errors.length ? h("h4", { text: "Chamber notes" }) : null,
      det.errors && det.errors.length ? monoList(det.errors, "") : null,
    );
  }

  // ---- Gauge --------------------------------------------------------- //
  const G = { cx: 120, cy: 120, r: 94 };

  function polar(score, r) {
    const a = Math.PI * (1 - score);
    return [G.cx + r * Math.cos(a), G.cy - r * Math.sin(a)];
  }

  function arcPath(s0, s1, r) {
    const [x0, y0] = polar(s0, r);
    const [x1, y1] = polar(s1, r);
    const large = s1 - s0 > 0.5 ? 1 : 0;
    return `M ${x0.toFixed(2)} ${y0.toFixed(2)} A ${r} ${r} 0 ${large} 1 ${x1.toFixed(2)} ${y1.toFixed(2)}`;
  }

  function buildGauge() {
    const svg = $("gauge");
    const zones = [
      [0, AUTO_CLEAR_BELOW, "zone-clear", "AUTO-CLEAR"],
      [AUTO_CLEAR_BELOW, HARD_STOP_ABOVE, "zone-escalate", "ESCALATE"],
      [HARD_STOP_ABOVE, 1, "zone-stop", "HARD STOP"],
    ];
    for (const [a, b, cls, label] of zones) {
      svg.append(s("path", { d: arcPath(a, b, G.r), class: `zone ${cls}` }));
      const mid = (a + b) / 2;
      const [lx, ly] = polar(mid, G.r + 20);
      const anchor = mid < 0.4 ? "end" : mid > 0.6 ? "start" : "middle";
      svg.append(s("text", { x: lx.toFixed(1), y: (ly + 2).toFixed(1), class: "zone-label", "text-anchor": anchor }, label));
    }
    svg.append(s("path", { d: arcPath(0, 1, G.r + 8), class: "rim" }));
    svg.append(s("path", { d: arcPath(0, 1, G.r - 8), class: "rim" }));

    for (let i = 0; i <= 20; i += 1) {
      const v = i / 20;
      const major = i % 2 === 0;
      const [x0, y0] = polar(v, G.r - 8);
      const [x1, y1] = polar(v, G.r - (major ? 16 : 12));
      svg.append(s("line", { x1: x0, y1: y0, x2: x1, y2: y1, class: `tick${major ? " tick-major" : ""}` }));
    }
    for (const v of [0, AUTO_CLEAR_BELOW, 0.5, HARD_STOP_ABOVE, 1]) {
      const [x, y] = polar(v, G.r - 26);
      svg.append(s("text", { x: x.toFixed(1), y: (y + 3).toFixed(1), class: "tick-label" }, v.toFixed(2)));
    }
    svg.append(s("text", { x: G.cx, y: G.cy + 22, class: "zone-label", "text-anchor": "middle" }, "SYSTEM-1 · NOISY-OR · $0.00"));

    const needle = s("g", { class: "needle", id: "gauge-needle" });
    needle.append(s("line", { x1: G.cx + 12, y1: G.cy, x2: G.cx - (G.r - 14), y2: G.cy }));
    needle.append(
      s("polygon", {
        points: `${G.cx - (G.r - 6)},${G.cy} ${G.cx - (G.r - 18)},${G.cy - 3.5} ${G.cx - (G.r - 18)},${G.cy + 3.5}`,
      }),
    );
    svg.append(needle);
    svg.append(s("circle", { cx: G.cx, cy: G.cy, r: 7, class: "hub" }));
    svg.append(s("circle", { cx: G.cx, cy: G.cy, r: 2.5, class: "hub-inner" }));
    svg.classList.add("is-empty");
  }

  function renderGauge(record) {
    const s1 = record.system1 || null;
    const gate = s1?.gate || {};
    const bd = s1?.breakdown || {};
    const svg = $("gauge");
    const needle = $("gauge-needle");
    const score = gate.risk_score ?? bd.risk_score;
    const hasScore = score !== null && score !== undefined;

    svg.classList.toggle("is-empty", !hasScore);
    needle.style.transform = `rotate(${(clamp01(score) * 180).toFixed(2)}deg)`;
    $("gauge-title").textContent = hasScore ? `System-1 risk score ${fmt(score)} (${gate.route || bd.route})` : "System-1 risk score: no reading yet";
    $("gauge-score").textContent = hasScore ? fmt(score) : "—";

    const route = gate.route || bd.route || null;
    const routeNode = $("gauge-route");
    routeNode.className = `route-badge ${route ? `route-${route}` : "route-none"}`;
    routeNode.textContent = route ? route : ACTIVE.has(record.status) ? "AWAITING GATE" : "NO READING";

    $("gauge-engine").textContent = s1
      ? `${bd.engine || "deterministic_local"} · ${bd.model || "system1-deterministic"} · ${bd.combination || "noisy_or"} · ${fmt(gate.latency_ms ?? bd.latency_ms, 3)} ms · $${fmt(bd.cost_usd ?? 0, 2)}`
      : "";

    const signals = bd.signals || {};
    const raw = s1?.raw_signals || {};
    put($("signal-rows"), 
      ...SIGNALS.map((name) => {
        const sig = signals[name] || (name in raw ? { value: raw[name] } : null);
        const value = sig ? clamp01(sig.value) : null;
        const fill = h("span", { class: `signal-fill${value >= 0.67 ? " lvl-high" : value >= 0.34 ? " lvl-mid" : ""}` });
        fill.style.width = `${((value || 0) * 100).toFixed(1)}%`;
        const track = h("span", { class: "signal-track", role: "img", "aria-label": `${name} ${value === null ? "no reading" : fmt(value)}` }, fill);
        if (sig && sig.weight !== undefined) {
          const mark = h("span", { class: "signal-weight", title: `weight ${fmt(sig.weight)}` });
          mark.style.left = `${(clamp01(sig.weight) * 100).toFixed(1)}%`;
          track.append(mark);
        }
        return h(
          "tr",
          null,
          h("td", { text: name }),
          h("td", null, h("span", { class: "signal-bar" }, track, h("span", { class: "mono", text: value === null ? "—" : fmt(value) }))),
          h("td", { class: "num mono", text: sig && sig.weight !== undefined ? fmt(sig.weight) : "—" }),
          h("td", { class: "num mono", text: sig && sig.contribution !== undefined ? fmt(sig.contribution, 3) : "—" }),
        );
      }),
    );

    const reasons = gate.reasons || [];
    put($("gauge-reasons"), ...reasons.map((r) => h("li", { text: r })));
  }

  // ---- Briefs, charges, exhibits, precedents, uncle ------------------ //
  function placeholderFor(record, what) {
    if (ACTIVE.has(record.status)) return `${what} is being drafted…`;
    if (record.status === "error") return `No ${what.toLowerCase()} was filed before the mistrial.`;
    return `No ${what.toLowerCase()} on file.`;
  }

  function paragraphs(text) {
    return String(text)
      .split(/\n\s*\n/)
      .map((p) => p.trim())
      .filter(Boolean)
      .map((p) => h("p", { text: p }));
  }

  function renderBriefs(record, view) {
    const v = view.verdict;
    const pro = $("brief-prosecution");
    const def = $("brief-defense");
    put(pro, ...(v?.prosecutor_brief ? paragraphs(v.prosecutor_brief) : [h("p", { class: "placeholder", text: placeholderFor(record, "The prosecution's brief") })]));
    put(def, ...(v?.defense_brief ? paragraphs(v.defense_brief) : [h("p", { class: "placeholder", text: placeholderFor(record, "The defense's brief") })]));
  }

  function evidenceOf(record, view) {
    return view.verdict?.evidence || record.evidence || [];
  }

  function renderCharges(record, view) {
    const charges = view.verdict?.charges || [];
    const known = new Set(evidenceOf(record, view).map((e) => e.id));
    const list = $("charges");
    if (!charges.length) {
      put(list, h("li", { class: "placeholder", text: view.verdict ? "No charges were brought. The defendant walks." : placeholderFor(record, "The charge sheet") }));
      return;
    }
    put(list, 
      ...charges.map((c) =>
        h(
          "li",
          { class: "charge" },
          h("span", { class: "charge-id", text: c.id }),
          h(
            "div",
            null,
            h("h4", { class: "charge-title" }, c.title, h("span", { class: `badge sev-${c.severity}`, text: String(c.severity || "").replace("_", " ") })),
            c.description ? h("p", { class: "charge-desc", text: c.description }) : null,
            h(
              "div",
              { class: "chips" },
              h("span", { class: "chips-label", text: "Exhibits" }),
              ...(c.exhibit_refs || []).map((ref) => exhibitChip(ref, known.has(ref))),
            ),
          ),
        ),
      ),
    );
  }

  function exhibitChip(ref, exists) {
    return exists
      ? h("button", { type: "button", class: "chip", text: ref, title: `Show Exhibit ${ref} in the ledger`, onclick: () => flashExhibit(ref) })
      : h("span", { class: "chip chip-missing", text: ref, title: "Exhibit not in the ledger" });
  }

  function flashExhibit(id) {
    const row = document.querySelector(`#exhibit-rows tr[data-exhibit-id="${CSS.escape(id)}"]`);
    if (!row) return;
    row.scrollIntoView({ behavior: reducedMotion() ? "auto" : "smooth", block: "center" });
    row.classList.remove("is-flash");
    void row.offsetWidth;
    row.classList.add("is-flash");
    row.focus({ preventScroll: true });
  }

  function renderExhibits(record, view) {
    const evidence = evidenceOf(record, view);
    const kinds = record.exhibit_kinds || {};
    const body = $("exhibit-rows");
    if (!evidence.length) {
      put(body, h("tr", { class: "empty-row" }, h("td", { colspan: 4, text: placeholderFor(record, "The exhibit ledger") })));
      return;
    }
    put(body, 
      ...evidence.map((e) => {
        const url = externalUrl(e.url);
        return h(
          "tr",
          { dataset: { exhibitId: e.id }, tabindex: "-1" },
          h("td", { text: e.id }),
          h("td", null, e.source, kinds[e.id] ? h("div", { class: "muted", text: kinds[e.id] }) : null),
          h(
            "td",
            null,
            h("div", { class: "exhibit-title", text: e.title }),
            url ? h("a", { class: "exhibit-url", href: url, target: "_blank", rel: "noopener noreferrer nofollow", text: url }) : null,
          ),
          h("td", null, h("div", { class: "exhibit-excerpt", text: e.excerpt || "—" })),
        );
      }),
    );
  }

  function renderPrecedents(record, view) {
    const precedents = view.verdict?.precedents || record.precedents || [];
    const list = $("precedents");
    if (!precedents.length) {
      put(list, h("li", { class: "placeholder", text: ACTIVE.has(record.status) ? "The clerk is searching the reporters…" : "No precedents on point. A case of first impression." }));
      return;
    }
    put(list, 
      ...precedents.map((p) => {
        const st = p.verdict ? stampFor(p.verdict, "done") : null;
        return h(
          "li",
          { class: "precedent" },
          h("span", { class: "precedent-id", text: p.case_id }),
          h("span", { class: "precedent-summary", text: p.summary || "(no summary)" }),
          h(
            "span",
            { class: "precedent-score" },
            st ? h("span", { class: `stamp stamp-mini ${st.cls}`, text: st.text }) : null,
            h("div", { text: `score ${fmt(p.score, 3)}` }),
          ),
        );
      }),
    );
  }

  function renderUncle(record, view) {
    const quote = $("uncle-quote");
    const remark = view.verdict?.uncle_remark;
    if (!remark) {
      put(quote, h("p", { class: "placeholder", text: ACTIVE.has(record.status) ? "The Weird Uncle is clearing his throat…" : "The Weird Uncle had nothing to say. Unprecedented." }));
      return;
    }
    const exhibit = view.entry?.uncle_exhibit;
    const known = new Set(evidenceOf(record, view).map((e) => e.id));
    put(quote, 
      h("p", { text: remark }),
      h(
        "footer",
        null,
        "— The Weird Uncle, from the back of the gallery",
        exhibit ? h("span", null, " · citing ", exhibitChip(exhibit, known.has(exhibit))) : null,
      ),
    );
  }

  // ------------------------------------------------------------------ //
  // Right column: decrees, appeal, admin
  // ------------------------------------------------------------------ //
  function renderDecrees(record, view) {
    const { versions, entry } = view;
    const shown = entry ? Number(entry.version) : null;

    const vbox = $("versions");
    if (versions.length > 1) {
      put(vbox, 
        ...versions.map((v) =>
          h("button", {
            type: "button",
            class: "version-btn",
            "aria-pressed": Number(v.version) === shown ? "true" : "false",
            text: `v${v.version} · ${v.verdict?.verdict || "?"}`,
            onclick: () => {
              const latest = Number(versions[versions.length - 1].version);
              state.viewVersion = Number(v.version) === latest ? null : Number(v.version);
              renderCase();
            },
          }),
        ),
      );
    } else {
      put(vbox);
    }

    const links = $("decree-links");
    const fromRecord = (record.archive_urls || []).find((a) => Number(a.version) === shown) || {};
    const archive = entry?.archive || fromRecord;
    const pdf = archiveUrl(archive.pdf_url || fromRecord.pdf_url);
    const md = archiveUrl(archive.md_url || fromRecord.md_url);

    const decree = (label, url) => {
      const file = url.split("/").pop();
      return h(
        "div",
        null,
        h(
          "a",
          { class: "decree-link", href: url, target: "_blank", rel: "noopener" },
          h("span", { class: "decree-name", text: `${label} · v${shown}` }),
          h("span", { class: "decree-file", text: file }),
        ),
        h("div", { class: "decree-actions" }, h("a", { href: url, download: file, text: "download file" })),
      );
    };

    if (!entry) {
      put(links, h("p", { class: "muted", text: ACTIVE.has(record.status) ? "The decree will be filed when the verdict is stamped." : "No decree on file." }));
    } else if (!pdf && !md) {
      put(links, h("p", { class: "muted", text: `The archive write failed for v${shown}; no decree file is available.` }));
    } else {
      put(links, pdf ? decree("PDF Decree", pdf) : null, md ? decree("Markdown Dossier", md) : null);
    }

    const notes = $("version-notes");
    const parts = [];
    if (entry?.rebuttal) {
      parts.push(h("p", { class: "mono", text: `Rebuttal heard in v${entry.version}:` }), h("blockquote", { text: entry.rebuttal }));
    }
    if (entry?.engines) {
      const e = entry.engines;
      parts.push(
        kvList([
          ["judge", e.judge || "—"],
          ["prosecution", e.prosecution || "—"],
          ["defense", e.defense || "—"],
          ["rubric", e.rubric || "—"],
          ["uncle", e.uncle || "—"],
          ["schema_valid", entry.schema_valid ? badge("VALID", "ok") : badge("REPAIRED", "warn")],
          ["guardrail", entry.overridden ? badge("OVERRODE JUDGE", "warn") : badge("NONE", "neutral")],
        ]),
      );
    }
    put(notes, ...parts);
  }

  function renderAppealForm() {
    const record = state.record;
    const text = $("appeal-text").value;
    const len = text.length;
    const counter = $("appeal-counter");
    counter.textContent = `${len.toLocaleString("en-US")} / ${REBUTTAL_MAX.toLocaleString("en-US")}`;
    counter.className = `mono counter${len > REBUTTAL_MAX ? " over" : len >= REBUTTAL_MAX * 0.9 ? " near" : ""}`;

    const note = $("appeal-note");
    note.className = "mono form-note";
    let canAppeal = false;
    if (!record) note.textContent = "Select a decided case to appeal.";
    else if (ACTIVE.has(record.status)) note.textContent = "The case is in session. Appeals open once the verdict is stamped.";
    else if (!record.verdict) note.textContent = "There is no verdict to appeal yet.";
    else {
      canAppeal = true;
      if (record.appeal_error) {
        note.textContent = `Last appeal failed: ${record.appeal_error}`;
        note.classList.add("bad");
      } else {
        note.textContent = `Will be heard as v${Number(record.version || 1) + 1}. The Stunt checkpoint is restored first.`;
      }
    }
    $("btn-appeal").disabled = !(canAppeal && text.trim().length > 0 && len <= REBUTTAL_MAX);
  }

  async function submitAppeal(ev) {
    ev.preventDefault();
    const record = state.record;
    const text = $("appeal-text").value.trim();
    if (!record || !text) return;
    if (text.length > REBUTTAL_MAX) {
      banner("error", "FORM", ERROR_TITLES[400], `Rebuttals are limited to ${REBUTTAL_MAX.toLocaleString("en-US")} characters.`);
      return;
    }
    const caseId = record.case_id;
    await withBusy($("btn-appeal"), async () => {
      try {
        const resp = await api(ROUTES.appeal(caseId), { method: "POST", body: { rebuttal: text } });
        $("appeal-text").value = "";
        notice("Appeal Docketed", `${caseId} will be re-heard as v${resp.version}. Restoring the Stunt checkpoint…`);
        state.viewVersion = null;
        if (state.selectedId === caseId) await loadCase(caseId);
        refreshCases();
      } catch (err) {
        errorBanner(err, `Appeal for ${caseId}`);
      }
    });
    renderAppealForm();
  }

  function renderAdmin() {
    const record = state.record;
    const repo = record ? record.defendant?.full_name || record.request?.repo || record.case_id : null;
    $("admin-repo").textContent = repo || "the selected repository";
    const ready = Boolean(record) && $("admin-confirm").checked && $("admin-token").value.trim().length > 0;
    $("btn-admin").disabled = !ready;
  }

  async function submitAdmin(ev) {
    ev.preventDefault();
    const record = state.record;
    const token = $("admin-token").value.trim();
    if (!record || !token || !$("admin-confirm").checked) return;
    const caseId = record.case_id;
    const note = $("admin-note");
    await withBusy($("btn-admin"), async () => {
      try {
        const resp = await api(ROUTES.archiveGithub(caseId), {
          method: "POST",
          headers: { "X-Gobble-Admin": token },
          body: { confirm: true },
        });
        note.className = "mono form-note ok";
        note.textContent = `GitHub reports ${resp.repo} archived: ${resp.archived ? "yes" : "no"}.`;
        $("admin-confirm").checked = false;
        if (state.selectedId === caseId) loadCase(caseId);
      } catch (err) {
        note.className = "mono form-note bad";
        note.textContent = err.message;
        errorBanner(err, `Archiving ${caseId} on GitHub`);
      }
    });
    renderAdmin();
  }

  // ------------------------------------------------------------------ //
  // Intake
  // ------------------------------------------------------------------ //
  function setMode(mode) {
    state.mode = mode;
    for (const tab of document.querySelectorAll(".intake-tabs .tab")) {
      const on = tab.dataset.mode === mode;
      tab.setAttribute("aria-selected", on ? "true" : "false");
      tab.tabIndex = on ? 0 : -1;
    }
    for (const panel of document.querySelectorAll("[data-mode-panel]")) {
      panel.hidden = panel.dataset.modePanel !== mode;
    }
  }

  async function submitDocket(ev) {
    ev.preventDefault();
    const skip = $("in-skip").checked;
    let body;
    if (state.mode === "repo") {
      const repo = $("in-repo").value.trim();
      if (!repo) {
        banner("error", "FORM", ERROR_TITLES[400], "Enter a GitHub repo URL (https://github.com/owner/repo) or owner/repo.", { key: "form" });
        $("in-repo").focus();
        return;
      }
      body = { repo_url: repo, skip_dynamic: skip };
    } else {
      const user = $("in-user").value.trim().replace(/^@/, "");
      if (!user) {
        banner("error", "FORM", ERROR_TITLES[400], "Enter a GitHub username to scan.", { key: "form" });
        $("in-user").focus();
        return;
      }
      const limit = Math.min(10, Math.max(1, parseInt($("in-limit").value, 10) || 5));
      $("in-limit").value = String(limit);
      body = { github_username: user, limit, skip_dynamic: skip };
    }
    dismissBanner("form");
    await withBusy($("btn-file"), async () => {
      try {
        const resp = await api(ROUTES.docket(), { method: "POST", body });
        const ids = resp.case_ids || [];
        notice("Docket Filed", `${plural(Number(resp.queued || ids.length), "case")} docketed${skip ? " (static-only)" : ""}: ${ids.join(", ")}`);
        await refreshCases();
        if (ids.length) await selectCase(ids[0], { focus: true });
      } catch (err) {
        errorBanner(err, "Filing the docket");
      }
    });
  }

  async function pollQueue() {
    await withBusy($("btn-poll"), async () => {
      try {
        const resp = await api(ROUTES.docketPoll(), { method: "POST", body: {} });
        const ids = resp.case_ids || [];
        const skipped = resp.skipped || [];
        const invalid = resp.invalid || [];
        let msg = `${plural(ids.length, "case")} queued, ${skipped.length} already on the docket, ${invalid.length} invalid.`;
        if (invalid.length) msg += ` Invalid: ${invalid.slice(0, 5).join(", ")}${invalid.length > 5 ? "…" : ""}`;
        notice("Local Queue Polled", msg, 9000);
        await refreshCases();
        if (ids.length) await selectCase(ids[0]);
      } catch (err) {
        errorBanner(err, "Polling the local queue");
      }
    });
  }

  // ------------------------------------------------------------------ //
  // Wiring
  // ------------------------------------------------------------------ //
  function wire() {
    for (const tab of document.querySelectorAll(".intake-tabs .tab")) {
      tab.addEventListener("click", () => setMode(tab.dataset.mode));
      tab.addEventListener("keydown", (ev) => {
        if (ev.key !== "ArrowLeft" && ev.key !== "ArrowRight") return;
        const next = state.mode === "repo" ? "user" : "repo";
        setMode(next);
        document.querySelector(`.intake-tabs .tab[data-mode="${next}"]`).focus();
      });
    }
    for (const btn of document.querySelectorAll("[data-sample]")) {
      btn.addEventListener("click", () => {
        setMode("repo");
        const input = $("in-repo");
        input.value = btn.dataset.sample;
        input.focus();
      });
    }
    $("intake-form").addEventListener("submit", submitDocket);
    $("btn-poll").addEventListener("click", pollQueue);

    $("appeal-text").addEventListener("input", renderAppealForm);
    $("appeal-form").addEventListener("submit", submitAppeal);

    const token = $("admin-token");
    try {
      token.value = sessionStorage.getItem(TOKEN_KEY) || "";
    } catch {
      /* storage disabled */
    }
    token.addEventListener("input", () => {
      try {
        if (token.value) sessionStorage.setItem(TOKEN_KEY, token.value);
        else sessionStorage.removeItem(TOKEN_KEY);
      } catch {
        /* storage disabled */
      }
      renderAdmin();
    });
    $("admin-confirm").addEventListener("change", renderAdmin);
    $("admin-form").addEventListener("submit", submitAdmin);

    document.addEventListener("visibilitychange", () => {
      if (!document.hidden) {
        refreshCases();
        refreshStatus();
      }
    });
    window.addEventListener("beforeunload", detachStream);
  }

  function caseFromHash() {
    const m = /^#case=([^&]+)$/.exec(location.hash || "");
    if (!m) return null;
    try {
      return decodeURIComponent(m[1]);
    } catch {
      return null;
    }
  }

  async function init() {
    renderMastheadDate();
    buildGauge();
    wire();
    setMode("repo");
    renderAppealForm();
    renderAdmin();
    addEvents([]);
    refreshStatus();
    await refreshCases();
    const fromHash = caseFromHash();
    if (fromHash) selectCase(fromHash);

    setInterval(() => {
      if (!document.hidden) refreshCases();
    }, CASES_POLL_MS);
    setInterval(() => {
      if (!document.hidden) refreshStatus();
    }, STATUS_POLL_MS);
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
