/* ─────────────────────────────────────────────────────────────────────────
   Layer1 Backtest Dashboard — frontend
   ───────────────────────────────────────────────────────────────────────── */

const STATE = {
  sessionId:  null,
  prediction: null,
  entry:      null,
  stepTimes:  [],
  stepIdx:    0,
  charts: { spot: false, flow: false },
};

const PLOTLY_LAYOUT_BASE = {
  paper_bgcolor: "rgba(0,0,0,0)",
  plot_bgcolor:  "rgba(0,0,0,0)",
  font: { family: "-apple-system, BlinkMacSystemFont, 'Segoe UI', Inter, sans-serif",
          size: 12, color: "#1a1d29" },
  margin: { t: 24, r: 16, b: 40, l: 48 },
  hovermode: "x unified",
  xaxis: { gridcolor: "#e3e6ee", zerolinecolor: "#e3e6ee" },
  yaxis: { gridcolor: "#e3e6ee", zerolinecolor: "#e3e6ee" },
  legend: { orientation: "h", y: -0.18, xanchor: "center", x: 0.5 },
};
const PLOTLY_CONFIG = { responsive: true, displaylogo: false,
  modeBarButtonsToRemove: ["select2d","lasso2d","autoScale2d"] };

// ─── Toast ────────────────────────────────────────────────────────────────
function toast(msg, isError = false) {
  const t = document.getElementById("toast");
  t.textContent = msg;
  t.className = "toast" + (isError ? " error" : "");
  t.hidden = false;
  clearTimeout(toast._timer);
  toast._timer = setTimeout(() => (t.hidden = true), 3500);
}

// ─── Tabs ─────────────────────────────────────────────────────────────────
document.querySelectorAll(".tab").forEach(btn => {
  btn.addEventListener("click", () => switchTab(btn.dataset.tab));
});

function switchTab(name) {
  document.querySelectorAll(".tab").forEach(b =>
    b.classList.toggle("active", b.dataset.tab === name));
  document.querySelectorAll(".tabpanel").forEach(p =>
    p.classList.toggle("active", p.id === `tab-${name}`));

  if (!STATE.sessionId) return;
  if (name === "spot"     && !STATE.charts.spot)  loadSpotChart();
  if (name === "flow"     && !STATE.charts.flow)  loadFlowCharts();
  if (name === "straddle" && !STATE.atmHinted)    loadStrikeHint();
  if (name === "monitor")                          ensureMonitorReady();
}

// ─── Upload (click + drag-drop) ───────────────────────────────────────────
const uploadCard = document.getElementById("uploadCard");
const fileInput  = document.getElementById("fileInput");

fileInput.addEventListener("change", () => {
  if (fileInput.files.length > 0) handleFile(fileInput.files[0]);
});

["dragenter", "dragover"].forEach(ev =>
  uploadCard.addEventListener(ev, e => {
    e.preventDefault(); uploadCard.classList.add("dragover");
  })
);
["dragleave", "drop"].forEach(ev =>
  uploadCard.addEventListener(ev, e => {
    e.preventDefault(); uploadCard.classList.remove("dragover");
  })
);
uploadCard.addEventListener("drop", e => {
  if (e.dataTransfer.files.length > 0) handleFile(e.dataTransfer.files[0]);
});

async function handleFile(file) {
  if (!file.name.endsWith(".csv")) {
    toast("Please upload a .csv file.", true); return;
  }
  toast(`Uploading ${file.name}…`);

  const fd = new FormData();
  fd.append("file", file);

  let resp;
  try {
    const r = await fetch("/api/upload", { method: "POST", body: fd });
    resp = await r.json();
    if (!r.ok) throw new Error(resp.error || "Upload failed.");
  } catch (e) {
    toast(`Error: ${e.message}`, true);
    return;
  }

  STATE.sessionId  = resp.session_id;
  STATE.prediction = resp.prediction;
  STATE.entry      = resp.entry;
  STATE.stepTimes  = resp.step_times;
  STATE.stepIdx    = 0;
  STATE.charts     = { spot: false, flow: false };
  STATE.atmHinted  = false;

  toast(`Loaded ${resp.date}`);
  renderSessionPill(resp);
  renderSignalAnalysis(resp);
  document.getElementById("uploadCard").hidden = true;
  document.getElementById("signalContent").hidden = false;
}

// ─── Session pill (top-right) ─────────────────────────────────────────────
function renderSessionPill(r) {
  document.getElementById("sessionPill").hidden = false;
  document.getElementById("sessionDate").textContent = r.date;
  document.getElementById("sessionPred").textContent =
    `${r.prediction.pred_class} (${(r.prediction.conf*100).toFixed(0)}%)`;
}

// ─── Reset / change CSV ───────────────────────────────────────────────────
document.getElementById("changeCsvBtn").addEventListener("click", resetSession);

function resetSession() {
  STATE.sessionId = null;
  STATE.prediction = null;
  STATE.entry = null;
  STATE.stepIdx = 0;
  STATE.charts = { spot: false, flow: false };
  STATE.atmHinted = false;
  STATE.availableStrikes = null;

  document.getElementById("uploadCard").hidden = false;
  document.getElementById("signalContent").hidden = true;
  document.getElementById("sessionPill").hidden = true;
  document.getElementById("fileInput").value = "";

  // Clear dependent tabs
  document.getElementById("monitorSkip").hidden = true;
  document.getElementById("monitorContent").hidden = true;
  document.getElementById("straddleChartCard").hidden = true;
  document.getElementById("postmortemCard").hidden = true;
  document.getElementById("strikeInput").value = "";
  document.getElementById("strikeAtm").textContent = "";

  // Clear Plotly charts
  ["chart-spot","chart-straddle","chart-iv","chart-pcr","chart-oi",
   "chart-straddleLegs","chart-straddlePnl"].forEach(id => {
    const el = document.getElementById(id);
    if (el) Plotly.purge(id);
  });

  switchTab("signal");
  toast("Ready for a new CSV.");
}

// ─── Signal Analysis tab ──────────────────────────────────────────────────
function renderSignalAnalysis(r) {
  const p = r.prediction;

  // Big class + signal pill
  const cls = document.getElementById("predClass");
  cls.textContent = p.pred_class;
  cls.className   = `pred-class ${p.pred_class}`;

  document.getElementById("predConfPct").textContent =
    `${(p.conf * 100).toFixed(0)}%`;

  const sig = document.getElementById("predSignal");
  sig.textContent = p.signal === "SKIP" ? "SKIP — confidence below 0.65"
                                        : `Signal fired: ${p.signal}`;
  sig.className   = `pred-signal ${p.signal}`;

  // Probability bars
  const bars = document.getElementById("predBars");
  const cls_probs = [
    { lab: "UP",    v: p.p_UP },
    { lab: "RANGE", v: p.p_RANGE },
    { lab: "DOWN",  v: p.p_DOWN },
  ];
  bars.innerHTML = cls_probs.map(c => `
    <div class="pred-bar">
      <div class="pred-bar-label">${c.lab}</div>
      <div class="pred-bar-track">
        <div class="pred-bar-fill ${c.lab}" style="width:${(c.v*100).toFixed(1)}%"></div>
      </div>
      <div class="pred-bar-val">${(c.v*100).toFixed(0)}%</div>
    </div>
  `).join("");

  document.getElementById("narrative").textContent = r.narrative || "—";

  // Key signals (now list of {key, label, desc, value})
  const ks = document.getElementById("keySignals");
  ks.innerHTML = r.key_signals.map(s => {
    let cls = "kv-value";
    if (s.value === true)  cls += " true";
    if (s.value === false) cls += " false";
    const desc = s.desc ? ` data-tip="${escapeAttr(s.desc)}"` : "";
    return `<div class="kv"${desc}>
      <span class="kv-label">${s.label}</span>
      <span class="${cls}">${s.value}</span>
    </div>`;
  }).join("");

  // Top features (now with {label, desc})
  const tf = document.getElementById("topFeatures");
  tf.innerHTML = r.top_features.map(f => {
    const tip = f.desc ? ` data-tip="${escapeAttr(f.desc)}"` : "";
    return `
    <div class="feature-row"${tip}>
      <div class="feature-rank">${f.rank}</div>
      <div class="feature-name">
        <div class="feature-label">${f.label}</div>
        <div class="feature-code">${f.name}</div>
      </div>
      <div class="feature-value">${f.value.toFixed(4)}</div>
      <div class="feature-imp">${(f.importance*100).toFixed(2)}%</div>
    </div>`;
  }).join("");
}

function escapeAttr(s) {
  return String(s).replace(/&/g,"&amp;").replace(/"/g,"&quot;")
                  .replace(/</g,"&lt;").replace(/>/g,"&gt;");
}

// Map signed P&L % to a color along green→yellow→red gradient.
// +10% or better → deep green;  0 → yellow;  −10% or worse → deep red.
function pnlColor(pct) {
  const clamp = Math.max(-15, Math.min(15, pct));  // clip ±15%
  // Convert to 0..1 where 0 = worst (red), 1 = best (green)
  const t = (clamp + 15) / 30;
  // hsl: red=0°, yellow=60°, green=140°
  const hue = 0 + 140 * t;
  return `hsl(${hue.toFixed(0)}, 65%, 48%)`;
}

function renderActionPanel(a) {
  if (!a) { document.getElementById("actionPanel").hidden = true; return; }
  document.getElementById("actionPanel").hidden = false;

  const favourable = a.pnl_pts >= 0;
  const signedPts  = `${favourable ? "+" : ""}${a.pnl_pts.toFixed(1)}`;
  const signedPct  = `${favourable ? "+" : ""}${a.pnl_pct.toFixed(1)}%`;

  document.getElementById("actionLeg").textContent =
    `SELL ${a.strike} ${a.leg}`;
  document.getElementById("actionEntry").textContent   = a.entry_premium.toFixed(1);
  document.getElementById("actionCurrent").textContent = a.current_premium.toFixed(1);
  document.getElementById("actionPnl").textContent     = `${signedPts} pts (${signedPct})`;
  document.getElementById("actionPnl").style.color     = pnlColor(a.pnl_pct);

  // Gradient bar: maps pnl% to position between red (left) and green (right)
  const t = Math.max(-15, Math.min(15, a.pnl_pct));
  const pos = ((t + 15) / 30) * 100;  // 0..100
  const indicator = document.getElementById("actionGradientMark");
  indicator.style.left = `calc(${pos}% - 6px)`;
  indicator.style.background = pnlColor(a.pnl_pct);
}

// ─── Spot + ORB tab ──────────────────────────────────────────────────────
async function loadSpotChart() {
  const r = await fetch(`/api/session/${STATE.sessionId}/spot`).then(r => r.json());

  const traces = [{
    x: r.ts, y: r.spot,
    type: "scatter", mode: "lines", name: "Spot",
    line: { color: "#2563eb", width: 2 },
    hovertemplate: "%{x} — %{y:.0f}<extra></extra>",
  }];

  const shapes = [
    { type: "line", x0: r.ts[0], x1: r.ts[r.ts.length-1],
      y0: r.or_hi, y1: r.or_hi,
      line: { color: "#16a34a", width: 1.5, dash: "dash" } },
    { type: "line", x0: r.ts[0], x1: r.ts[r.ts.length-1],
      y0: r.or_lo, y1: r.or_lo,
      line: { color: "#dc2626", width: 1.5, dash: "dash" } },
    { type: "line", x0: r.ts_1030, x1: r.ts_1030,
      y0: Math.min(...r.spot)*0.999, y1: Math.max(...r.spot)*1.001,
      line: { color: "#9ca3af", width: 1.5, dash: "dot" } },
  ];

  const annotations = [
    { x: r.ts[r.ts.length-1], y: r.or_hi, text: `OR Hi ${r.or_hi.toFixed(0)}`,
      showarrow: false, xanchor: "right", yanchor: "bottom",
      font: { color: "#16a34a", size: 11 } },
    { x: r.ts[r.ts.length-1], y: r.or_lo, text: `OR Lo ${r.or_lo.toFixed(0)}`,
      showarrow: false, xanchor: "right", yanchor: "top",
      font: { color: "#dc2626", size: 11 } },
    { x: r.ts_1030, y: Math.max(...r.spot), text: "10:30",
      showarrow: false, xanchor: "left", yanchor: "top",
      font: { color: "#6b7280", size: 11 } },
  ];

  const layout = { ...PLOTLY_LAYOUT_BASE, shapes, annotations,
                   xaxis: { ...PLOTLY_LAYOUT_BASE.xaxis, title: "" },
                   yaxis: { ...PLOTLY_LAYOUT_BASE.yaxis, title: "Spot" } };
  Plotly.newPlot("chart-spot", traces, layout, PLOTLY_CONFIG);

  document.getElementById("spotLegend").innerHTML = `
    <span><span class="swatch" style="background:#2563eb"></span>Spot</span>
    <span><span class="swatch" style="background:#16a34a"></span>OR High (09:15–09:30)</span>
    <span><span class="swatch" style="background:#dc2626"></span>OR Low</span>
    <span><span class="swatch" style="background:#9ca3af"></span>10:30 entry</span>
  `;
  STATE.charts.spot = true;
}

// ─── Options Flow tab ────────────────────────────────────────────────────
async function loadFlowCharts() {
  const r = await fetch(`/api/session/${STATE.sessionId}/options_flow`).then(r => r.json());

  const ts1030Shape = (yMin, yMax) => ({
    type: "line", x0: r.ts_1030, x1: r.ts_1030, y0: yMin, y1: yMax,
    line: { color: "#9ca3af", width: 1.2, dash: "dot" },
  });

  const make = (id, y, color, title) => {
    const yMin = Math.min(...y), yMax = Math.max(...y);
    Plotly.newPlot(id, [{
      x: r.ts, y, type: "scatter", mode: "lines",
      line: { color, width: 2 }, name: title,
      hovertemplate: "%{x} — %{y:.4f}<extra></extra>",
    }], {
      ...PLOTLY_LAYOUT_BASE,
      shapes: [ts1030Shape(yMin, yMax)],
      yaxis: { ...PLOTLY_LAYOUT_BASE.yaxis, title },
      showlegend: false,
    }, PLOTLY_CONFIG);
  };

  make("chart-straddle", r.straddle_pct, "#6366f1", "Straddle %");
  make("chart-iv",       r.iv_avg,       "#0ea5e9", "IV avg");
  make("chart-pcr",      r.pcr_oi,       "#16a34a", "PCR-OI");
  make("chart-oi",       r.oi_imb,       "#d97706", "OI imbalance");

  STATE.charts.flow = true;
}

// ─── Straddle Builder tab ────────────────────────────────────────────────
async function loadStrikeHint() {
  const r = await fetch(`/api/session/${STATE.sessionId}/strikes`).then(r => r.json());
  const el = document.getElementById("strikeAtm");
  if (r.atm_at_1030) {
    el.textContent = `ATM at 10:30 was ${r.atm_at_1030}`;
    document.getElementById("strikeInput").placeholder = `e.g. ${r.atm_at_1030}`;
  }
  STATE.atmHinted = true;
  STATE.availableStrikes = new Set(r.strikes);
}

document.getElementById("strikeGo").addEventListener("click", buildStraddleChart);
document.getElementById("strikeInput").addEventListener("keypress", e => {
  if (e.key === "Enter") buildStraddleChart();
});

async function buildStraddleChart() {
  const k = parseInt(document.getElementById("strikeInput").value, 10);
  if (!k) { toast("Enter a strike (number).", true); return; }
  if (STATE.availableStrikes && !STATE.availableStrikes.has(k)) {
    toast(`Strike ${k} not in CSV. Try a nearby strike.`, true); return;
  }

  const r = await fetch(
    `/api/session/${STATE.sessionId}/straddle/${k}`).then(r => r.json());
  if (r.error) { toast(r.error, true); return; }

  document.getElementById("straddleChartCard").hidden = false;

  const ts1030 = r.entry.ts;
  const legsLayout = {
    ...PLOTLY_LAYOUT_BASE,
    yaxis: { ...PLOTLY_LAYOUT_BASE.yaxis, title: "Premium" },
    shapes: [{ type: "line", x0: ts1030, x1: ts1030,
               y0: 0, y1: Math.max(...r.straddle)*1.05,
               line: { color: "#9ca3af", width: 1.2, dash: "dot" } }],
    annotations: [{ x: ts1030, y: r.entry.straddle, text: "10:30 entry",
                    showarrow: true, arrowhead: 2,
                    font: { color: "#6b7280", size: 11 } }],
  };
  Plotly.newPlot("chart-straddleLegs", [
    { x: r.ts, y: r.ce, name: "CE",
      type: "scatter", mode: "lines", line: { color: "#16a34a", width: 2 } },
    { x: r.ts, y: r.pe, name: "PE",
      type: "scatter", mode: "lines", line: { color: "#dc2626", width: 2 } },
    { x: r.ts, y: r.straddle, name: "Straddle (CE+PE)",
      type: "scatter", mode: "lines", line: { color: "#1f2937", width: 2.5 } },
  ], legsLayout, PLOTLY_CONFIG);

  const pnlLayout = {
    ...PLOTLY_LAYOUT_BASE,
    yaxis: { ...PLOTLY_LAYOUT_BASE.yaxis, title: "Sell P&L (per unit)",
             zeroline: true, zerolinecolor: "#9ca3af" },
    shapes: [{ type: "line", x0: r.ts[0], x1: r.ts[r.ts.length-1],
               y0: 0, y1: 0, line: { color: "#9ca3af", width: 1 } }],
  };
  Plotly.newPlot("chart-straddlePnl", [
    { x: r.ts, y: r.pnl_str, name: "Sell straddle P&L",
      type: "scatter", mode: "lines",
      line: { color: "#2563eb", width: 2 },
      fill: "tozeroy", fillcolor: "rgba(37,99,235,0.10)" },
  ], pnlLayout, PLOTLY_CONFIG);
}

// ─── Trade Monitor tab ────────────────────────────────────────────────────
function ensureMonitorReady() {
  if (!STATE.prediction) return;

  if (STATE.prediction.signal === "SKIP") {
    document.getElementById("monitorSkip").hidden = false;
    document.getElementById("monitorContent").hidden = true;
    return;
  }
  document.getElementById("monitorSkip").hidden = true;
  document.getElementById("monitorContent").hidden = false;

  // Position info
  renderPositionInfo();
  document.getElementById("stepMax").textContent = STATE.stepTimes.length - 1;
  loadStep(STATE.stepIdx);
}

function renderPositionInfo() {
  const e = STATE.entry, p = STATE.prediction;
  let action = "";
  if      (p.pred_class === "UP")    action = `SELL ATM PE @ ${e.pe_last.toFixed(1)}`;
  else if (p.pred_class === "DOWN")  action = `SELL ATM CE @ ${e.ce_last.toFixed(1)}`;
  else                               action = `SELL Straddle @ ${e.straddle.toFixed(1)}`;

  const rows = {
    "Direction":     p.pred_class,
    "Action":        action,
    "Entry spot":    e.spot.toFixed(0),
    "ATM strike":    e.atm_strike,
    "Entry CE":      e.ce_last.toFixed(1),
    "Entry PE":      e.pe_last.toFixed(1),
    "Confidence":    `${(p.conf*100).toFixed(0)}%`,
    "Stop":          `${75} pts adverse`,
  };
  document.getElementById("positionInfo").innerHTML =
    Object.entries(rows).map(([k, v]) =>
      `<div class="kv"><span class="kv-label">${k}</span>
       <span class="kv-value">${v}</span></div>`
    ).join("");
}

document.getElementById("stepNext").addEventListener("click", () => {
  if (STATE.stepIdx < STATE.stepTimes.length - 1) {
    STATE.stepIdx++; loadStep(STATE.stepIdx);
  }
});
document.getElementById("stepBack").addEventListener("click", () => {
  if (STATE.stepIdx > 0) {
    STATE.stepIdx--; loadStep(STATE.stepIdx);
  }
});

async function loadStep(idx) {
  const r = await fetch(
    `/api/session/${STATE.sessionId}/step/${idx}`).then(r => r.json());
  if (r.error) { toast(r.error, true); return; }

  document.getElementById("stepIdx").textContent  = idx;
  document.getElementById("stepTime").textContent = r.ts;

  // Adverse bar
  const adv      = r.flags.find(f => f.name === "Adverse Spot Move");
  const advPts   = adv ? Math.max(0, adv.delta) : 0;
  const pct      = Math.min(100, (advPts / r.stop_pts) * 100);
  document.getElementById("adverseFill").style.width = `${pct}%`;
  document.getElementById("adverseLabel").textContent =
    `Adverse ${advPts.toFixed(0)} / ${r.stop_pts.toFixed(0)} pts  ·  Spot ${r.spot.toFixed(0)} (entry ${r.entry_spot.toFixed(0)})`;

  // Action premium panel (SELL leg P&L + color gradient)
  renderActionPanel(r.action);

  // Summary pill
  const sp = document.getElementById("summaryPill");
  sp.textContent = `${r.summary.green}G · ${r.summary.yellow}Y · ${r.summary.red}R`;
  sp.className   = `summary-pill ${r.summary.overall}`;

  // Flag grid
  document.getElementById("flagGrid").innerHTML = r.flags.map(f => `
    <div class="flag ${f.status}">
      <div class="flag-head">
        <div class="flag-name">${f.name}</div>
        <div class="flag-status">${f.status}</div>
      </div>
      <div class="flag-note">${f.note}</div>
      <div class="flag-meta">Expected: ${f.expected}</div>
    </div>
  `).join("");

  // Stepper enable/disable
  document.getElementById("stepBack").disabled = (idx === 0);
  document.getElementById("stepNext").disabled = (idx >= STATE.stepTimes.length - 1)
                                              || !!r.exit_reason;

  // Post-mortem
  if (r.exit_reason && r.postmortem) {
    document.getElementById("postmortemCard").hidden = false;
    const reason = r.exit_reason === "stop"
      ? `Stop hit at ${r.ts} — adverse move ${advPts.toFixed(0)} pts.`
      : `EOD reached at ${r.ts}.`;
    document.getElementById("exitInfo").innerHTML =
      `<strong>${reason}</strong> &nbsp;·&nbsp; Exit spot: ${r.spot.toFixed(0)} &nbsp;·&nbsp; Entry spot: ${r.entry_spot.toFixed(0)}`;
    document.getElementById("postmortem").textContent = r.postmortem;
  } else {
    document.getElementById("postmortemCard").hidden = true;
  }
}
