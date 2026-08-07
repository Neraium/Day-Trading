const appState = { symbol: "NVDA", date: null, index: 75, snapshot: null, config: null };
const $ = (id) => document.getElementById(id);

const pct = (value, digits = 2) => value == null ? "Unknown" : `${value >= 0 ? "+" : ""}${(value * 100).toFixed(digits)}%`;
const num = (value, digits = 2) => value == null ? "Unknown" : Number(value).toFixed(digits);
const escapeHtml = (value) => String(value ?? "").replace(/[&<>'"]/g, char => ({"&":"&amp;","<":"&lt;",">":"&gt;","'":"&#39;",'"':"&quot;"}[char]));
const directionClass = (value) => value > 0 ? "positive" : value < 0 ? "negative" : "";

async function api(path, options) {
  const response = await fetch(path, options);
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(body.detail || `Request failed (${response.status})`);
  }
  return response.json();
}

async function initialize() {
  try {
    appState.config = await api("/api/config");
    const metadata = appState.config.metadata;
    $("datasetBadge").textContent = metadata.is_synthetic ? "Synthetic demonstration data" : "Imported historical data";
    $("datasetBadge").className = metadata.is_synthetic ? "badge warning" : "badge neutral";
    $("symbolSelect").innerHTML = appState.config.watchlist.map(symbol => `<option>${escapeHtml(symbol)}</option>`).join("");
    $("symbolSelect").value = appState.symbol;
    await loadDates();
    bindControls();
    await loadSnapshot();
  } catch (error) { showError(error); }
}

async function loadDates() {
  const result = await api(`/api/replay/dates?symbol=${encodeURIComponent(appState.symbol)}`);
  $("dateSelect").innerHTML = result.dates.map(date => `<option>${escapeHtml(date)}</option>`).join("");
  appState.date = result.dates[result.dates.length - 1];
  $("dateSelect").value = appState.date;
}

function bindControls() {
  $("symbolSelect").addEventListener("change", async event => {
    appState.symbol = event.target.value; await loadDates(); await loadSnapshot();
  });
  $("dateSelect").addEventListener("change", async event => { appState.date = event.target.value; await loadSnapshot(); });
  $("timeline").addEventListener("change", async event => { appState.index = Number(event.target.value); await loadSnapshot(); });
  [["back15",-15],["back1",-1],["forward1",1],["forward15",15]].forEach(([id, delta]) => {
    $(id).addEventListener("click", async () => { appState.index = Math.max(0, Math.min((appState.snapshot?.total_steps || 390) - 1, appState.index + delta)); await loadSnapshot(); });
  });
  $("persistEvidence").addEventListener("click", persistEvidence);
}

async function loadSnapshot() {
  clearError();
  try {
    const query = `symbol=${encodeURIComponent(appState.symbol)}&session_date=${appState.date}&index=${appState.index}`;
    const snapshot = await api(`/api/replay/snapshot?${query}`);
    appState.snapshot = snapshot;
    appState.index = snapshot.index;
    $("timeline").max = snapshot.total_steps - 1;
    $("timeline").value = snapshot.index;
    renderSnapshot(snapshot);
    const watchlist = await api(`/api/watchlist?session_date=${appState.date}&index=${snapshot.index}`);
    renderWatchlist(watchlist.items);
  } catch (error) { showError(error); }
}

function renderSnapshot(snapshot) {
  const state = snapshot.state;
  const packageData = snapshot.evidence_package;
  const timestamp = new Date(snapshot.timestamp);
  $("replayTime").textContent = timestamp.toLocaleTimeString([], {hour: "2-digit", minute: "2-digit", timeZone: "America/New_York"}) + " ET";
  $("replayIndex").textContent = `minute ${snapshot.index + 1} / ${snapshot.total_steps}`;
  $("stateTitle").textContent = `${state.symbol} · ${state.price.vwap_relationship} VWAP · ${state.price.opening_range_position} opening range`;
  $("stateReturn").textContent = pct(state.price.cumulative_session_return);
  $("stateReturn").className = `hero-number ${directionClass(state.price.cumulative_session_return)}`;
  $("observedBehavior").innerHTML = state.observed_behavior.map(item => `<li>${escapeHtml(item)}</li>`).join("");
  $("relationshipChanges").innerHTML = (state.relationship_changes.length ? state.relationship_changes : ["No threshold relationship change on this minute."]).map(item => `<span class="change-chip ${state.relationship_changes.length ? "" : "quiet"}">${escapeHtml(item)}</span>`).join("");
  const context = [
    ["Relative volume", state.volume.relative_volume == null ? "Unknown" : `${num(state.volume.relative_volume)}×`],
    ["Realized vol", pct(state.volatility.realized_volatility)],
    ["vs SPY", pct(state.relative_strength.spy_relative_performance)],
    ["vs QQQ", pct(state.relative_strength.qqq_relative_performance)],
    [`vs ${state.relative_strength.sector_symbol || "sector"}`, pct(state.relative_strength.sector_relative_performance)],
    ["Gap", pct(state.gap_context.gap_from_previous_close)],
  ];
  $("contextMetrics").innerHTML = context.map(([label, value]) => `<div class="metric"><span>${escapeHtml(label)}</span><strong>${escapeHtml(value)}</strong></div>`).join("");
  $("persistence").textContent = state.persistence.description;
  renderMatches(snapshot.historical_matches);
  renderOutcomes(snapshot.outcome_summary);
  renderEvidence(packageData);
  $("guardrail").textContent = snapshot.replay_guardrail;
  $("rawEvidence").textContent = JSON.stringify(packageData, null, 2);
}

function renderMatches(matches) {
  $("matchCount").textContent = `${matches.length} match${matches.length === 1 ? "" : "es"}`;
  if (!matches.length) {
    $("matches").innerHTML = `<div class="match-card"><strong>Insufficient comparable history</strong><p class="muted">Unknown is valid. The engine did not relax evidence requirements to force a match.</p></div>`;
    return;
  }
  $("matches").innerHTML = matches.map(match => `<article class="match-card">
    <div class="match-head"><strong>${escapeHtml(match.session_date)} · ${new Date(match.timestamp).toLocaleTimeString([], {hour:"2-digit",minute:"2-digit",timeZone:"America/New_York"})} ET</strong><span class="similarity">${(match.similarity * 100).toFixed(1)}% similar</span></div>
    <ul>${match.strongest_relationships.slice(0,3).map(item => `<li>${escapeHtml(item)}</li>`).join("")}</ul>
    <div class="difference">Difference: ${escapeHtml(match.important_differences[0] || "No material configured difference")}</div>
  </article>`).join("");
}

function renderOutcomes(summary) {
  const entries = Object.entries(summary);
  $("outcomes").innerHTML = entries.length ? entries.map(([label, row]) => `<tr>
    <td>${escapeHtml(label.replaceAll("_", " "))}</td><td>${row.sample_count}</td>
    <td class="${directionClass(row.forward_return_median)}">${pct(row.forward_return_median)}</td>
    <td>${pct(row.forward_return_min)} to ${pct(row.forward_return_max)}</td>
    <td>${pct(row.maximum_favorable_median)}</td><td>${pct(row.maximum_adverse_median)}</td>
    <td>${row.positive_count} / ${row.negative_count}</td></tr>`).join("") : `<tr><td colspan="7">No completed historical outcomes are available.</td></tr>`;
}

function renderEvidence(packageData) {
  const confidence = Object.entries(packageData.confidence).map(([name, item]) => `<div class="confidence-row"><strong>${escapeHtml(name.replaceAll("_", " "))}</strong><span class="badge neutral">${escapeHtml(item.level)}</span><p>${escapeHtml(item.reason)}</p></div>`).join("");
  $("evidenceSummary").innerHTML = `<p class="evidence-id">${escapeHtml(packageData.id)}</p><p>${packageData.supporting_evidence.length} supporting evidence records · ${packageData.contradicting_evidence.length} contradicting records · ${packageData.historical_comparisons.length} historical comparisons</p>${confidence}`;
  $("unknowns").innerHTML = packageData.unknowns.map(item => `<div class="unknown-card"><strong>${escapeHtml(item.question)}</strong><span>${escapeHtml(item.reason)}</span></div>`).join("");
  $("limitations").innerHTML = packageData.limitations.map(item => `<div class="limitation-card"><strong>${escapeHtml(item.category.replaceAll("_", " "))}</strong><span>${escapeHtml(item.description)}</span></div>`).join("");
}

function renderWatchlist(items) {
  $("watchlist").innerHTML = items.map(item => `<button class="watch-item ${item.symbol === appState.symbol ? "active" : ""}" data-symbol="${escapeHtml(item.symbol)}">
    <div class="watch-top"><span>${escapeHtml(item.symbol)}</span><span class="${directionClass(item.session_return)}">${pct(item.session_return)}</span></div>
    <div class="watch-bottom"><span>${escapeHtml(item.vwap_relationship || item.status)}</span><span>${item.relative_volume == null ? "rVol —" : `rVol ${num(item.relative_volume)}×`}</span></div>
  </button>`).join("");
  document.querySelectorAll(".watch-item").forEach(button => button.addEventListener("click", async () => {
    appState.symbol = button.dataset.symbol; $("symbolSelect").value = appState.symbol; await loadDates(); await loadSnapshot();
  }));
}

async function persistEvidence() {
  if (!appState.snapshot) return;
  try {
    const saved = await api("/api/evidence/packages", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({symbol:appState.symbol, session_date:appState.date, index:appState.index})});
    $("persistEvidence").textContent = `Preserved ${saved.id.slice(-8)}`;
  } catch (error) { showError(error); }
}

function showError(error) { $("error").textContent = error.message || String(error); $("error").classList.remove("hidden"); }
function clearError() { $("error").classList.add("hidden"); }

initialize();
