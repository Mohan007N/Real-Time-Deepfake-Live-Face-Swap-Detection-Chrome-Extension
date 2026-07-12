/**
 * AI FaceShield — Popup Controller (popup.js)
 * =============================================
 * Manages all UI interactions, settings persistence,
 * detection state, and communication with background.js.
 *
 * ES6 module — loaded as type="module" in popup.html
 */

'use strict';

// ── Constants ──────────────────────────────────────────────────────────────────
const DEFAULT_SETTINGS = {
  backendUrl:     'http://localhost:8000',
  interval:       1000,
  threshold:      90,
  notifications:  true,
  autoStart:      false,
  storeHistory:   true,
};

const MAX_HISTORY_ITEMS = 50;
const RISK_COLOURS = {
  LOW:      '#06d6a0',
  MEDIUM:   '#ffd166',
  HIGH:     '#ef8c00',
  CRITICAL: '#ef233c',
};

// ── State ──────────────────────────────────────────────────────────────────────
let isDetecting   = false;
let settings      = { ...DEFAULT_SETTINGS };
let sessionStats  = { frames: 0, fake: 0, latency: '—', faces: 0 };
let history       = [];

// ── DOM References ─────────────────────────────────────────────────────────────
const $ = (id) => document.getElementById(id);

const el = {
  serverStatus:   $('server-status'),
  statusDot:      $('status-dot'),
  statusText:     $('status-text'),
  riskBadge:      $('risk-badge'),
  riskArc:        $('risk-arc'),
  riskPct:        $('risk-pct'),
  riskLabelSm:    $('risk-label-sm'),
  predDisplay:    $('prediction-display'),
  predIcon:       $('pred-icon'),
  predLabel:      $('pred-label'),
  predSub:        $('pred-sub'),
  statFrames:     $('stat-frames'),
  statFake:       $('stat-fake'),
  statLatency:    $('stat-latency'),
  statFaces:      $('stat-faces'),
  btnStart:       $('btn-start'),
  btnStop:        $('btn-stop'),
  btnSettings:    $('btn-settings'),
  historyList:    $('history-list'),
  btnClearHist:   $('btn-clear-history'),
  settingUrl:     $('setting-url'),
  settingInterval:$('setting-interval'),
  settingThresh:  $('setting-threshold'),
  threshVal:      $('threshold-val'),
  settingNotif:   $('setting-notif'),
  settingAutoStart:$('setting-autostart'),
  settingHistory: $('setting-history'),
  btnSave:        $('btn-save-settings'),
  warningOverlay: $('warning-overlay'),
  warningMsg:     $('warning-msg'),
  warnConf:       $('warn-conf'),
  warnRisk:       $('warn-risk'),
  btnDismissWarn: $('btn-dismiss-warning'),
  toastContainer: $('toast-container'),
  riskCard:       document.querySelector('.risk-card'),
  gradStart:      $('grad-start'),
  gradEnd:        $('grad-end'),
};

// ── Initialisation ─────────────────────────────────────────────────────────────
async function init() {
  await loadSettings();
  await loadHistory();
  await loadSessionState();
  bindEventListeners();
  applySettingsToUI();
  checkServerHealth();
  renderHistory();
}

// ── Settings ───────────────────────────────────────────────────────────────────
async function loadSettings() {
  return new Promise((resolve) => {
    chrome.storage.local.get(['faceshield_settings'], (result) => {
      if (result.faceshield_settings) {
        settings = { ...DEFAULT_SETTINGS, ...result.faceshield_settings };
      }
      resolve();
    });
  });
}

async function saveSettings() {
  return new Promise((resolve) => {
    chrome.storage.local.set({ faceshield_settings: settings }, resolve);
  });
}

function applySettingsToUI() {
  el.settingUrl.value                  = settings.backendUrl;
  el.settingInterval.value             = String(settings.interval);
  el.settingThresh.value               = String(settings.threshold);
  el.threshVal.textContent             = `${settings.threshold}%`;
  el.settingNotif.checked              = settings.notifications;
  el.settingAutoStart.checked          = settings.autoStart;
  el.settingHistory.checked            = settings.storeHistory;
}

// ── History ────────────────────────────────────────────────────────────────────
async function loadHistory() {
  return new Promise((resolve) => {
    chrome.storage.local.get(['faceshield_history'], (result) => {
      history = result.faceshield_history || [];
      resolve();
    });
  });
}

async function persistHistory() {
  return new Promise((resolve) => {
    chrome.storage.local.set({ faceshield_history: history }, resolve);
  });
}

function addHistoryEntry(entry) {
  if (!settings.storeHistory) return;
  history.unshift(entry);
  if (history.length > MAX_HISTORY_ITEMS) history.pop();
  persistHistory();
  renderHistory();
}

function renderHistory() {
  if (history.length === 0) {
    el.historyList.innerHTML = `
      <div class="history-empty">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" width="36" height="36">
          <path d="M12 9v4m0 4h.01M10.29 3.86L1.82 18a2 2 0 001.71 3h16.94a2 2 0 001.71-3L13.71 3.86a2 2 0 00-3.42 0z"/>
        </svg>
        <p>No detections yet</p>
        <span>Start detection to see results here</span>
      </div>`;
    return;
  }

  el.historyList.innerHTML = history.map((item) => {
    const time = new Date(item.timestamp).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
    return `
      <div class="history-item ${item.prediction}" role="listitem">
        <div class="history-dot ${item.prediction}"></div>
        <span class="history-label">${item.prediction}</span>
        <span class="history-conf">${(item.confidence * 100).toFixed(1)}%</span>
        <span class="history-time">${time}</span>
      </div>`;
  }).join('');
}

// ── Session State ──────────────────────────────────────────────────────────────
async function loadSessionState() {
  return new Promise((resolve) => {
    chrome.storage.session.get(['faceshield_detecting', 'faceshield_stats'], (result) => {
      isDetecting = result.faceshield_detecting || false;
      if (result.faceshield_stats) sessionStats = result.faceshield_stats;
      updateControlButtons();
      updateStatsUI();
      resolve();
    });
  });
}

// ── Server Health ──────────────────────────────────────────────────────────────
async function checkServerHealth() {
  setServerStatus('checking');
  try {
    const ctrl = new AbortController();
    const tid = setTimeout(() => ctrl.abort(), 3000);
    const res = await fetch(`${settings.backendUrl}/health`, { signal: ctrl.signal });
    clearTimeout(tid);

    if (res.ok) {
      const data = await res.json();
      setServerStatus('online', data.model_loaded ? 'Model Ready' : 'No Weights');
    } else {
      setServerStatus('offline', `HTTP ${res.status}`);
    }
  } catch {
    setServerStatus('offline', 'Offline');
  }
}

function setServerStatus(state, label) {
  el.statusDot.className = `status-dot ${state}`;
  const labels = { online: label || 'Online', offline: label || 'Offline', checking: 'Checking…' };
  el.statusText.textContent = labels[state] || label;
}

// ── Detection Control ──────────────────────────────────────────────────────────
async function startDetection() {
  isDetecting = true;
  updateControlButtons();
  document.body.classList.add('detecting');
  el.riskCard.classList.add('scanning');

  chrome.storage.session.set({ faceshield_detecting: true });

  // Send message to background service worker
  chrome.runtime.sendMessage({
    type: 'START_DETECTION',
    settings: { ...settings },
  }, (response) => {
    if (chrome.runtime.lastError) {
      showToast('Background service unavailable', 'error');
      stopDetection();
    } else if (response?.status === 'ok') {
      showToast('Detection started', 'success');
    }
  });
}

async function stopDetection() {
  isDetecting = false;
  updateControlButtons();
  document.body.classList.remove('detecting');
  el.riskCard.classList.remove('scanning');

  chrome.storage.session.set({ faceshield_detecting: false });
  chrome.runtime.sendMessage({ type: 'STOP_DETECTION' });

  resetRiskMeter();
  showToast('Detection stopped', 'warn');
}

function updateControlButtons() {
  el.btnStart.disabled = isDetecting;
  el.btnStop.disabled  = !isDetecting;
}

// ── Risk Meter ─────────────────────────────────────────────────────────────────
function updateRiskMeter(result) {
  const { prediction, confidence, risk_level, face_count, processing_time_ms } = result;

  // Arc: stroke-dashoffset = 314 * (1 - pct/100)
  const pct      = Math.round(confidence * 100);
  const offset   = 314 * (1 - confidence);
  el.riskArc.style.strokeDashoffset = offset;

  // Colour gradient based on risk
  const colour = RISK_COLOURS[risk_level] || '#00b4d8';
  el.riskArc.style.stroke = colour;
  el.riskPct.style.color  = colour;
  el.riskPct.textContent  = `${pct}%`;
  el.riskLabelSm.textContent = risk_level;

  // Badge
  el.riskBadge.textContent  = risk_level;
  el.riskBadge.className    = `risk-badge ${risk_level}`;

  // Prediction display
  const icons   = { REAL: '✅', FAKE: '🚨', UNKNOWN: '❓' };
  el.predIcon.textContent   = icons[prediction] || '❓';
  el.predLabel.textContent  = prediction === 'UNKNOWN' ? 'NO FACE DETECTED' : `${prediction} DETECTED`;
  el.predSub.textContent    = `Confidence: ${(confidence * 100).toFixed(1)}% · Faces: ${face_count}`;

  // Stats
  sessionStats.frames  = (sessionStats.frames || 0) + 1;
  if (prediction === 'FAKE') sessionStats.fake = (sessionStats.fake || 0) + 1;
  sessionStats.latency = `${Math.round(processing_time_ms)}ms`;
  sessionStats.faces   = face_count;

  chrome.storage.session.set({ faceshield_stats: sessionStats });
  updateStatsUI();

  // History entry
  addHistoryEntry({
    prediction,
    confidence,
    risk_level,
    timestamp: Date.now(),
  });

  // Alert threshold
  if (prediction === 'FAKE' && (confidence * 100) >= settings.threshold) {
    showWarningOverlay(result);
  }
}

function resetRiskMeter() {
  el.riskArc.style.strokeDashoffset = 314;
  el.riskArc.style.stroke = 'url(#riskGrad)';
  el.riskPct.textContent  = '0%';
  el.riskPct.style.color  = '';
  el.riskLabelSm.textContent = 'No Data';
  el.riskBadge.textContent   = 'IDLE';
  el.riskBadge.className     = 'risk-badge';
  el.predLabel.textContent   = 'DETECTION STOPPED';
  el.predSub.textContent     = 'Press Start to begin';
  el.predIcon.textContent    = '●';
}

function updateStatsUI() {
  el.statFrames.textContent  = sessionStats.frames || 0;
  el.statFake.textContent    = sessionStats.fake   || 0;
  el.statLatency.textContent = sessionStats.latency || '—';
  el.statFaces.textContent   = sessionStats.faces  || 0;
}

// ── Warning Overlay ────────────────────────────────────────────────────────────
function showWarningOverlay(result) {
  el.warnConf.textContent  = `${(result.confidence * 100).toFixed(1)}%`;
  el.warnRisk.textContent  = result.risk_level;
  el.warningMsg.textContent = `High-confidence deepfake detected. Confidence: ${(result.confidence * 100).toFixed(1)}%`;
  el.warningOverlay.hidden = false;
}

function hideWarningOverlay() {
  el.warningOverlay.hidden = true;
}

// ── Toast ──────────────────────────────────────────────────────────────────────
function showToast(message, type = 'info') {
  const toast = document.createElement('div');
  toast.className = `toast ${type}`;
  toast.textContent = message;
  el.toastContainer.appendChild(toast);
  setTimeout(() => toast.remove(), 3000);
}

// ── Tab Switching ──────────────────────────────────────────────────────────────
function switchTab(tabName) {
  document.querySelectorAll('.tab').forEach((t) => t.classList.remove('tab--active'));
  document.querySelectorAll('.tab-panel').forEach((p) => p.classList.remove('tab-panel--active'));
  document.querySelector(`[data-tab="${tabName}"]`).classList.add('tab--active');
  $(`panel-${tabName}`).classList.add('tab-panel--active');
}

// ── Event Listeners ────────────────────────────────────────────────────────────
function bindEventListeners() {
  // Controls
  el.btnStart.addEventListener('click', startDetection);
  el.btnStop.addEventListener('click', stopDetection);
  el.btnSettings.addEventListener('click', () => switchTab('settings'));

  // Tabs
  document.querySelectorAll('.tab').forEach((tab) => {
    tab.addEventListener('click', () => switchTab(tab.dataset.tab));
  });

  // Warning overlay
  const dismissBtn = document.getElementById('btn-dismiss-warn');
  if (dismissBtn) dismissBtn.addEventListener('click', hideWarningOverlay);

  // Settings: threshold range
  el.settingThresh.addEventListener('input', () => {
    el.threshVal.textContent = `${el.settingThresh.value}%`;
  });

  // Settings: save
  el.btnSave.addEventListener('click', async () => {
    settings.backendUrl    = el.settingUrl.value.trim() || DEFAULT_SETTINGS.backendUrl;
    settings.interval      = parseInt(el.settingInterval.value, 10);
    settings.threshold     = parseInt(el.settingThresh.value, 10);
    settings.notifications = el.settingNotif.checked;
    settings.autoStart     = el.settingAutoStart.checked;
    settings.storeHistory  = el.settingHistory.checked;
    await saveSettings();

    // Notify background of new settings
    chrome.runtime.sendMessage({ type: 'UPDATE_SETTINGS', settings });
    showToast('Settings saved', 'success');

    // Re-check server with new URL
    checkServerHealth();
  });

  // Clear history
  el.btnClearHist.addEventListener('click', () => {
    history = [];
    chrome.storage.local.remove('faceshield_history');
    renderHistory();
    showToast('History cleared', 'warn');
  });

  // Listen for results from background
  chrome.runtime.onMessage.addListener((msg) => {
    if (msg.type === 'DETECTION_RESULT') {
      updateRiskMeter(msg.result);
    } else if (msg.type === 'SERVER_STATUS') {
      setServerStatus(msg.state, msg.label);
    } else if (msg.type === 'DETECTION_ERROR') {
      showToast(`Error: ${msg.error}`, 'error');
    }
    return false;
  });
}

// ── Boot ───────────────────────────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', init);
