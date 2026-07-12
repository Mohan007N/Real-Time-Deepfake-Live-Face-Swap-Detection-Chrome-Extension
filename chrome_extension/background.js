/**
 * AI FaceShield — Background Service Worker (background.js)
 * ===========================================================
 * Handles:
 * - Detection timer/alarm management
 * - Webcam frame capture via offscreen document
 * - Sending frames to FastAPI backend
 * - Forwarding results to popup
 * - Desktop notifications on deepfake alert
 *
 * Manifest V3 service worker — no DOM access.
 */

'use strict';

// ── State ──────────────────────────────────────────────────────────────────────
let detectionActive  = false;
let detectionTimer   = null;
let currentSettings  = {
  backendUrl:    'http://localhost:8000',
  interval:      1000,
  threshold:     90,
  notifications: true,
};
let frameCounter     = 0;
let lastNotifTime    = 0;
const NOTIF_COOLDOWN = 10000; // ms — prevent notification spam

// ── Message Handler ────────────────────────────────────────────────────────────
chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
  switch (msg.type) {
    case 'START_DETECTION':
      currentSettings = { ...currentSettings, ...(msg.settings || {}) };
      startDetection();
      sendResponse({ status: 'ok' });
      break;

    case 'STOP_DETECTION':
      stopDetection();
      sendResponse({ status: 'ok' });
      break;

    case 'UPDATE_SETTINGS':
      currentSettings = { ...currentSettings, ...(msg.settings || {}) };
      if (detectionActive) {
        stopDetection();
        startDetection();
      }
      sendResponse({ status: 'ok' });
      break;

    case 'FRAME_DATA':
      // Received base64 frame from content script
      handleFrameData(msg.imageData);
      break;

    case 'PING':
      sendResponse({ pong: true });
      break;

    default:
      break;
  }
  return true; // Keep channel open for async sendResponse
});

// ── Detection Lifecycle ────────────────────────────────────────────────────────
function startDetection() {
  if (detectionActive) stopDetection();
  detectionActive = true;
  frameCounter    = 0;

  console.log('[FaceShield] Detection started. Interval:', currentSettings.interval, 'ms');

  detectionTimer = setInterval(async () => {
    if (!detectionActive) return;
    await captureAndAnalyseFrame();
  }, currentSettings.interval);
}

function stopDetection() {
  detectionActive = false;
  if (detectionTimer) {
    clearInterval(detectionTimer);
    detectionTimer = null;
  }
  console.log('[FaceShield] Detection stopped.');
}

// ── Frame Capture ──────────────────────────────────────────────────────────────
async function captureAndAnalyseFrame() {
  try {
    // Find an active meeting tab or any tab to inject into
    const tabs = await getActiveMeetingTab();
    if (!tabs || tabs.length === 0) {
      console.warn('[FaceShield] No active tab found.');
      return;
    }

    const tab = tabs[0];

    // Ask the content script to capture a frame
    chrome.tabs.sendMessage(tab.id, { type: 'CAPTURE_FRAME' }, async (response) => {
      if (chrome.runtime.lastError) {
        // Content script may not be injected — try manual injection
        await injectAndCapture(tab.id);
        return;
      }

      if (response && response.imageData) {
        await sendFrameToBackend(response.imageData);
      }
    });
  } catch (err) {
    console.error('[FaceShield] Frame capture error:', err);
    broadcastToPopup({ type: 'DETECTION_ERROR', error: err.message });
  }
}

async function injectAndCapture(tabId) {
  try {
    await chrome.scripting.executeScript({
      target: { tabId },
      files:  ['content.js'],
    });
    // Small delay for injection to complete
    setTimeout(() => {
      chrome.tabs.sendMessage(tabId, { type: 'CAPTURE_FRAME' }, async (res) => {
        if (res && res.imageData) {
          await sendFrameToBackend(res.imageData);
        }
      });
    }, 500);
  } catch (err) {
    console.warn('[FaceShield] Script injection failed:', err.message);
  }
}

async function getActiveMeetingTab() {
  const meetingPatterns = [
    'https://meet.google.com/*',
    'https://*.zoom.us/*',
    'https://teams.microsoft.com/*',
    'https://*.webex.com/*',
    'https://whereby.com/*',
    'https://meet.jit.si/*',
    'http://localhost/*',
  ];

  // First try meeting-specific tabs
  for (const pattern of meetingPatterns) {
    const tabs = await chrome.tabs.query({ url: pattern, active: true });
    if (tabs.length > 0) return tabs;
  }

  // Fallback: any active tab
  return await chrome.tabs.query({ active: true, currentWindow: true });
}

// ── Backend Communication ──────────────────────────────────────────────────────
async function sendFrameToBackend(imageData) {
  frameCounter++;
  const startTs = Date.now();

  try {
    // Convert base64 data-URL to Blob
    const blob = dataURLtoBlob(imageData);
    if (!blob) throw new Error('Failed to convert image to blob');

    const form = new FormData();
    form.append('file', blob, `frame_${frameCounter}.jpg`);

    const ctrl     = new AbortController();
    const timeout  = setTimeout(() => ctrl.abort(), 5000);

    const response = await fetch(`${currentSettings.backendUrl}/predict`, {
      method: 'POST',
      body:   form,
      signal: ctrl.signal,
    });

    clearTimeout(timeout);

    if (!response.ok) {
      throw new Error(`Backend returned HTTP ${response.status}`);
    }

    const result = await response.json();
    result.processing_time_ms = result.processing_time_ms || (Date.now() - startTs);

    // Broadcast to popup
    broadcastToPopup({ type: 'DETECTION_RESULT', result });

    // Trigger alert if threshold exceeded
    const confPct = result.confidence * 100;
    if (result.prediction === 'FAKE' && confPct >= currentSettings.threshold) {
      maybeShowNotification(result);
    }

  } catch (err) {
    if (err.name === 'AbortError') {
      broadcastToPopup({ type: 'DETECTION_ERROR', error: 'Request timeout — backend slow?' });
    } else {
      broadcastToPopup({ type: 'DETECTION_ERROR', error: err.message });
      broadcastToPopup({ type: 'SERVER_STATUS', state: 'offline', label: 'Unreachable' });
    }
  }
}

// ── Notification ───────────────────────────────────────────────────────────────
function maybeShowNotification(result) {
  const now = Date.now();
  if (now - lastNotifTime < NOTIF_COOLDOWN) return;
  lastNotifTime = now;

  if (!currentSettings.notifications) return;

  const confPct = (result.confidence * 100).toFixed(1);

  chrome.notifications.create(`faceshield_alert_${now}`, {
    type:     'basic',
    iconUrl:  'icons/icon128.png',
    title:    '⚠️ AI FaceShield — Deepfake Detected!',
    message:  `Confidence: ${confPct}% · Risk: ${result.risk_level}`,
    priority: 2,
    buttons:  [{ title: 'Dismiss' }],
  });

  console.warn(`[FaceShield] 🚨 DEEPFAKE ALERT: ${confPct}% confidence`);
}

// ── Helpers ────────────────────────────────────────────────────────────────────
function broadcastToPopup(msg) {
  chrome.runtime.sendMessage(msg).catch(() => {
    // Popup may be closed — ignore
  });
}

function dataURLtoBlob(dataURL) {
  try {
    const [header, data] = dataURL.split(',');
    const mimeMatch = header.match(/:(.*?);/);
    if (!mimeMatch) return null;

    const mime       = mimeMatch[1];
    const byteString = atob(data);
    const buf        = new ArrayBuffer(byteString.length);
    const view       = new Uint8Array(buf);

    for (let i = 0; i < byteString.length; i++) {
      view[i] = byteString.charCodeAt(i);
    }

    return new Blob([buf], { type: mime });
  } catch (err) {
    console.error('[FaceShield] dataURLtoBlob error:', err);
    return null;
  }
}

// ── Notification button handler ────────────────────────────────────────────────
chrome.notifications.onButtonClicked.addListener((notifId) => {
  chrome.notifications.clear(notifId);
});

chrome.notifications.onClicked.addListener((notifId) => {
  chrome.notifications.clear(notifId);
});

// ── Installation ───────────────────────────────────────────────────────────────
chrome.runtime.onInstalled.addListener(({ reason }) => {
  console.log('[FaceShield] Extension installed. Reason:', reason);

  if (reason === 'install') {
    chrome.storage.local.set({
      faceshield_settings: {
        backendUrl:    'http://localhost:8000',
        interval:      1000,
        threshold:     90,
        notifications: true,
        autoStart:     false,
        storeHistory:  true,
      },
      faceshield_history: [],
    });
    console.log('[FaceShield] Default settings written.');
  }
});

console.log('[FaceShield] Background service worker loaded.');
