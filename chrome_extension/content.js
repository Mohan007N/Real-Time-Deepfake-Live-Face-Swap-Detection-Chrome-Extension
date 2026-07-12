/**
 * AI FaceShield — Content Script (content.js)
 * =============================================
 * Injected into meeting pages (Google Meet, Zoom, Teams, etc.)
 *
 * Responsibilities:
 * - Detect live <video> elements (webcam / screen-share)
 * - Capture frames from video via Canvas
 * - Return base64 JPEG to background on request
 * - Show optional on-page overlay with detection status
 */

'use strict';

(function () {
  // Guard against double-injection
  if (window.__faceshield_injected) return;
  window.__faceshield_injected = true;

  console.log('[FaceShield] Content script loaded on:', location.hostname);

  // ── State ────────────────────────────────────────────────────────────────────
  let overlayEl     = null;
  let lastResult    = null;
  let overlayVisible = false;

  // ── Canvas for frame capture ──────────────────────────────────────────────────
  const captureCanvas  = document.createElement('canvas');
  const captureCtx     = captureCanvas.getContext('2d');
  const CAPTURE_WIDTH  = 640;
  const CAPTURE_HEIGHT = 480;
  const JPEG_QUALITY   = 0.82;

  // ── Video Element Discovery ───────────────────────────────────────────────────
  function getBestVideoElement() {
    const videos = Array.from(document.querySelectorAll('video'));
    if (videos.length === 0) return null;

    // Filter: playing, has dimensions
    const live = videos.filter(
      (v) => !v.paused && v.videoWidth > 10 && v.videoHeight > 10
    );

    if (live.length === 0) return videos[0]; // Fallback to first

    // Prefer the largest video (likely main speaker / self-view)
    return live.sort(
      (a, b) => b.videoWidth * b.videoHeight - a.videoWidth * a.videoHeight
    )[0];
  }

  // ── Frame Capture ─────────────────────────────────────────────────────────────
  function captureFrame() {
    const video = getBestVideoElement();

    if (!video) {
      return null;
    }

    if (video.readyState < 2) {
      return null; // Video not ready
    }

    const vw = video.videoWidth  || CAPTURE_WIDTH;
    const vh = video.videoHeight || CAPTURE_HEIGHT;

    captureCanvas.width  = Math.min(vw, CAPTURE_WIDTH);
    captureCanvas.height = Math.min(vh, CAPTURE_HEIGHT);

    try {
      captureCtx.drawImage(video, 0, 0, captureCanvas.width, captureCanvas.height);
      return captureCanvas.toDataURL('image/jpeg', JPEG_QUALITY);
    } catch (err) {
      // Cross-origin video — cannot capture
      console.warn('[FaceShield] Frame capture blocked (cross-origin):', err.message);
      return null;
    }
  }

  // ── On-Page Overlay ───────────────────────────────────────────────────────────
  function createOverlay() {
    if (overlayEl) return;

    overlayEl = document.createElement('div');
    overlayEl.id = 'faceshield-overlay';
    overlayEl.innerHTML = `
      <div class="fso-header">
        <span class="fso-dot"></span>
        <span class="fso-title">AI FaceShield</span>
        <button class="fso-close" title="Close overlay">✕</button>
      </div>
      <div class="fso-body">
        <span class="fso-label" id="fso-label">Scanning…</span>
        <span class="fso-conf" id="fso-conf">—</span>
      </div>
    `;

    injectOverlayStyles();
    document.body.appendChild(overlayEl);
    overlayVisible = true;

    // Make draggable
    makeDraggable(overlayEl, overlayEl.querySelector('.fso-header'));

    // Close button
    overlayEl.querySelector('.fso-close').addEventListener('click', (e) => {
      e.stopPropagation();
      overlayEl.style.display = 'none';
      overlayVisible = false;
    });
  }

  function injectOverlayStyles() {
    if (document.getElementById('faceshield-overlay-styles')) return;

    const style = document.createElement('style');
    style.id = 'faceshield-overlay-styles';
    style.textContent = `
      #faceshield-overlay {
        position: fixed;
        top: 16px;
        right: 16px;
        z-index: 2147483647;
        background: rgba(2, 11, 24, 0.92);
        border: 1px solid rgba(0, 180, 216, 0.35);
        border-radius: 12px;
        font-family: 'Outfit', system-ui, sans-serif;
        font-size: 12px;
        color: #e0f0ff;
        min-width: 170px;
        backdrop-filter: blur(12px);
        box-shadow: 0 8px 32px rgba(0,0,0,0.5), 0 0 20px rgba(0,180,216,0.12);
        user-select: none;
        transition: opacity 0.3s;
      }
      .fso-header {
        display: flex;
        align-items: center;
        gap: 7px;
        padding: 8px 10px;
        border-bottom: 1px solid rgba(0,180,216,0.15);
        cursor: grab;
      }
      .fso-header:active { cursor: grabbing; }
      .fso-dot {
        width: 7px; height: 7px;
        border-radius: 50%;
        background: #06d6a0;
        box-shadow: 0 0 6px #06d6a0;
        animation: fso-blink 2s infinite;
      }
      @keyframes fso-blink { 0%,100%{opacity:1} 50%{opacity:0.3} }
      .fso-title {
        font-weight: 700;
        font-size: 11px;
        color: #00b4d8;
        letter-spacing: 0.05em;
        flex: 1;
      }
      .fso-close {
        background: none;
        border: none;
        color: #3d6382;
        font-size: 11px;
        cursor: pointer;
        line-height: 1;
        padding: 2px;
        border-radius: 4px;
        transition: color 0.2s;
      }
      .fso-close:hover { color: #ef233c; }
      .fso-body {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 8px 10px;
        gap: 10px;
      }
      .fso-label {
        font-size: 11px;
        font-weight: 600;
        color: #e0f0ff;
      }
      .fso-conf {
        font-family: 'JetBrains Mono', monospace;
        font-size: 12px;
        font-weight: 600;
        color: #00b4d8;
      }
      #faceshield-overlay.FAKE {
        border-color: rgba(239,35,60,0.6);
        box-shadow: 0 8px 32px rgba(239,35,60,0.25), 0 0 30px rgba(239,35,60,0.2);
      }
      #faceshield-overlay.FAKE .fso-dot {
        background: #ef233c;
        box-shadow: 0 0 8px #ef233c;
        animation: fso-danger 0.8s infinite;
      }
      @keyframes fso-danger { 0%,100%{opacity:1} 50%{opacity:0.2} }
      #faceshield-overlay.FAKE .fso-label { color: #ef233c; }
      #faceshield-overlay.REAL .fso-label { color: #06d6a0; }
    `;
    document.head.appendChild(style);
  }

  function updateOverlay(result) {
    if (!overlayEl || !overlayVisible) return;

    overlayEl.className = result.prediction || '';
    const labelEl = document.getElementById('fso-label');
    const confEl  = document.getElementById('fso-conf');

    if (labelEl) labelEl.textContent = result.prediction === 'FAKE'
      ? '🚨 FAKE DETECTED'
      : result.prediction === 'REAL'
      ? '✅ REAL'
      : '❓ No Face';

    if (confEl) confEl.textContent = `${(result.confidence * 100).toFixed(1)}%`;
  }

  function showOverlay() {
    if (!overlayEl) createOverlay();
    overlayEl.style.display = '';
    overlayVisible = true;
  }

  // ── Draggable Utility ─────────────────────────────────────────────────────────
  function makeDraggable(el, handle) {
    let startX = 0, startY = 0, startLeft = 0, startTop = 0;

    handle.addEventListener('mousedown', (e) => {
      e.preventDefault();
      startX    = e.clientX;
      startY    = e.clientY;
      startLeft = el.offsetLeft;
      startTop  = el.offsetTop;

      const onMove = (ev) => {
        const dx = ev.clientX - startX;
        const dy = ev.clientY - startY;
        el.style.left  = `${startLeft + dx}px`;
        el.style.top   = `${startTop  + dy}px`;
        el.style.right = 'auto';
      };

      const onUp = () => {
        document.removeEventListener('mousemove', onMove);
        document.removeEventListener('mouseup',   onUp);
      };

      document.addEventListener('mousemove', onMove);
      document.addEventListener('mouseup',   onUp);
    });
  }

  // ── Message Listener ──────────────────────────────────────────────────────────
  chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
    switch (msg.type) {
      case 'CAPTURE_FRAME': {
        const imageData = captureFrame();
        sendResponse({ imageData });
        break;
      }

      case 'SHOW_OVERLAY':
        showOverlay();
        sendResponse({ ok: true });
        break;

      case 'HIDE_OVERLAY':
        if (overlayEl) {
          overlayEl.style.display = 'none';
          overlayVisible = false;
        }
        sendResponse({ ok: true });
        break;

      case 'UPDATE_OVERLAY_RESULT':
        lastResult = msg.result;
        updateOverlay(msg.result);
        sendResponse({ ok: true });
        break;

      case 'PING':
        sendResponse({ pong: true, url: location.href });
        break;

      default:
        break;
    }
    return true; // Keep message channel open
  });

  // ── Auto-detect meeting pages ──────────────────────────────────────────────────
  const MEETING_HOSTS = [
    'meet.google.com',
    'zoom.us',
    'teams.microsoft.com',
    'webex.com',
    'whereby.com',
    'meet.jit.si',
    'skype.com',
  ];

  const isOnMeeting = MEETING_HOSTS.some((h) => location.hostname.includes(h));

  if (isOnMeeting) {
    // Wait for video elements to load, then show overlay
    const observer = new MutationObserver(() => {
      if (getBestVideoElement()) {
        observer.disconnect();
        chrome.storage.local.get(['faceshield_settings'], (result) => {
          if (result.faceshield_settings?.autoStart) {
            showOverlay();
            chrome.runtime.sendMessage({
              type:     'START_DETECTION',
              settings: result.faceshield_settings,
            });
          }
        });
      }
    });

    observer.observe(document.body, { childList: true, subtree: true });
  }

  console.log('[FaceShield] Content script ready. Meeting page:', isOnMeeting);
})();
