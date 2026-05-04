'use strict';

const API_BASE   = 'http://localhost:8000';
console.log("API_BASE:", API_BASE);
const SIGNAL_MS  = 2000;
const PRICE_MS   = 400;
const OVERLAY_ID = 'ai-bar';

let overlayElement = null;

let _signalTimer   = null;
let _signalRunning = false;

let priceWs        = null;
let wsAlive        = false;
let reconnectTimer = null;

function storageGet(key) {
  return new Promise(resolve => chrome.storage.local.get([key], r => resolve(r[key] ?? null)));
}

async function authFetch(path) {
  const token = await storageGet('token');
  if (!token) return Promise.reject(new Error('no token'));
  return fetch(`${API_BASE}${path}`, {
    headers: { 'Authorization': `Bearer ${token}` },
  });
}

function createOverlay() {
  if (overlayElement) return;
  overlayElement = document.createElement('div');
  overlayElement.id = OVERLAY_ID;
  overlayElement.innerHTML = `
    <span class="live-price-pill" id="btc-live-pill">
      <span class="live-dot"></span>
      <span id="btc-live-value">--</span>
      <span class="live-tag">LIVE</span>
    </span>
    <span class="bar-sep"></span>
    <span class="m1" id="btc-pred-m1">M1: -</span>
    <span class="m2" id="btc-pred-m2">M2: -</span>
    <span class="decision" id="btc-pred-action">WAITING</span>
    <span class="entry" id="btc-pred-entry">Entry: -</span>
  `;
}

function injectOverlay() {
  if (document.getElementById(OVERLAY_ID)) return;
  const title = document.querySelector('h1');
  if (!title) return;
  if (!overlayElement) createOverlay();
  const header = title.closest('div');
  if (!header) return;

  let divider = header.nextElementSibling;
  while (divider) {
    const s = window.getComputedStyle(divider);
    if (s.borderBottomWidth === '1px' || s.height === '1px' || s.backgroundColor.includes('rgba')) break;
    divider = divider.nextElementSibling;
  }

  if (divider && divider.parentNode) {
    divider.parentNode.insertBefore(overlayElement, divider.nextSibling);
  } else {
    header.parentNode.insertBefore(overlayElement, header.nextSibling);
  }
}

function clearOverlay() {
  const actionEl = document.getElementById('btc-pred-action');
  if (actionEl) { actionEl.innerText = 'WAITING'; actionEl.className = 'decision'; }
  const m1 = document.getElementById('btc-pred-m1');
  if (m1) m1.innerText = 'M1: -';
  const m2 = document.getElementById('btc-pred-m2');
  if (m2) m2.innerText = 'M2: -';
  const entry = document.getElementById('btc-pred-entry');
  if (entry) entry.innerText = 'Entry: -';
}

function updateLivePrice(price) {
  const valueEl = document.getElementById('btc-live-value');
  if (!valueEl) return;
  valueEl.textContent = `$${Number(price).toLocaleString(undefined, {
    minimumFractionDigits: 2, maximumFractionDigits: 2,
  })}`;
  const pill = document.getElementById('btc-live-pill');
  if (pill) pill.className = 'live-price-pill live-active';
}

function updateUI(data) {
  if (!overlayElement) return;

  if (data.status === 'NO_DATA') {
    clearOverlay();
    return;
  }

  if (data.m1) {
    const dir   = data.m1.direction;
    const conf  = Math.round(data.m1.confidence * 100);
    const arrow = dir === 'UP' ? '↑' : '↓';
    const color = dir === 'UP' ? '#00ff88' : '#ff4d4d';
    const el = document.getElementById('btc-pred-m1');
    if (el) el.innerHTML = `M1: <span style="color:${color}">${arrow} ${conf}%</span>`;
  }

  if (data.m2) {
    const dir   = data.m2.direction;
    const conf  = Math.round(data.m2.confidence * 100);
    const arrow = dir === 'UP' ? '↑' : '↓';
    const color = dir === 'UP' ? '#00ff88' : '#ff4d4d';
    const el = document.getElementById('btc-pred-m2');
    if (el) el.innerHTML = `M2: <span style="color:${color}">${arrow} ${conf}%</span>`;
  }

  const actionEl = document.getElementById('btc-pred-action');
  if (actionEl) {
    if (data.action && data.action.includes('BUY')) {
      actionEl.innerText = 'BUY';
      actionEl.className = 'decision buy';
    } else if (data.action && (data.action.includes('SKIP') || data.action.includes('WAIT'))) {
      actionEl.innerText = data.action.includes('DISAGREE') ? 'DISAGREE' : 'SKIP';
      actionEl.className = 'decision skip';
    } else {
      actionEl.innerText = data.action || 'WAIT';
      actionEl.className = 'decision';
    }
  }

  const entryEl = document.getElementById('btc-pred-entry');
  if (entryEl && data.entry_price != null) {
    entryEl.innerText = `Entry: $${Number(data.entry_price).toLocaleString(undefined, { minimumFractionDigits: 2 })}`;
  }

  if (data.price) updateLivePrice(data.price);
}

async function fetchSignal() {
  const token = await storageGet('token');
  if (!token) return;
  try {
    const res = await authFetch('/signal');
    if (!res.ok) {
      if (res.status === 401 || res.status === 403) {
        stopSignalPolling();
      }
      return;
    }
    const data = await res.json();
    updateUI(data);
  } catch (err) {}
}

function startSignalPolling() {
  if (_signalRunning) return;
  fetchSignal();
  _signalTimer   = setInterval(fetchSignal, SIGNAL_MS);
  _signalRunning = true;
}

function stopSignalPolling() {
  clearInterval(_signalTimer);
  _signalTimer   = null;
  _signalRunning = false;
}

async function connectPriceWs() {
  const token = await storageGet('token');
  if (!token) return;
  if (priceWs && (priceWs.readyState === WebSocket.CONNECTING ||
                  priceWs.readyState === WebSocket.OPEN)) return;

  try {
    const base = new URL(API_BASE.startsWith('http') ? API_BASE : window.location.origin);
    const protocol = base.protocol === 'https:' ? 'wss:' : 'ws:';
    const final_url = `${protocol}//${base.host}/ws?token=${token}`;
    console.log("Connecting WS:", final_url);
    priceWs = new WebSocket(final_url);

    priceWs.onopen = () => {
      wsAlive = true;
      if (reconnectTimer) { clearTimeout(reconnectTimer); reconnectTimer = null; }
    };

    priceWs.onmessage = (event) => {
      try {
        const data = JSON.parse(event.data);
        if (data.price > 0) updateLivePrice(data.price);
      } catch {}
    };

    priceWs.onclose = (ev) => {
      wsAlive = false;
      priceWs = null;
      if (ev.code === 4001 || ev.code === 4003) {
        return;
      }
      reconnectTimer = setTimeout(connectPriceWs, 1000);
    };

    priceWs.onerror = () => { };

  } catch {
    reconnectTimer = setTimeout(connectPriceWs, 1000);
  }
}

function closePriceWs() {
  if (priceWs) {
    priceWs.close();
    priceWs = null;
  }
  wsAlive = false;
  if (reconnectTimer) {
    clearTimeout(reconnectTimer);
    reconnectTimer = null;
  }
}

function startPriceBootstrap() {
  const timer = setInterval(async () => {
    if (wsAlive) { clearInterval(timer); return; }
    const token = await storageGet('token');
    if (!token) return;
    try {
      const res  = await authFetch('/price');
      if (!res.ok) return;
      const data = await res.json();
      if (data.price > 0) updateLivePrice(data.price);
    } catch {}
  }, PRICE_MS);
}

const observer = new MutationObserver(() => {
  if (!document.getElementById(OVERLAY_ID)) {
    chrome.storage.local.get(['isEnabled'], (res) => {
      if (res.isEnabled !== false) injectOverlay();
    });
  }
});
observer.observe(document.body, { childList: true, subtree: true });

chrome.runtime.onMessage.addListener((msg) => {
  if (msg.action === 'toggleOverlay') {
    if (overlayElement) {
      overlayElement.classList.toggle('hidden', !msg.enabled);
    } else if (msg.enabled) {
      injectOverlay();
      fetchSignal();
    }
  } else if (msg.type === "LOGIN_SUCCESS") {
    startSystem();
  } else if (msg.type === "LOGOUT") {
    stopSystem();
  }
});

function stopSystem() {
  stopSignalPolling();
  closePriceWs();
  clearOverlay();
}

async function startSystem() {
  const token = await storageGet('token');
  if (!token) {
    injectOverlay();
    clearOverlay();
    return;
  }
  injectOverlay();
  connectPriceWs();
  startPriceBootstrap();
  startSignalPolling();
}

chrome.storage.local.get(['isEnabled'], (res) => {
  if (res.isEnabled === false) return;
  startSystem();
});