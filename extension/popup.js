'use strict';

const API_BASE    = 'http://localhost:8000';
console.log("API_BASE:", API_BASE);
const POLL_MS     = 2000;
const PRICE_MS    = 500;

let _signalTimer    = null;
let _priceTimer     = null;
let _pollingStarted = false;
let _debugTimer     = null;

let priceWs = null;
let wsAlive = false;
let reconnectTimer = null;
let _lastSigTime = '--';

async function generateDeviceId() {
  const raw = [
    navigator.userAgent,
    String(screen.width),
    String(screen.height),
    Intl.DateTimeFormat().resolvedOptions().timeZone,
    navigator.language,
  ].join('|');
  const buf  = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(raw));
  const hex  = Array.from(new Uint8Array(buf)).map(b => b.toString(16).padStart(2,'0')).join('');
  return 'dev-' + hex.slice(0, 32);
}

function storageGet(key) {
  return new Promise(resolve => chrome.storage.local.get([key], r => resolve(r[key] ?? null)));
}
function storageSet(key, val) {
  return new Promise(resolve => chrome.storage.local.set({ [key]: val }, resolve));
}
function storageRemove(key) {
  return new Promise(resolve => chrome.storage.local.remove(key, resolve));
}

async function authFetch(path) {
  const token = await storageGet('token');
  if (!token) throw new Error('No token');
  return fetch(`${API_BASE}${path}`, {
    headers: { 'Authorization': `Bearer ${token}` },
  });
}

function showLoginScreen() {
  document.getElementById('login-screen').classList.remove('hidden');
  document.getElementById('main-app').classList.remove('visible');
  clearLoginError();
  document.getElementById('key-input').value = '';
}

function showMainApp() {
  document.getElementById('login-screen').classList.add('hidden');
  document.getElementById('main-app').classList.add('visible');
}

function setLoginError(msg) {
  const el = document.getElementById('login-error');
  el.textContent = msg;
  el.classList.add('visible');
  document.getElementById('key-input').classList.add('error');
}
function clearLoginError() {
  const el = document.getElementById('login-error');
  el.textContent = '';
  el.classList.remove('visible');
  document.getElementById('key-input').classList.remove('error');
}
function setLoginLoading(loading) {
  const btn = document.getElementById('btn-login');
  btn.disabled    = loading;
  btn.textContent = loading ? 'Verifying...' : 'Unlock Access';
}

async function login() {
  const keyStr = document.getElementById('key-input').value.trim().toUpperCase();
  if (!keyStr) { setLoginError('Please enter your access key.'); return; }

  clearLoginError();
  setLoginLoading(true);

  try {
    const deviceId = await generateDeviceId();
    const res  = await fetch(`${API_BASE}/auth/verify-key`, {
      method:  'POST',
      headers: { 'Content-Type': 'application/json' },
      body:    JSON.stringify({ key: keyStr, device_id: deviceId }),
    });
    const data = await res.json();

    if (res.ok && data.status === 'OK') {
      await storageSet('token', data.token);
      chrome.runtime.sendMessage({ type: "LOGIN_SUCCESS" });
      showMainApp();
      startPolling();
    } else {
      const map = {
        'invalid key':                        'Invalid key. Please check and try again.',
        'key disabled':                       'This key has been disabled.',
        'key expired':                        'This key has expired.',
        'key already used on another device': 'Key already linked to another device.',
      };
      const raw = data.error || data.message || 'Login failed.';
      setLoginError(map[raw] || raw);
    }
  } catch (err) {
    setLoginError('Cannot reach server. Is the backend running?');
  } finally {
    setLoginLoading(false);
  }
}

function resetUI() {
  document.getElementById('last-action').innerText = 'WAITING';
  document.getElementById('last-entry').innerText  = 'Entry: -';
  document.getElementById('m1-name').innerText     = 'M1: -';
  document.getElementById('m1-auc').innerText      = '';
  document.getElementById('m1-win').innerText      = '--%';
  document.getElementById('m1-today').innerText    = '--%';
  document.getElementById('m1-bar').style.width    = '0%';
  document.getElementById('m2-name').innerText     = 'M2: -';
  document.getElementById('m2-auc').innerText      = '';
  document.getElementById('m2-win').innerText      = '--%';
  document.getElementById('m2-today').innerText    = '--%';
  document.getElementById('m2-bar').style.width    = '0%';
  
  const signalBox = document.getElementById('signal-box');
  document.getElementById('last-action').style.color = '#f39c12';
  signalBox.style.background  = 'rgba(255,180,0,0.08)';
  signalBox.style.borderColor = 'rgba(255,180,0,0.2)';
  
  const liveEl = document.getElementById('live-price');
  if (liveEl) liveEl.innerText = '';
}

async function logout() {
  await storageRemove('token');
  chrome.runtime.sendMessage({ type: "LOGOUT" });
  stopPolling();
  closeWebSocket();
  resetUI();
  showLoginScreen();
}

chrome.runtime.onMessage.addListener((msg) => {
  if (msg.type === "LOGOUT") {
    stopPolling();
    closeWebSocket();
    resetUI();
    showLoginScreen();
  }
});

async function startPolling() {
  const token = await storageGet('token');
  if (!token) return;
  if (_pollingStarted) stopPolling();

  fetchSignal();
  connectPriceWs();
  
  _signalTimer = setInterval(fetchSignal, POLL_MS);
  _priceTimer  = setInterval(startPriceBootstrap, PRICE_MS);
  _debugTimer = setInterval(updateDebugPanel, 1000);
  updateDebugPanel();

  _pollingStarted = true;
}

function stopPolling() {
  clearInterval(_signalTimer);
  clearInterval(_priceTimer);
  clearInterval(_debugTimer);
  _signalTimer    = null;
  _priceTimer     = null;
  _debugTimer     = null;
  _pollingStarted = false;
}

function closeWebSocket() {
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

async function fetchSignal() {
  const token = await storageGet('token');
  if (!token) return;
  try {
    const res = await authFetch('/signal');
    if (res.status === 401 || res.status === 403) { await logout(); return; }
    if (!res.ok) { setOffline(); return; }

    const data = await res.json();
    if (data.status === 'NO_DATA') {
      resetUI();
      setOnline();
      return;
    }

    _lastSigTime = data.timestamp || new Date().toISOString();
    renderSignal(data);
    setOnline();
  } catch (err) {
    setOffline();
  }
}

async function connectPriceWs() {
  const token = await storageGet('token');
  if (!token) return;
  if (priceWs && (priceWs.readyState === WebSocket.CONNECTING || priceWs.readyState === WebSocket.OPEN)) return;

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
      if (ev.code === 4001 || ev.code === 4003) return; // Auth rejected
      reconnectTimer = setTimeout(connectPriceWs, 1000);
    };
    priceWs.onerror = () => {};
  } catch {
    reconnectTimer = setTimeout(connectPriceWs, 1000);
  }
}

async function startPriceBootstrap() {
  if (wsAlive) return;
  const token = await storageGet('token');
  if (!token) return;
  try {
    const res = await authFetch('/price');
    if (!res.ok) return;
    const data = await res.json();
    updateLivePrice(data.price);
  } catch (_) {}
}

function updateLivePrice(price) {
  const formatted = Number(price).toLocaleString(undefined, { minimumFractionDigits: 2 });
  const liveEl = document.getElementById('live-price');
  if (liveEl) liveEl.innerText = `Live: $${formatted}`;
}

function updateDebugPanel() {
  document.getElementById('debug-last-sig').innerText = _lastSigTime;
  const now = new Date();
  const mins = now.getMinutes();
  const currentCandleMin = Math.floor(mins / 5) * 5;
  const h = now.getHours().toString().padStart(2, '0');
  const mCandle = currentCandleMin.toString().padStart(2, '0');
  document.getElementById('debug-candle').innerText = `${h}:${mCandle}`;
  const nextMin = (Math.floor(mins / 5) + 1) * 5;
  const nextDate = new Date(now);
  if (nextMin === 60) {
      nextDate.setHours(now.getHours() + 1, 0, 0, 0);
  } else {
      nextDate.setMinutes(nextMin, 0, 0);
  }
  const diffSec = Math.max(0, Math.floor((nextDate - now) / 1000));
  const minLeft = Math.floor(diffSec / 60).toString().padStart(2, '0');
  const secLeft = (diffSec % 60).toString().padStart(2, '0');
  document.getElementById('debug-next').innerText = `${minLeft}:${secLeft}`;
}

function getColor(auc) { return auc >= 0.60 ? '#00ff88' : '#ff4d4d'; }

function renderSignal(data) {
  const dirIcon = d => d === 'UP' ? '↑' : d === 'DOWN' ? '↓' : '—';
  const pct     = v => `${Math.round(v * 100)}%`;

  if (data.m1) {
    const dir  = data.m1.direction;
    const conf = data.m1.confidence;
    const auc  = parseFloat((data.m1.name.match(/AUC_([\d.]+)/) || [])[1] || 0);
    document.getElementById('m1-name').innerText = `M1 ${dirIcon(dir)} ${pct(conf)}`;
    const aucEl = document.getElementById('m1-auc');
    aucEl.innerText   = auc ? `AUC: ${auc}` : '';
    aucEl.style.color = getColor(auc);
    document.getElementById('m1-win').innerText   = `${data.m1.win_rate}%`;
    document.getElementById('m1-today').innerText = `${data.m1.today_win_rate}%`;
    document.getElementById('m1-bar').style.width = `${data.m1.win_rate}%`;
  }

  if (data.m2) {
    const dir  = data.m2.direction;
    const conf = data.m2.confidence;
    const auc  = parseFloat((data.m2.name.match(/AUC_([\d.]+)/) || [])[1] || 0);
    document.getElementById('m2-name').innerText = `M2 ${dirIcon(dir)} ${pct(conf)}`;
    const aucEl = document.getElementById('m2-auc');
    aucEl.innerText   = auc ? `AUC: ${auc}` : '';
    aucEl.style.color = getColor(auc);
    document.getElementById('m2-win').innerText   = `${data.m2.win_rate}%`;
    document.getElementById('m2-today').innerText = `${data.m2.today_win_rate}%`;
    document.getElementById('m2-bar').style.width = `${data.m2.win_rate}%`;
  }

  const actionEl  = document.getElementById('last-action');
  const signalBox = document.getElementById('signal-box');
  actionEl.innerText = data.action;

  if (data.action.includes('BUY')) {
    actionEl.style.color        = '#00ff88';
    signalBox.style.background  = 'rgba(0,255,136,0.08)';
    signalBox.style.borderColor = 'rgba(0,255,136,0.2)';
  } else if (data.action.includes('SKIP') || data.action.includes('WAIT')) {
    actionEl.style.color        = '#f39c12';
    signalBox.style.background  = 'rgba(255,180,0,0.08)';
    signalBox.style.borderColor = 'rgba(255,180,0,0.2)';
  } else {
    actionEl.style.color        = '#ff4d4d';
    signalBox.style.background  = 'rgba(255,77,77,0.08)';
    signalBox.style.borderColor = 'rgba(255,77,77,0.2)';
  }

  const entry = Number(data.entry_price);
  document.getElementById('last-entry').innerText =
    `Entry: $${entry.toLocaleString(undefined, { minimumFractionDigits: 2 })}`;

  updateLivePrice(data.price);
}

function setOnline() {
  document.getElementById('status-text').innerText        = 'Status: RUNNING';
  document.getElementById('status-text').style.color      = '#00ff88';
  document.getElementById('live-indicator').style.background  = '#00ff88';
  document.getElementById('live-indicator').style.boxShadow   = '0 0 8px #00ff88';
}

function setOffline() {
  document.getElementById('status-text').innerText        = 'Status: OFFLINE';
  document.getElementById('status-text').style.color      = '#ff4d4d';
  document.getElementById('live-indicator').style.background  = '#ff4d4d';
  document.getElementById('live-indicator').style.boxShadow   = '0 0 8px #ff4d4d';
}

document.addEventListener('DOMContentLoaded', async () => {
  const toggle = document.getElementById('toggle-overlay');
  chrome.storage.local.get(['isEnabled'], r => {
    if (r.isEnabled !== undefined) toggle.checked = r.isEnabled;
  });
  toggle.addEventListener('change', e => {
    const isEnabled = e.target.checked;
    chrome.storage.local.set({ isEnabled });
    chrome.tabs.query({ active: true, currentWindow: true }, tabs => {
      if (tabs[0]) chrome.tabs.sendMessage(tabs[0].id, { action: 'toggleOverlay', enabled: isEnabled }).catch(() => {});
    });
  });

  document.getElementById('btn-refresh').addEventListener('click', () => {
    fetchSignal();
    const btn = document.getElementById('btn-refresh');
    btn.innerText = 'Refreshing...';
    setTimeout(() => { btn.innerText = 'Refresh Stats'; }, 1000);
  });

  document.getElementById('btn-chart').addEventListener('click', () => {
    chrome.tabs.create({ url: 'https://polymarket.com/market/btc-up-or-down-5m' });
  });

  document.getElementById('btn-login').addEventListener('click', login);
  document.getElementById('key-input').addEventListener('keydown', e => {
    if (e.key === 'Enter') login();
  });
  document.getElementById('key-input').addEventListener('input', e => {
    const pos = e.target.selectionStart;
    e.target.value = e.target.value.toUpperCase();
    e.target.setSelectionRange(pos, pos);
    clearLoginError();
  });

  document.getElementById('btn-logout').addEventListener('click', logout);

  const saved = await storageGet('token');
  if (saved) {
    showMainApp();
    startPolling();
  } else {
    showLoginScreen();
  }
});
