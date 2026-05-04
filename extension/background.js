chrome.runtime.onInstalled.addListener(() => {
  console.log("BTC Predictor Extension Installed.");
  chrome.storage.local.set({ isEnabled: true, confidenceFilter: 0.55 });
});

let lastTimestamp = "";

// Background loop for notifications
async function checkNewSignal() {
  chrome.storage.local.get(["isEnabled"], async (res) => {
    if (res.isEnabled === false) return;
    
    try {
      const resp = await fetch("http://localhost:8000/signal");
      if (!resp.ok) return;
      const data = await resp.json();
      
      if (data.status === "OK" && data.timestamp && data.timestamp !== lastTimestamp) {
        lastTimestamp = data.timestamp;
        
        if (data.action === "BUY") {
          chrome.notifications.create({
            type: "basic",
            iconUrl: "icon.png",
            title: "🔥 BTC AI Signal: BUY",
            message: `Entry: $${data.entry_price} | Risk: ${data.risk}`
          });
        }
      }
    } catch (e) {
      // API Offline
    }
  });
}

setInterval(checkNewSignal, 5000);
