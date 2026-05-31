async function analyze() {
  const text = document.getElementById("textInput").value.trim();
  if (!text) return;

  const btn = document.getElementById("analyzeBtn");
  btn.disabled = true;
  btn.querySelector(".btn-text").style.display = "none";
  btn.querySelector(".spinner").style.display = "inline";

  try {
    const res = await fetch("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    const data = await res.json();
    if (data.error) { alert(data.error); return; }
    displayResult(data);
  } catch (e) {
    alert("Error connecting to server. Is app.py running?");
  } finally {
    btn.disabled = false;
    btn.querySelector(".btn-text").style.display = "inline";
    btn.querySelector(".spinner").style.display = "none";
  }
}

function displayResult(data) {
  const card = document.getElementById("resultCard");
  card.style.display = "block";

  const badge = document.getElementById("labelBadge");
  badge.textContent = data.label;
  badge.className = "label-badge " + (data.label === "POSITIVE" ? "positive" : "negative");

  document.getElementById("confidenceText").textContent =
    (data.confidence * 100).toFixed(1) + "%";

  document.getElementById("posBar").style.width = (data.scores.positive * 100) + "%";
  document.getElementById("negBar").style.width = (data.scores.negative * 100) + "%";
  document.getElementById("posScore").textContent = (data.scores.positive * 100).toFixed(1) + "%";
  document.getElementById("negScore").textContent = (data.scores.negative * 100).toFixed(1) + "%";

  document.getElementById("explanationText").textContent = data.explanation || "—";

  card.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

async function handleFile(input) {
  const file = input.files[0];
  if (!file) return;

  const formData = new FormData();
  formData.append("file", file);

  const resultsDiv = document.getElementById("batchResults");
  resultsDiv.innerHTML = "<p style='font-family:monospace;color:#6b7280;font-size:0.82rem'>⏳ Processing…</p>";

  try {
    const res = await fetch("/api/batch", { method: "POST", body: formData });
    const data = await res.json();
    if (data.error) { resultsDiv.innerHTML = `<p style='color:#ff4f6a'>${data.error}</p>`; return; }

    resultsDiv.innerHTML = `<p style='font-family:monospace;font-size:0.78rem;color:#6b7280;margin-bottom:0.5rem'>${data.count} rows processed</p>` +
      data.results.map(r => `
        <div class="batch-row">
          <span class="btext">${r.text}</span>
          <span class="batch-label ${r.label === 'POSITIVE' ? 'pos' : 'neg'}">${r.label}</span>
          <span style="color:#6b7280;margin-left:0.5rem;font-size:0.75rem">${(r.confidence*100).toFixed(0)}%</span>
        </div>`).join("");
  } catch (e) {
    resultsDiv.innerHTML = "<p style='color:#ff4f6a'>Server error.</p>";
  }
}

// Allow Enter key to trigger analysis
document.addEventListener("DOMContentLoaded", () => {
  document.getElementById("textInput").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && e.ctrlKey) analyze();
  });
});
