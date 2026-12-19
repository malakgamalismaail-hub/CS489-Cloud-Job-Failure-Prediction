const byId = id => document.getElementById(id);
const percent = value => (value * 100).toFixed(2) + "%";
let assessed = null;
let revision = 0;
async function request(path, payload) {
  const response = await fetch(path, payload === undefined ? {} : {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(payload)
  });
  const data = await response.json();
  if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : "Request failed");
  return data;
}
async function readiness() {
  const status = byId("health");
  try {
    await request("/health");
    status.textContent = "Models ready";
    status.className = "status ready";
  } catch {
    status.textContent = "Models unavailable";
    status.className = "status offline";
  }
}
function clearAssessment() {
  revision++;
  assessed = null;
  byId("probability").textContent = "—";
  byId("score-bar").style.width = "0";
  byId("decision").textContent = "Awaiting assessment";
  byId("risk").textContent = "—";
  byId("threshold").textContent = "Operational threshold appears after prediction.";
  byId("comparison").textContent = "Run an assessment to compare both models.";
  byId("advice").textContent = "An assessment is required before recommendations are displayed.";
  byId("contributions").replaceChildren();
  byId("explain").disabled = true;
}
byId("workload").addEventListener("input", clearAssessment);
byId("workload").addEventListener("submit", async event => {
  event.preventDefault();
  clearAssessment();
  const current = revision;
  byId("error").textContent = "";
  const values = Object.fromEntries([...new FormData(event.target)].map(([key, value]) => [key, Number(value)]));
  byId("submit").disabled = true;
  try {
    const data = await request("/predict", values);
    if (current !== revision) return;
    assessed = values;
    byId("probability").textContent = percent(data.failure_probability);
    byId("score-bar").style.width = percent(data.failure_probability);
    byId("decision").textContent = data.prediction ? "1 · Failure alert" : "0 · Normal";
    byId("risk").textContent = data.risk_level;
    byId("threshold").textContent = "XGBoost operational threshold: " + percent(data.threshold);
    byId("comparison").replaceChildren();
    for (const [name, model] of Object.entries(data.models)) {
      const row = document.createElement("div");
      row.className = "model-row";
      const label = document.createElement("strong");
      label.textContent = name === "baseline" ? "Logistic Regression" : "XGBoost";
      const result = document.createElement("span");
      result.textContent = percent(model.failure_probability) + " · " + (model.prediction ? "Alert" : "Normal") + " · threshold " + percent(model.threshold);
      row.append(label, result);
      byId("comparison").append(row);
    }
    byId("advice").textContent = data.prediction
      ? "Review workload resource requests and scheduling priority, inspect relevant cluster logs, and consider closer monitoring before intervention."
      : "Continue routine monitoring and validate resource requests against workload requirements.";
    byId("explain").disabled = false;
  } catch (error) {
    if (current === revision) byId("error").textContent = error.message;
  } finally {
    byId("submit").disabled = false;
    readiness();
  }
});
byId("explain").addEventListener("click", async () => {
  if (!assessed) return;
  const current = revision;
  const target = byId("contributions");
  byId("explain").disabled = true;
  target.textContent = "Calculating explanation…";
  try {
    const data = await request("/explain", assessed);
    if (current !== revision) return;
    target.replaceChildren();
    const max = Math.max(...data.contributions.map(item => Math.abs(item.contribution)), 0.000001);
    for (const item of data.contributions) {
      const row = document.createElement("div");
      row.className = "shap-row";
      const label = document.createElement("span");
      label.textContent = item.feature + " · " + item.contribution.toFixed(4);
      const track = document.createElement("div");
      track.className = "shap-track";
      const bar = document.createElement("div");
      bar.style.width = percent(Math.abs(item.contribution) / max);
      if (item.contribution > 0) bar.className = "positive";
      track.append(bar);
      row.append(label, track);
      target.append(row);
    }
  } catch (error) {
    if (current === revision) target.textContent = error.message;
  } finally {
    if (current === revision) byId("explain").disabled = false;
  }
});
readiness();
setInterval(readiness, 30000);
