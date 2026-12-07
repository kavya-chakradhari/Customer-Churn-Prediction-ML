const form = document.getElementById("churn-form");
const rawTextEl = document.getElementById("raw-text");
const parseStatusEl = document.getElementById("parse-status");
const errorBannerEl = document.getElementById("error-banner");
const resultPlaceholderEl = document.getElementById("result-placeholder");
const resultContentEl = document.getElementById("result-content");
const modelBadgeEl = document.getElementById("model-badge");

// Tab switching
document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => switchTab(btn.dataset.tab));
});

function switchTab(tabId) {
  document.querySelectorAll(".tab-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.tab === tabId);
  });
  document.querySelectorAll(".tab-panel").forEach((p) => {
    p.classList.toggle("active", p.id === tabId);
  });
}

// Health check on load
async function checkHealth() {
  try {
    const res = await fetch("/api/health");
    const data = await res.json();
    if (data.model_ready) {
      const acc = data.test_accuracy ? `${(data.test_accuracy * 100).toFixed(1)}%` : "ready";
      modelBadgeEl.textContent = `${data.selected_model || "Model"} (${acc} acc)`;
      modelBadgeEl.className = "badge badge-low";
    } else {
      modelBadgeEl.textContent = "Model not trained";
      modelBadgeEl.className = "badge badge-high";
    }
  } catch {
    modelBadgeEl.textContent = "API unreachable";
    modelBadgeEl.className = "badge badge-high";
  }
}

function setFormValues(values) {
  Object.entries(values).forEach(([key, val]) => {
    const el = form.elements.namedItem(key);
    if (el) {
      el.value = String(val);
    }
  });
}

function getFormPayload() {
  const data = new FormData(form);
  const payload = {};
  for (const [key, value] of data.entries()) {
    if (key === "SeniorCitizen" || key === "tenure") {
      payload[key] = parseInt(value, 10);
    } else if (key === "MonthlyCharges" || key === "TotalCharges") {
      payload[key] = parseFloat(value);
    } else {
      payload[key] = value;
    }
  }
  return payload;
}

function showError(message) {
  errorBannerEl.textContent = message;
  errorBannerEl.classList.remove("hidden");
}

function clearError() {
  errorBannerEl.classList.add("hidden");
  errorBannerEl.textContent = "";
}

function renderPrediction(result) {
  clearError();
  resultPlaceholderEl.classList.add("hidden");
  resultContentEl.classList.remove("hidden");

  const verdictEl = document.getElementById("verdict-value");
  verdictEl.textContent = result.churn_prediction === "Yes" ? "Likely to Churn" : "Likely to Stay";

  const riskBadge = document.getElementById("risk-badge");
  riskBadge.textContent = `${result.risk_level} Risk`;
  riskBadge.className = `badge badge-${result.risk_level.toLowerCase()}`;

  document.getElementById("prob-text").textContent = `${result.churn_probability}%`;
  const probBar = document.getElementById("prob-bar");
  probBar.style.width = `${result.churn_probability}%`;
  probBar.style.background =
    result.risk_level === "High"
      ? "var(--high)"
      : result.risk_level === "Medium"
      ? "var(--medium)"
      : "var(--low)";

  document.getElementById(
    "model-meta"
  ).textContent = `Model: ${result.model_name} (Test Accuracy: ${result.model_accuracy}%)`;

  const list = document.getElementById("drivers-list");
  list.innerHTML = "";
  result.top_drivers.forEach((d) => {
    const li = document.createElement("li");
    li.innerHTML = `
      <div class="driver-top">
        <span>${d.feature}: ${d.value}</span>
        <span>${d.importance}% weight</span>
      </div>
      <div class="driver-note">${d.note}</div>
    `;
    list.appendChild(li);
  });
}

async function runPrediction(payload) {
  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || "Prediction failed.");
    }
    renderPrediction(data);
  } catch (err) {
    showError(err.message);
  }
}

async function parseText() {
  const text = rawTextEl.value.trim();
  if (!text) {
    showError("Please enter some customer text first.");
    return null;
  }
  clearError();
  const res = await fetch("/api/parse-text", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text }),
  });
  const data = await res.json();
  if (!res.ok) {
    throw new Error(data.detail || "Failed to parse text.");
  }

  setFormValues(data.features);
  const parts = [`Extracted ${data.extracted_fields.length} field(s)`];
  if (data.inferred_fields.length) {
    parts.push(`inferred: ${data.inferred_fields.join(", ")}`);
  }
  if (data.missing_fields.length) {
    parts.push(`defaulted ${data.missing_fields.length} missing field(s)`);
  }
  parseStatusEl.textContent = parts.join(" | ");
  parseStatusEl.classList.remove("hidden");
  return data.features;
}

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  await runPrediction(getFormPayload());
});

document.getElementById("btn-parse-review").addEventListener("click", async () => {
  try {
    const features = await parseText();
    if (features) {
      switchTab("form-tab");
    }
  } catch (err) {
    showError(err.message);
  }
});

document.getElementById("btn-parse-predict").addEventListener("click", async () => {
  try {
    const features = await parseText();
    if (features) {
      await runPrediction(features);
    }
  } catch (err) {
    showError(err.message);
  }
});

// Sample presets
document.getElementById("preset-high-risk").addEventListener("click", () => {
  setFormValues({
    gender: "Female",
    SeniorCitizen: 1,
    Partner: "No",
    Dependents: "No",
    tenure: 2,
    PhoneService: "Yes",
    MultipleLines: "Yes",
    InternetService: "Fiber optic",
    OnlineSecurity: "No",
    OnlineBackup: "No",
    DeviceProtection: "No",
    TechSupport: "No",
    StreamingTV: "Yes",
    StreamingMovies: "Yes",
    Contract: "Month-to-month",
    PaperlessBilling: "Yes",
    PaymentMethod: "Electronic check",
    MonthlyCharges: 95.5,
    TotalCharges: 191.0,
  });
});

document.getElementById("preset-low-risk").addEventListener("click", () => {
  setFormValues({
    gender: "Male",
    SeniorCitizen: 0,
    Partner: "Yes",
    Dependents: "Yes",
    tenure: 60,
    PhoneService: "Yes",
    MultipleLines: "Yes",
    InternetService: "DSL",
    OnlineSecurity: "Yes",
    OnlineBackup: "Yes",
    DeviceProtection: "Yes",
    TechSupport: "Yes",
    StreamingTV: "No",
    StreamingMovies: "No",
    Contract: "Two year",
    PaperlessBilling: "No",
    PaymentMethod: "Bank transfer (automatic)",
    MonthlyCharges: 64.25,
    TotalCharges: 3855.0,
  });
});

document.getElementById("sample-text-kv").addEventListener("click", () => {
  rawTextEl.value = [
    "gender: Female",
    "SeniorCitizen: 0",
    "Partner: No",
    "Dependents: No",
    "tenure: 3",
    "InternetService: Fiber optic",
    "OnlineSecurity: No",
    "TechSupport: No",
    "Contract: Month-to-month",
    "PaperlessBilling: Yes",
    "PaymentMethod: Electronic check",
    "MonthlyCharges: 89.50",
  ].join("\n");
});

document.getElementById("sample-text-nl").addEventListener("click", () => {
  rawTextEl.value =
    "Male customer, married with dependents, 48 months tenure on a two-year contract. Uses DSL internet with online security and tech support, pays by credit card, paperless billing, monthly charges $65.00.";
});

checkHealth();
