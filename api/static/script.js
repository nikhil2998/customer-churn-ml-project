document.getElementById("churn-form").addEventListener("submit", async function (e) {
  e.preventDefault();

  const formData = new FormData(this);
  const payload = {
    gender: formData.get("gender"),
    senior_citizen: parseInt(formData.get("senior_citizen")),
    tenure: parseInt(formData.get("tenure")),
    contract: formData.get("contract"),
    monthly_charges: parseFloat(formData.get("monthly_charges")),
    total_charges: parseFloat(formData.get("total_charges")),
    internet_service: formData.get("internet_service"),
    tech_support: formData.get("tech_support"),
  };

  const resultDiv = document.getElementById("result");
  resultDiv.textContent = "Predicting...";
  resultDiv.style.background = "#f0f0f0";

  try {
    const response = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await response.json();

    const willChurn = data.churn_prediction === 1;
    resultDiv.textContent = willChurn
      ? `⚠️ Likely to churn (probability: ${data.churn_probability})`
      : `✅ Likely to stay (churn probability: ${data.churn_probability})`;
    resultDiv.style.background = willChurn ? "#fee2e2" : "#dcfce7";
  } catch (err) {
    resultDiv.textContent = "Error getting prediction. Check the server logs.";
    resultDiv.style.background = "#fee2e2";
  }
});
