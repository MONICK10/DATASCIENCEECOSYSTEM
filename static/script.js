// ---------------- Crop Prediction ----------------
document.getElementById("cropForm").addEventListener("submit", async function (e) {
  e.preventDefault();

  const data = {
    N: parseFloat(document.getElementById("N").value),
    P: parseFloat(document.getElementById("P").value),
    K: parseFloat(document.getElementById("K").value),
    temperature: parseFloat(document.getElementById("temperature").value),
    humidity: parseFloat(document.getElementById("humidity").value),
    ph: parseFloat(document.getElementById("ph").value),
    rainfall: parseFloat(document.getElementById("rainfall").value),
  };

  try {
    const response = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(data),
    });

    const result = await response.json();
    const resultDiv = document.getElementById("result");

    if (result.error) {
      resultDiv.innerHTML = `<p style="color:red;">❌ Error: ${result.error}</p>`;
    } else {
      resultDiv.innerHTML = `
        <h3>🌾 Recommended Crop: ${result.crop.toUpperCase()}</h3>
        <p>${result.info}</p>
      `;
    }

    resultDiv.classList.remove("hidden");
  } catch (err) {
    console.error(err);
    document.getElementById("result").innerHTML = `<p style="color:red;">⚠️ Something went wrong.</p>`;
  }
});

// ---------------- Tomato Disease Detection ----------------
document.getElementById("diseaseForm").addEventListener("submit", async function (e) {
  e.preventDefault();

  const file = document.getElementById("tomatoImage").files[0];
  const formData = new FormData();
  formData.append("file", file);

  try {
    const response = await fetch("/detect_disease", {
      method: "POST",
      body: formData,
    });

    const result = await response.json();
    const resultDiv = document.getElementById("diseaseResult");

    if (result.error) {
      resultDiv.innerHTML = `<p style="color:red;">❌ ${result.error}</p>`;
    } else {
      resultDiv.innerHTML = `
        <h3>🩺 Disease Detected: ${result.disease}</h3>
        <p><strong>Confidence:</strong> ${result.confidence}</p>
        <p><strong>Suggestion:</strong> ${result.suggestion}</p>
      `;
    }

    resultDiv.classList.remove("hidden");
  } catch (err) {
    console.error(err);
    document.getElementById("diseaseResult").innerHTML = `<p style="color:red;">⚠️ Error detecting disease.</p>`;
  }
});
