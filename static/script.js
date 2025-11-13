const form = document.getElementById("predict-form");
const resultBox = document.getElementById("result");
const predictionText = document.getElementById("prediction");
const probabilityText = document.getElementById("probability");
const shapList = document.getElementById("shapList");

form.addEventListener("submit", async (e) => {
    e.preventDefault();
    shapList.innerHTML = "";

    let data = {};
    new FormData(form).forEach((v, k) => data[k] = Number(v));

    const response = await fetch("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json"},
        body: JSON.stringify(data)
    });

    const json = await response.json();

    resultBox.classList.remove("hidden");

    // Prediction Display
    predictionText.innerHTML =
        json.prediction === 1
        ? "<b>Prediction:</b> 🔴 HIGH Risk"
        : "<b>Prediction:</b> 🟢 LOW Risk";

    probabilityText.innerHTML =
        `<b>Probability (disease):</b> ${(json.probability*100).toFixed(2)}%`;

    // SHAP values if available
    if(json.shap){
        json.shap.forEach(f => {
            let li = document.createElement("li");
            li.textContent = `${f.feature}: value=${f.value} → ${f.contribution.toFixed(4)}`;
            shapList.appendChild(li);
        });
    }
});
