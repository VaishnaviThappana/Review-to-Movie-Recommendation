const API_URL = "http://127.0.0.1:8000/recommend";

const reviewInput = document.getElementById("reviewInput");
const recommendBtn = document.getElementById("recommendBtn");
const statusEl = document.getElementById("status");
const resultsEl = document.getElementById("results");

function renderResults(items) {
  resultsEl.innerHTML = "";

  if (!items.length) {
    resultsEl.innerHTML = "<p>No recommendations found.</p>";
    return;
  }

  for (const item of items) {
    const card = document.createElement("article");
    card.className = "card";
    card.innerHTML = `
      <h3>${item.title}</h3>
      <div class="score">Similarity Score: ${item.score}</div>
      <p>${item.explanation}</p>
    `;
    resultsEl.appendChild(card);
  }
}

async function fetchRecommendations() {
  const review = reviewInput.value.trim();

  if (review.length < 5) {
    statusEl.textContent = "Please enter a longer review (at least 5 characters).";
    return;
  }

  recommendBtn.disabled = true;
  statusEl.textContent = "Fetching recommendations...";
  resultsEl.innerHTML = "";

  try {
    const response = await fetch(API_URL, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ review }),
    });

    const payload = await response.json();

    if (!response.ok) {
      throw new Error(payload.detail || "Failed to get recommendations");
    }

    statusEl.textContent = "Top 5 recommendations";
    renderResults(payload.recommendations || []);
  } catch (error) {
    statusEl.textContent = `Error: ${error.message}`;
  } finally {
    recommendBtn.disabled = false;
  }
}

recommendBtn.addEventListener("click", fetchRecommendations);
