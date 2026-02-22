const RECOMMEND_API_URL = "http://127.0.0.1:8000/recommend";
const MOVIES_API_URL = "http://127.0.0.1:8000/movies";

const movieInput = document.getElementById("movieInput");
const movieDropdown = document.getElementById("movieDropdown");
const reviewInput = document.getElementById("reviewInput");
const recommendBtn = document.getElementById("recommendBtn");
const statusEl = document.getElementById("status");
const resultsEl = document.getElementById("results");

let selectedMovie = "";
let debounceTimer = null;

function escapeHtml(value) {
  return value
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function setReviewEnabled(enabled) {
  reviewInput.disabled = !enabled;
  recommendBtn.disabled = !enabled;
  if (!enabled) {
    reviewInput.value = "";
  }
}

function hideDropdown() {
  movieDropdown.classList.add("hidden");
  movieDropdown.innerHTML = "";
}

function renderMovieDropdown(movies) {
  if (!movies.length) {
    hideDropdown();
    return;
  }

  movieDropdown.innerHTML = "";
  for (const title of movies) {
    const item = document.createElement("div");
    item.className = "dropdown-item";
    item.textContent = title;
    item.addEventListener("click", () => {
      selectedMovie = title;
      movieInput.value = title;
      hideDropdown();
      setReviewEnabled(true);
      statusEl.textContent = `Selected: ${title}. Now write your review.`;
      reviewInput.focus();
    });
    movieDropdown.appendChild(item);
  }

  movieDropdown.classList.remove("hidden");
}

async function searchMovies(query) {
  const url = `${MOVIES_API_URL}?q=${encodeURIComponent(query)}&limit=25`;
  const response = await fetch(url);
  const payload = await response.json();
  if (!response.ok) {
    throw new Error(payload.detail || "Movie search failed");
  }
  return payload.movies || [];
}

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
      <h3>${escapeHtml(item.title)}</h3>
      <p class="reason">${escapeHtml(item.explanation)}</p>
    `;
    resultsEl.appendChild(card);
  }
}

async function fetchRecommendations() {
  const review = reviewInput.value.trim();

  if (!selectedMovie) {
    statusEl.textContent = "Please select a recently watched movie first.";
    return;
  }

  if (review.length < 5) {
    statusEl.textContent = "Please enter a longer review (at least 5 characters).";
    return;
  }

  recommendBtn.disabled = true;
  statusEl.textContent = "Fetching recommendations...";
  resultsEl.innerHTML = "";

  try {
    const response = await fetch(RECOMMEND_API_URL, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ review, watched_movie: selectedMovie }),
    });

    const payload = await response.json();

    if (!response.ok) {
      throw new Error(payload.detail || "Failed to get recommendations");
    }

    statusEl.textContent = `Top recommendations based on your review of ${selectedMovie}`;
    renderResults(payload.recommendations || []);
  } catch (error) {
    statusEl.textContent = `Error: ${error.message}`;
  } finally {
    recommendBtn.disabled = false;
  }
}

movieInput.addEventListener("input", () => {
  selectedMovie = "";
  setReviewEnabled(false);
  resultsEl.innerHTML = "";

  const query = movieInput.value.trim();
  if (query.length < 1) {
    hideDropdown();
    statusEl.textContent = "Type a movie title to select what you recently watched.";
    return;
  }

  clearTimeout(debounceTimer);
  debounceTimer = setTimeout(async () => {
    try {
      const movies = await searchMovies(query);
      renderMovieDropdown(movies);
    } catch (error) {
      hideDropdown();
      statusEl.textContent = `Error: ${error.message}`;
    }
  }, 220);
});

document.addEventListener("click", (event) => {
  if (!movieDropdown.contains(event.target) && event.target !== movieInput) {
    hideDropdown();
  }
});

recommendBtn.addEventListener("click", fetchRecommendations);
setReviewEnabled(false);
statusEl.textContent = "Type a movie title to select what you recently watched.";
