// Grab references to HTML elements
const pad = document.getElementById("pad");
const ctx = pad.getContext("2d");

const tiny = document.getElementById("tiny");
const tinyCtx = tiny.getContext("2d", { willReadFrequently: true });

const headline = document.getElementById("headline");
const bars = document.getElementById("bars");
const undoBtn = document.getElementById("undo");
const clearBtn = document.getElementById("clear");
const skipBtn = document.getElementById("skip");

// Mode & Challenge UI elements
const freeDrawBtn = document.getElementById("free-draw-btn");
const challengeBtn = document.getElementById("challenge-btn");
const challengeHud = document.getElementById("challenge-hud");
const roundLabel = document.getElementById("round-label");
const scoreLabel = document.getElementById("score-label");
const targetWordEl = document.getElementById("target-word");
const timerFill = document.getElementById("timer-fill");

const padWrapper = document.getElementById("pad-wrapper");
const controlsEl = document.getElementById("controls");
const resultsPanel = document.getElementById("results-panel");
const summaryPanel = document.getElementById("summary-panel");
const finalScoreEl = document.getElementById("final-score");
const galleryEl = document.getElementById("gallery");
const playAgainBtn = document.getElementById("play-again-btn");

// Drawing state
let strokes = [];
let currentStroke = null;
let isDrawing = false;

// Model state
let model = null;
let labels = [];
let lastGuessTime = 0;

// Challenge state
const TOTAL_ROUNDS = 5;
const ROUND_SECONDS = 20;
const MIN_LINE_LENGTH = 800;
const REQUIRED_STREAK = 3;
const MIN_CONFIDENCE = 0.60;

let gameMode = "free"; // "free" | "challenge"
let challengeRound = 0;
let challengeScore = 0;
let challengeWords = [];
let targetWord = "";
let matchStreak = 0;
let roundActive = false;
let roundStartTime = 0;
let timerInterval = null;
let roundResults = [];

// 1. Load the TensorFlow.js model and class labels
async function loadAI() {
  try {
    headline.textContent = "Loading AI model...";

    const [loadedModel, labelsResponse] = await Promise.all([
      tf.loadLayersModel("model/model.json"),
      fetch("model/labels.json")
    ]);

    if (!labelsResponse.ok) {
      throw new Error(`Could not load labels.json (status ${labelsResponse.status})`);
    }

    model = loadedModel;
    labels = await labelsResponse.json();

    tf.tidy(() => {
      const dummy = tf.zeros([1, 28, 28, 1]);
      model.predict(dummy);
    });

    headline.textContent = "Draw anything";
  } catch (error) {
    console.error("Model loading error:", error);
    headline.textContent = "Error: Could not load AI model.";
  }
}

// Configure main pad brush style
function setupBrush() {
  ctx.strokeStyle = "#2B1416";
  ctx.lineWidth = 14;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
}

// Convert screen pointer coordinates to 0..800 canvas coordinates
function getCanvasPoint(event) {
  const rect = pad.getBoundingClientRect();
  const scaleX = pad.width / rect.width;
  const scaleY = pad.height / rect.height;

  const x = (event.clientX - rect.left) * scaleX;
  const y = (event.clientY - rect.top) * scaleY;

  return [x, y];
}

// Count total points across all strokes
function getTotalPoints() {
  let count = 0;
  for (const stroke of strokes) {
    count += stroke.length;
  }
  return count;
}

// Calculate total drawn length in canvas units (0..800 space)
function getTotalLineLength() {
  let total = 0;
  for (const stroke of strokes) {
    for (let i = 1; i < stroke.length; i++) {
      const dx = stroke[i][0] - stroke[i - 1][0];
      const dy = stroke[i][1] - stroke[i - 1][1];
      total += Math.hypot(dx, dy);
    }
  }
  return total;
}

// Reset UI and 28x28 canvas when drawing is empty or too short
function resetPredictionUI() {
  matchStreak = 0;
  headline.classList.remove("win-flash");

  if (model) {
    headline.textContent = gameMode === "challenge" ? `Draw: ${targetWord}` : "Draw anything";
  }
  bars.innerHTML = "";

  tinyCtx.setTransform(1, 0, 0, 1, 0, 0);
  tinyCtx.fillStyle = "#000000";
  tinyCtx.fillRect(0, 0, 28, 28);
}

// Clear the main pad and redraw every saved stroke
function redrawAll() {
  ctx.clearRect(0, 0, pad.width, pad.height);
  setupBrush();

  for (const stroke of strokes) {
    if (stroke.length === 0) continue;

    ctx.beginPath();
    ctx.moveTo(stroke[0][0], stroke[0][1]);

    if (stroke.length === 1) {
      ctx.lineTo(stroke[0][0], stroke[0][1]);
    } else {
      for (let i = 1; i < stroke.length; i++) {
        ctx.lineTo(stroke[i][0], stroke[i][1]);
      }
    }

    ctx.stroke();
  }
}

// 2. Prepare the drawing on the 28x28 canvas exactly like the training data
function makeTinyPicture() {
  // Find bounding box (left, top, right, bottom) of all points
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;

  for (const stroke of strokes) {
    for (const [x, y] of stroke) {
      if (x < minX) minX = x;
      if (y < minY) minY = y;
      if (x > maxX) maxX = x;
      if (y > maxY) maxY = y;
    }
  }

  const width = maxX - minX;
  const height = maxY - minY;
  const maxDim = Math.max(width, height);

  // Prevent division by zero if all points are in the exact same spot
  const scale = maxDim > 0 ? 255 / maxDim : 1;

  // Center the scaled drawing inside a 304 x 304 box
  const scaledWidth = width * scale;
  const scaledHeight = height * scale;
  const offsetX = (304 - scaledWidth) / 2;
  const offsetY = (304 - scaledHeight) / 2;

  // Reset transform, fill "tiny" with solid black
  tinyCtx.setTransform(1, 0, 0, 1, 0, 0);
  tinyCtx.fillStyle = "#000000";
  tinyCtx.fillRect(0, 0, 28, 28);

  // Scale 304x304 coordinate space down to 28x28
  tinyCtx.setTransform(28 / 304, 0, 0, 28 / 304, 0, 0);

  // Draw all lines in white with lineWidth 16 and round caps/joins
  tinyCtx.strokeStyle = "#FFFFFF";
  tinyCtx.lineWidth = 16;
  tinyCtx.lineCap = "round";
  tinyCtx.lineJoin = "round";

  for (const stroke of strokes) {
    if (stroke.length === 0) continue;

    tinyCtx.beginPath();
    const startX = (stroke[0][0] - minX) * scale + offsetX;
    const startY = (stroke[0][1] - minY) * scale + offsetY;
    tinyCtx.moveTo(startX, startY);

    if (stroke.length === 1) {
      tinyCtx.lineTo(startX, startY);
    } else {
      for (let i = 1; i < stroke.length; i++) {
        const px = (stroke[i][0] - minX) * scale + offsetX;
        const py = (stroke[i][1] - minY) * scale + offsetY;
        tinyCtx.lineTo(px, py);
      }
    }

    tinyCtx.stroke();
  }

  // Read RGBA pixels from the 28x28 canvas
  const imageData = tinyCtx.getImageData(0, 0, 28, 28).data;
  const inputBuffer = new Float32Array(784);

  // Keep only the Red channel (every 4th byte) and normalize to 0..1
  for (let i = 0; i < 784; i++) {
    inputBuffer[i] = imageData[i * 4] / 255;
  }

  return inputBuffer;
}

// 3. Run the neural network and display top 3 results
function guess() {
  if (!model || labels.length === 0) return;
  if (gameMode === "challenge" && !roundActive) return;

  if (getTotalPoints() < 5) {
    resetPredictionUI();
    return;
  }

  const pixels = makeTinyPicture();

  const scores = tf.tidy(() => {
    const inputTensor = tf.tensor4d(pixels, [1, 28, 28, 1]);
    const prediction = model.predict(inputTensor);
    return prediction.dataSync();
  });

  const results = [];
  for (let i = 0; i < scores.length; i++) {
    results.push({
      name: labels[i] || `Class ${i}`,
      score: scores[i]
    });
  }
  results.sort((a, b) => b.score - a.score);

  const top1 = results[0];
  headline.textContent = `${top1.name} (${(top1.score * 100).toFixed(0)}%)`;

  const top3 = results.slice(0, 3);
  bars.innerHTML = "";

  for (const item of top3) {
    const li = document.createElement("li");
    const pct = (item.score * 100).toFixed(1);
    li.textContent = `${item.name} — ${pct}%`;
    bars.appendChild(li);
  }

  // Challenge Mode Win Evaluation
  if (gameMode === "challenge" && roundActive) {
    const isTargetTop = top1.name.toLowerCase() === targetWord.toLowerCase();
    const isConfident = top1.score >= MIN_CONFIDENCE;
    const isLongEnough = getTotalLineLength() >= MIN_LINE_LENGTH;

    if (isTargetTop && isConfident && isLongEnough) {
      matchStreak += 1;
      if (matchStreak >= REQUIRED_STREAK) {
        finishRound(true);
      }
    } else {
      matchStreak = 0;
    }
  }
}

// Throttled wrapper so guess() runs at most once every 90ms while drawing
function maybeGuess() {
  const now = performance.now();
  if (now - lastGuessTime >= 90) {
    lastGuessTime = now;
    guess();
  }
}

// --- CHALLENGE MODE LOGIC ---

function pickChallengeWords(count) {
  const pool = [...labels];
  for (let i = pool.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [pool[i], pool[j]] = [pool[j], pool[i]];
  }
  return pool.slice(0, Math.min(count, pool.length));
}

function captureDrawingThumbnail() {
  const thumbCanvas = document.createElement("canvas");
  thumbCanvas.width = 200;
  thumbCanvas.height = 200;
  const tCtx = thumbCanvas.getContext("2d");

  tCtx.fillStyle = "#FFFFFF";
  tCtx.fillRect(0, 0, 200, 200);
  tCtx.drawImage(pad, 0, 0, 200, 200);

  return thumbCanvas.toDataURL("image/png");
}

function startChallenge() {
  if (!model || labels.length === 0) {
    headline.textContent = "Wait for AI model to load first!";
    return;
  }

  gameMode = "challenge";
  freeDrawBtn.classList.remove("active");
  challengeBtn.classList.add("active");

  challengeHud.classList.remove("hidden");
  skipBtn.classList.remove("hidden");
  summaryPanel.classList.add("hidden");
  padWrapper.classList.remove("hidden");
  controlsEl.classList.remove("hidden");
  resultsPanel.classList.remove("hidden");

  challengeRound = 0;
  challengeScore = 0;
  roundResults = [];
  challengeWords = pickChallengeWords(TOTAL_ROUNDS);

  startNextRound();
}

function startNextRound() {
  clearInterval(timerInterval);

  if (challengeRound >= TOTAL_ROUNDS) {
    showChallengeSummary();
    return;
  }

  targetWord = challengeWords[challengeRound];
  challengeRound += 1;
  matchStreak = 0;
  roundActive = true;

  // Clear pad for the new round
  strokes = [];
  currentStroke = null;
  isDrawing = false;
  redrawAll();
  resetPredictionUI();

  // Update HUD
  roundLabel.textContent = `Round ${challengeRound} / ${TOTAL_ROUNDS}`;
  scoreLabel.textContent = `Score: ${challengeScore}`;
  targetWordEl.textContent = targetWord;
  headline.textContent = `Draw: ${targetWord}`;

  // Start 20-second countdown bar
  timerFill.style.width = "100%";
  timerFill.classList.remove("low-time");
  roundStartTime = performance.now();

  timerInterval = setInterval(() => {
    if (!roundActive) return;

    const elapsed = (performance.now() - roundStartTime) / 1000;
    const remaining = Math.max(0, ROUND_SECONDS - elapsed);
    const pct = (remaining / ROUND_SECONDS) * 100;

    timerFill.style.width = `${pct}%`;
    if (remaining <= 5) {
      timerFill.classList.add("low-time");
    }

    if (remaining <= 0) {
      finishRound(false);
    }
  }, 50);
}

function finishRound(won) {
  if (!roundActive) return;
  roundActive = false;
  isDrawing = false;
  currentStroke = null;
  clearInterval(timerInterval);

  if (won) {
    challengeScore += 1;
    scoreLabel.textContent = `Score: ${challengeScore}`;
    headline.classList.add("win-flash");
    headline.textContent = `Yes! It's ${targetWord}!`;
  } else {
    headline.textContent = `Time's up! (${targetWord})`;
  }

  roundResults.push({
    word: targetWord,
    won: won,
    imageUrl: captureDrawingThumbnail()
  });

  setTimeout(() => {
    if (gameMode === "challenge") {
      startNextRound();
    }
  }, 1300);
}

function showChallengeSummary() {
  roundActive = false;
  clearInterval(timerInterval);

  challengeHud.classList.add("hidden");
  padWrapper.classList.add("hidden");
  controlsEl.classList.add("hidden");
  resultsPanel.classList.add("hidden");
  summaryPanel.classList.remove("hidden");

  headline.classList.remove("win-flash");
  headline.textContent = `Final Score: ${challengeScore} / ${TOTAL_ROUNDS}`;
  finalScoreEl.textContent = `You drew ${challengeScore} out of ${TOTAL_ROUNDS} words!`;

  galleryEl.innerHTML = "";
  for (const item of roundResults) {
    const card = document.createElement("div");
    card.className = "gallery-card";

    const img = document.createElement("img");
    img.src = item.imageUrl;
    img.alt = item.word;

    const wordEl = document.createElement("div");
    wordEl.className = "word";
    wordEl.textContent = item.word;

    const statusEl = document.createElement("span");
    statusEl.className = `status ${item.won ? "won" : "missed"}`;
    statusEl.textContent = item.won ? "Guessed!" : "Missed";

    card.appendChild(img);
    card.appendChild(wordEl);
    card.appendChild(statusEl);
    galleryEl.appendChild(card);
  }
}

function switchToFreeDraw() {
  gameMode = "free";
  roundActive = false;
  clearInterval(timerInterval);

  freeDrawBtn.classList.add("active");
  challengeBtn.classList.remove("active");

  challengeHud.classList.add("hidden");
  skipBtn.classList.add("hidden");
  summaryPanel.classList.add("hidden");
  padWrapper.classList.remove("hidden");
  controlsEl.classList.remove("hidden");
  resultsPanel.classList.remove("hidden");

  strokes = [];
  currentStroke = null;
  isDrawing = false;
  redrawAll();
  resetPredictionUI();
}

// --- EVENT LISTENERS ---

freeDrawBtn.addEventListener("click", switchToFreeDraw);
challengeBtn.addEventListener("click", startChallenge);
playAgainBtn.addEventListener("click", startChallenge);

skipBtn.addEventListener("click", () => {
  if (gameMode === "challenge" && roundActive) {
    finishRound(false);
  }
});

// Pointer Down: Start a new stroke
pad.addEventListener("pointerdown", (event) => {
  if (event.button !== 0 && event.pointerType === "mouse") return;
  if (gameMode === "challenge" && !roundActive) return;

  pad.setPointerCapture(event.pointerId);
  isDrawing = true;

  const point = getCanvasPoint(event);
  currentStroke = [point];
  strokes.push(currentStroke);

  redrawAll();
  maybeGuess();
});

// Pointer Move: Add points to the active stroke
pad.addEventListener("pointermove", (event) => {
  if (!isDrawing || !currentStroke) return;
  if (gameMode === "challenge" && !roundActive) return;

  const point = getCanvasPoint(event);
  currentStroke.push(point);

  const len = currentStroke.length;
  if (len >= 2) {
    setupBrush();
    ctx.beginPath();
    ctx.moveTo(currentStroke[len - 2][0], currentStroke[len - 2][1]);
    ctx.lineTo(currentStroke[len - 1][0], currentStroke[len - 1][1]);
    ctx.stroke();
  }

  maybeGuess();
});

// Pointer Up / Cancel: Finish stroke and run one final accurate guess
function stopDrawing(event) {
  if (!isDrawing) return;
  isDrawing = false;
  currentStroke = null;
  if (pad.hasPointerCapture(event.pointerId)) {
    pad.releasePointerCapture(event.pointerId);
  }
  guess();
}

pad.addEventListener("pointerup", stopDrawing);
pad.addEventListener("pointercancel", stopDrawing);

// Undo button: Remove last stroke, redraw, and update guess
undoBtn.addEventListener("click", () => {
  if (gameMode === "challenge" && !roundActive) return;
  if (strokes.length > 0) {
    strokes.pop();
    matchStreak = 0;
    redrawAll();
    guess();
  }
});

// Clear button: Wipe all strokes, reset UI, and clear canvases
clearBtn.addEventListener("click", () => {
  if (gameMode === "challenge" && !roundActive) return;
  strokes = [];
  currentStroke = null;
  redrawAll();
  resetPredictionUI();
});

// Initialize canvas and load the AI model on startup
setupBrush();
resetPredictionUI();
loadAI();
