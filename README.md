# Hula Doodle

Hula Doodle is a static web page where you draw on a canvas and a neural network guesses what you drew. Everything runs directly in your web browser without a backend server or API key.

**Live App:** coming soon

## What It Does
- **Free Draw Mode:** Draw anything on the 800×800 pad using a mouse or touchscreen. The AI shows its top 3 guesses with confidence percentages in real time.
- **Challenge Mode:** Draw 5 random words in 20-second rounds. A round is won when the AI's top guess matches the word with at least 60% confidence 3 times in a row (and the drawing is at least 800 canvas units long).

## How It Works
1. As you draw, your strokes are recorded as `[x, y]` coordinate points.
2. The app finds the outer edges of your drawing, scales it to fit a 304×304 box, and draws it in white on a black 28×28 canvas (`makeTinyPicture()`).
3. TensorFlow.js feeds those 784 grayscale pixel values into a small convolutional neural network (CNN) trained on 20 categories in Google Colab.
4. The model outputs 20 probability scores, and the page displays the top 3 matches.

## Project Files
```text
├── index.html                 # Page structure and TensorFlow.js CDN link
├── style.css                  # Mobile-first layout and colors
├── app.js                     # Drawing pad, image preprocessing, and game logic
└── model/
    ├── model.json             # Neural network layers and architecture
    ├── group1-shard1of1.bin   # Trained model weights
    └── labels.json            # List of the 20 category names
