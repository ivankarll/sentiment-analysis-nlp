# Sentiment Analysis Web Application

This repository contains a Natural Language Processing (NLP) project designed to classify the sentiment of text inputs via a web interface. It leverages a trained deep learning model and a Flask-based backend.

## Project Overview
The application provides a real-time interface for users to input text and receive an immediate sentiment prediction. The project covers the full lifecycle of a machine learning application: from data preprocessing and model training to deployment.

## Repository Structure
- **app.py**: The Flask server handling backend requests and model inference.
- **sentiment_model.h5**: The trained neural network model used for predictions.
- **tokenizer.pkl**: The preprocessing tool used to convert text into numerical sequences.
- **templates/**: Contains `index.html` for the web interface.
- **static/**: Contains `style.css` for the mint-green themed styling.
- **SENTIMENT_ANALYSIS_LOBATON_1.ipynb**: The Jupyter Notebook documenting the data exploration and training process.

## Getting Started

### Prerequisites
- Python 3.8+
- Flask
- TensorFlow / Keras
- Pandas, NumPy, and Scikit-learn

### Installation
1. **Clone the repository:**
   ```bash
   git clone <repository-url>
   cd <repository-folder>

2. **Install the required packages:**
   ```bash
   pip install flask tensorflow pandas numpy scikit-learn

3. **Run the application:**
   ```bash
   python app.py

---

## Usage
Once the server is running, open your web browser and navigate to http://127.0.0.1:5000. Enter any text into the input field to see the predicted sentiment.

---

## Features
* Neural Network Inference: Real-time sentiment classification.
* Responsive UI: A clean, user-friendly interface designed with CSS.
* Comprehensive Documentation: Full training workflow available in the included Jupyter Notebook.

---

### Quick Reminder
When you create this file in VS Code:
1.  Click **New File** and name it `README.md`.
2.  Paste the text above.
3.  Since you are adding files **individually**, don't forget to run:
    `git add README.md`