import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

from flask import Flask, jsonify, render_template, request
import pickle
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences

app = Flask(__name__)

# Load model
model = tf.keras.models.load_model("sentiment_model.h5")

# Load tokenizer
tokenizer = pickle.load(open("tokenizer.pkl", "rb"))

MAX_LENGTH = 200


def predict_sentiment(text):
    cleaned_text = (text or "").strip()
    if not cleaned_text:
        raise ValueError("Please enter a sentence to analyze.")

    sequence = tokenizer.texts_to_sequences([cleaned_text])
    padded = pad_sequences(sequence, maxlen=MAX_LENGTH)
    prediction = float(model.predict(padded, verbose=0)[0][0])

    if prediction >= 0.5:
        return {
            "label": "Positive",
            "emoji": "😊",
            "tone": "positive",
            "confidence": round(max(prediction, 1 - prediction) * 100),
            "message": "This message carries a positive tone.",
            "score": round(prediction, 4),
        }

    return {
        "label": "Negative",
        "emoji": "😞",
        "tone": "negative",
        "confidence": round(max(prediction, 1 - prediction) * 100),
        "message": "This message carries a negative tone.",
        "score": round(prediction, 4),
    }


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html", result=None)


@app.route("/analyze", methods=["POST"])
def analyze():
    try:
        text = request.form.get("text", "")
        result = predict_sentiment(text)
        return jsonify(result)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


if __name__ == "__main__":
    app.run(debug=True)