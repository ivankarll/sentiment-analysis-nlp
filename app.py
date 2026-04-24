from flask import Flask, render_template, request
import pickle
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences

app = Flask(__name__)

# Load model
model = tf.keras.models.load_model("sentiment_model.h5")

# Load tokenizer
tokenizer = pickle.load(
    open("tokenizer.pkl", "rb")
)

MAX_LENGTH = 200


def predict_sentiment(text):

    sequence = tokenizer.texts_to_sequences([text])

    padded = pad_sequences(
        sequence,
        maxlen=MAX_LENGTH
    )

    prediction = model.predict(padded)[0][0]

    if prediction > 0.5:
        return "Positive 😊"
    else:
        return "Negative 😞"


@app.route("/", methods=["GET", "POST"])
def index():

    result = None

    if request.method == "POST":

        text = request.form["text"]

        result = predict_sentiment(text)

    return render_template(
        "index.html",
        result=result
    )


if __name__ == "__main__":
    app.run(debug=True)