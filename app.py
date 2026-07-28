from flask import Flask, render_template, request
import pickle
import re

app = Flask(__name__)


# ----------------------------
# Load Saved Files
# ----------------------------

with open("best_model.pkl", "rb") as file:
    model = pickle.load(file)

with open("vectorizer.pkl", "rb") as file:
    vectorizer = pickle.load(file)

with open("model_name.pkl", "rb") as file:
    model_name = pickle.load(file)


# ----------------------------
# Text Preprocessing
# ----------------------------

def preprocess_text(text):

    text = re.sub(r'<.*?>', '', text)

    text = re.sub(r'[^a-zA-Z\s]', '', text)

    text = text.lower()

    return text


# ----------------------------
# Home Page
# ----------------------------

@app.route("/")
def home():

    return render_template("index.html")


# ----------------------------
# Prediction
# ----------------------------

@app.route("/predict", methods=["POST"])
def predict():

    review = request.form["review"]

    clean_review = preprocess_text(review)

    review_vector = vectorizer.transform([clean_review])

    prediction = model.predict(review_vector)[0]

    return render_template(
        "index.html",
        review=review,
        prediction=prediction,
        model_name=model_name
    )


# ----------------------------
# Run Flask
# ----------------------------

if __name__ == "__main__":
    app.run(debug=True)