from flask import Flask, render_template, request
import pickle

# Create Flask app
app = Flask(__name__)

# Load trained model
with open("Sentiment.pkl", "rb") as file:
    model = pickle.load(file)

# Home page
@app.route("/")
def home():
    return render_template("index.html")

# Prediction page
@app.route("/predict", methods=["POST"])
def predict():
    user_input = request.form["text"]

    # Predict using model
    prediction = model.predict([user_input])

    return render_template(
        "index.html",
        prediction_text=f"Prediction: {prediction[0]}"
    )

# Run the app
if __name__ == "__main__":
    app.run(debug=True)