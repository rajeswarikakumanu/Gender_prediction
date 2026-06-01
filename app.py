from flask import Flask, render_template, request
import joblib

# Load trained model
model = joblib.load("model.pkl")

# Load vectorizer
vectorizer = joblib.load("vectorizer.pkl")

# Create Flask app
app = Flask(__name__)

# Home page
@app.route("/", methods=["GET", "POST"])
def home():

    prediction = ""

    if request.method == "POST":

        # Get name from form
        name = request.form["name"]

        # Convert into vector
        data = vectorizer.transform([name])

        # Predict gender
        prediction = model.predict(data)[0]

    return render_template("index.html", prediction=prediction)

# Run application
if __name__ == "__main__":
    app.run(debug=True)