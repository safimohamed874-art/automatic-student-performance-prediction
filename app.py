from flask import Flask, render_template, request
import pickle

app = Flask(__name__)
model = pickle.load(open("model.pkl", "rb"))

@app.route("/", methods=["GET","POST"])
def home():
    if request.method == "POST":
        features = [
            float(request.form["attendance"]),
            float(request.form["internal"]),
            float(request.form["assignment"]),
            float(request.form["study_hours"]),
            float(request.form["previous"])
        ]

        prediction = model.predict([features])

        result = "PASS" if prediction[0] == 1 else "FAIL"
        return render_template("index.html", result=result)

    return render_template("index.html")

if __name__ == "__main__":
    app.run(debug=True)
