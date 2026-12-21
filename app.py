import os
import pickle
import numpy as np
from flask import Flask, render_template, request

app = Flask(__name__)
filename = "file_breast_cancer.pkl"
model = pickle.load(open(filename, "rb"))

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    features = np.array([[
        float(request.form["clump_thickness"]),
        float(request.form["cell_size"]),
        float(request.form["cell_shape"]),
        float(request.form["marginal_adhesion"]),
        float(request.form["epithelial_size"]),
        float(request.form["bare_nuclei"]),
        float(request.form["bland_chromatin"]),
        float(request.form["normal_nucleoli"]),
        float(request.form["mitoses"]),
    ]])

    pred = model.predict(features)[0]
    result = "Malignant (4)" if pred == 1 else "Benign (2)"
    return render_template("index.html", predict=result)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)
