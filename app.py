from flask import Flask, render_template, request, jsonify, redirect, url_for
import subprocess
import os
from lock_engine import FaceLockEngine

app = Flask(__name__)

engine = FaceLockEngine()

# -----------------------
# HOME PAGE
# -----------------------
@app.route("/")
def home():
    return render_template("index.html", success_message=None, error_message=None)

# -----------------------
# TOGGLE AUTO-LOCK
# -----------------------
@app.route('/toggle_recognition', methods=['POST'])
def toggle_recognition():
    action = request.json.get('action')

    if action == "start":
        result = engine.start()
        if result:
            return jsonify({"success_message": "Auto Lock Enabled"})
        return jsonify({"error_message": "Trainer model missing. Train first!"})

    if action == "stop":
        engine.stop()
        return jsonify({"success_message": "Auto Lock Disabled"})

    return jsonify({"error_message": "Invalid action"})


# -----------------------
# CREATE DATASET (runs script)
# -----------------------
@app.route("/prompt_security", methods=["GET", "POST"])
def prompt_security():
    if request.method == "POST":
        pin = request.form.get("pin")
        if pin != "1234":
            return render_template("security_prompt.html",
                                   error_message="Incorrect PIN")

        # Execute dataset script
        subprocess.run(["python", "create_face_datasets.py"])
        return redirect(url_for("home"))

    return render_template("security_prompt.html")


# -----------------------
# TRAIN MODEL
# -----------------------
@app.route("/train_model")
def train_model():
    subprocess.run(["python", "training_model.py"])
    return render_template("index.html", success_message="Model Trained Successfully!")


# -----------------------
# RUN SERVER
# -----------------------
if __name__ == "__main__":
    app.run(debug=True)
