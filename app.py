"""Flask web app + JSON API for the spam classifier.

Run:  python app.py        then open http://127.0.0.1:5000
API:  POST /api/predict   {"text": "You won a free prize"}
"""
import os

from flask import Flask, jsonify, render_template, request

from spamshield.model import load_model, predict_message

MAX_LEN = 2000


def create_app(model_path=None):
    app = Flask(__name__)
    path = model_path or os.environ.get("MODEL_PATH", "model/spam_model.joblib")
    app.config["MODEL"] = load_model(path) if os.path.exists(path) else None

    @app.get("/health")
    def health():
        return jsonify(status="ok", model_loaded=app.config["MODEL"] is not None)

    @app.route("/", methods=["GET", "POST"])
    def index():
        result, text, error = None, "", None
        if request.method == "POST":
            text = request.form.get("text", "").strip()
            if not text:
                error = "Please enter a message."
            elif app.config["MODEL"] is None:
                error = "Model not trained yet. Run: python train.py"
            else:
                result = predict_message(app.config["MODEL"], text[:MAX_LEN])
        return render_template("index.html", result=result, text=text, error=error)

    @app.post("/api/predict")
    def api_predict():
        payload = request.get_json(silent=True) or {}
        text = str(payload.get("text", "")).strip()
        if not text:
            return jsonify(error="Field 'text' is required"), 400
        if app.config["MODEL"] is None:
            return jsonify(error="Model not trained. Run train.py first"), 503
        return jsonify(predict_message(app.config["MODEL"], text[:MAX_LEN]))

    return app


if __name__ == "__main__":
    create_app().run(debug=False)
