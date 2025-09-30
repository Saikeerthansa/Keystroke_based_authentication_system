from flask import Flask, request, jsonify, send_from_directory

import joblib
import numpy as np
from utils import extract_features_from_timings

import os
app = Flask(__name__)

# Load all models
model_files = {
    'rf': ('rf_classifier.joblib', 'stress_detect_model_rf.joblib'),
    'knn': ('knn_classifier.joblib', 'stress_detect_model_knn.joblib'),
    'svm': ('svm_classifier.joblib', 'stress_detect_model_svm.joblib'),
    'lgbm': ('lgbm_classifier.joblib', 'stress_detect_model_lgbm.joblib'),
}
models = {}
stress_models = {}
for key, (auth_path, stress_path) in model_files.items():
    try:
        models[key] = joblib.load(auth_path)
    except Exception:
        models[key] = None
    try:
        stress_models[key] = joblib.load(stress_path)
    except Exception:
        stress_models[key] = None

# Gamification state (in-memory for demo)
user_badges = {}

# Helper: calculate typing consistency
def typing_consistency(features, norm_factor=100):
    # Normalize std to a 0-1 score (1=consistent, 0=inconsistent)
    std = float(np.std(features))
    score = max(0, 1 - (std / norm_factor))
    return score

# Helper: assign badges
def assign_badges(user, consistency, stress):
    badges = []
    if consistency < 0.1:
        badges.append('Consistent Typer')
    if not stress:
        badges.append('Stress-Free Session')
    if user not in user_badges:
        user_badges[user] = set()
    user_badges[user].update(badges)
    return list(user_badges[user])

@app.route('/authenticate', methods=['POST'])
def authenticate():
    data = request.json
    model_key = data.get('model', 'lgbm')  # default to RF if not specified
    # Debug: print received features and model
    print(f"[DEBUG] Received features: {data['features']}")
    # Use utility to pad/cut timings to correct feature length
    features = extract_features_from_timings(data['features'])
    print(f"[DEBUG] Features after extract_features_from_timings: {features}")
    features_np = np.array(features).reshape(1, -1)
    print(f"[DEBUG] Model key: {model_key}")
    auth_model = models.get(model_key)
    stress_model = stress_models.get(model_key)
    if auth_model is None or stress_model is None:
        return jsonify({'error': f'Model {model_key} not available.'}), 400
    user_pred = auth_model.predict(features_np)[0]
    consistency = typing_consistency(features_np, norm_factor=100)
    stress_pred = stress_model.predict(features_np)[0]
    badges = assign_badges(user_pred, consistency, stress_pred)
    if consistency > 0.7:
        feedback_msg = 'Great consistency!'
    elif consistency > 0.4:
        feedback_msg = 'Good, but you can improve your typing rhythm.'
    else:
        feedback_msg = 'Try to keep your typing rhythm steady.'
    feedback = {
        'user_pred': user_pred,
        'consistency_score': round(consistency, 3),  # 0 to 1
        'stress_detected': bool(stress_pred),
        'badges': badges,
        'feedback': feedback_msg,
        'model_used': model_key
    }
    # If stress detected, require extra auth
    if stress_pred:
        feedback['extra_auth_required'] = True
        feedback['feedback'] += ' We detected possible stress. Please verify with OTP.'
    return jsonify(feedback)


# Serve the frontend
@app.route('/')
def serve_index():
    return send_from_directory(os.path.join(app.root_path, 'frontend'), 'index.html')

@app.route('/<path:path>')
def serve_static(path):
    return send_from_directory(os.path.join(app.root_path, 'frontend'), path)

if __name__ == '__main__':
    app.run(debug=True)
