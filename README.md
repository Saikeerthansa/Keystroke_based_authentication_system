# Keystroke Dynamics Authentication System

## Project Overview
This project is a complete, end-to-end keystroke-based authentication system with an innovative stress/emotion detection feature. It uses machine learning to identify users based on their typing patterns and can detect if a user is stressed while typing. The system is built with a Python/Flask backend and a modern HTML/JS frontend, and supports four different ML models for authentication.

---

## 1. Dataset
- **Source:** Killourhy & Maxion DSL-StrongPasswordData.csv ([link](https://www.cs.cmu.edu/~keystroke/))
- **Description:** Contains keystroke timing data (dwell and flight times) for 51 users typing the password `.tie5Roanl` 400 times each.
- **Columns:**
  - `subject`: User ID (e.g., s002, s003, ...)
  - 32 timing features: Dwell and flight times for each key event

---

## 2. Preprocessing & Feature Engineering
- **Steps:**
  - Load CSV, drop unnecessary columns.
  - Use the first column as the target label (user ID).
  - Pad/cut all feature vectors to 32 features (to match model input).
- **Feature Engineering:**
  - Statistical summaries: mean, std, min, max, sum, median, range
  - Ratios: first/last, max/min, mean/std
  - Interaction features: e.g., product of first two columns
- **Balancing:**
  - SMOTE is used to balance class distribution.
- **Normalization:**
  - StandardScaler is applied to all features.

---

## 3. Model Training & Evaluation
- **Models Used:**
  - Random Forest (RF)
  - K-Nearest Neighbors (KNN)
  - Support Vector Machine (SVM)
  - LightGBM (LGBM)
- **Metrics:**
  - Accuracy, Precision, Recall, F1 Score, Confusion Matrix
- **Typical Results:**
  - **Random Forest:** Accuracy ≈ 93%
  - **KNN:** Accuracy ≈ 85%
  - **SVM:** Accuracy ≈ 85%
  - **LightGBM:** Accuracy ≈ 94%
  - (See terminal output for exact metrics and confusion matrices)
- **Outputs:**
  - Each model script prints metrics and plots a confusion matrix.
  - Models are saved as `.joblib` files for backend use.

---

## 4. Innovative Component: Stress/Emotion Detection
- **Concept:**
  - Typing variability (standard deviation of dwell/flight times) is used as a proxy for user stress or emotional state.
- **Implementation:**
  - For each model, a separate stress detection classifier is trained using the same features, with the top 20% most variable samples labeled as 'stressed'.
  - Models: RF, KNN, SVM, LGBM (see respective scripts for details)
- **Result:**
  - Each model prints stress detection accuracy (typically ≈ 100%) and saves a stress model file (e.g., `stress_detect_model_rf.joblib`).

---

## 5. Project Structure & Outputs
- **Saved Models:**
  - `rf_classifier.joblib`, `knn_classifier.joblib`, `svm_classifier.joblib`, `lgbm_classifier.joblib`
  - `stress_detect_model_rf.joblib`, `stress_detect_model_knn.joblib`, `stress_detect_model_svm.joblib`, `stress_detect_model_lgbm.joblib`
- **Frontend:**
  - `frontend/index.html`: Modern UI for capturing keystrokes, selecting model, and authenticating.
- **Backend:**
  - `app.py`: Flask server, loads all models, exposes `/authenticate` endpoint, serves frontend.
- **Utilities:**
  - `utils.py`: Feature extraction and padding/cutting logic.
- **Scripts:**
  - `RF.py`, `knn.py`, `SVM.py`, `LGBM.py`: Train and save models, print metrics.

---

## 6. How to Run the Project (Step-by-Step)

### 1. Install Dependencies
```bash
pip install pandas scikit-learn imbalanced-learn lightgbm joblib matplotlib seaborn flask
```

### 2. Prepare the Dataset
- Download `DSL-StrongPasswordData.csv` from the [official site](https://www.cs.cmu.edu/~keystroke/) and place it in the project directory.

### 3. Train All Models
Run each script to train and save the models:
```bash
python RF.py
python knn.py
python SVM.py
python LGBM.py
```
Each script will print accuracy, precision, recall, F1, confusion matrix, and stress detection accuracy. Model files will be saved in the project directory.

### 4. Start the Backend Server
```bash
python app.py
```
This will start the Flask server at `http://127.0.0.1:5000`.

### 5. Use the Frontend
- Open your browser and go to `http://127.0.0.1:5000`.
- Type the password `.tie5Roanl` (case-sensitive) at a natural pace.
- Select a model (RF, KNN, SVM, LGBM) and click "Authenticate".
- The system will display:
  - **Predicted User** (user ID)
  - **Consistency Score** (how steady your typing is)
  - **Stress Detection** (if stress is detected, extra auth is required)
  - **Badges** (gamified feedback)

---

## 7. Example Output
```
Predicted User: s030
Consistency Score: 0.812
Great consistency!
Badges: Consistent Typer, Stress-Free Session
```
If stress is detected:
```
Predicted User: s030
Consistency Score: 0.000
Stress Detected! Extra authentication required.
Try to keep your typing rhythm steady. We detected possible stress. Please verify with OTP.
Badges: Consistent Typer
```

---

## 8. Troubleshooting & FAQ

**Q: Why does the system always predict the same user?**
A: This usually happens if the frontend is not capturing real keystroke timings (e.g., if you paste the password or your browser blocks JS). Always type the password manually.

**Q: Why is the consistency score always 0?**
A: This means all timing intervals are zero. Make sure you are typing, not pasting, and that your browser supports the required JS APIs.

**Q: How do I add new models or features?**
A: Add your model training code in a new script, save the model as a `.joblib` file, and update `app.py` and the frontend dropdown accordingly.

**Q: How do I interpret the badges?**
A: Badges are awarded for consistent typing and stress-free sessions. They are for user feedback and gamification.

**Q: Can I use a different password?**
A: The system is designed for `.tie5Roanl` as per the dataset. To use a different password, you must retrain all models with new data.

---

## 9. References
- Killourhy, K. S., & Maxion, R. A. (2009). Comparing Anomaly-Detection Algorithms for Keystroke Dynamics. DSN 2009.
- [Dataset link](https://www.cs.cmu.edu/~keystroke/)

---

## 10. Further Improvements
- Explore deeper feature engineering, ensemble stacking, or collecting more diverse typing data.
- Add user registration and real-time learning.
- Integrate with real authentication systems for production use.
