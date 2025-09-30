import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import time
import joblib

# Load your dataset
file_path = 'DSL-StrongPasswordData.csv'
df = pd.read_csv(file_path)

# Drop the last column
df = df.iloc[:, :-1]

# Assuming the first column is the target variable
X = df.iloc[:, 1:]  # Features
y = df.iloc[:, 0]   # Target

# Apply SMOTE to the dataset
smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X, y)

# Normalize the dataset
scaler = StandardScaler()
X_normalized = scaler.fit_transform(X_resampled)

# Split the normalized data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X_normalized, y_resampled, test_size=0.2, random_state=42)

# Create Random Forest classifier
rf_classifier = RandomForestClassifier(random_state=42)

# Train the classifier and track the training time
start_train_time = time.time()
rf_classifier.fit(X_train, y_train)
end_train_time = time.time()

# Make predictions on the test set and track the testing time
start_test_time = time.time()
y_pred = rf_classifier.predict(X_test)
end_test_time = time.time()

# Calculate evaluation metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average='weighted')
recall = recall_score(y_test, y_pred, average='weighted')
f1 = f1_score(y_test, y_pred, average='weighted')

# Display evaluation metrics
print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)

# Display confusion matrix
conf_matrix = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:\n", conf_matrix)

# Plot confusion matrix
plt.figure(figsize=(8, 6))
sns.heatmap(conf_matrix, annot=True, fmt="d", cmap="Blues", cbar=False)
plt.title("Confusion Matrix for RF ")
plt.xlabel("Predicted labels")
plt.ylabel("True labels")
plt.show()

# Display training and testing time
print("Training Time:", end_train_time - start_train_time, "seconds")
print("Testing Time:", end_test_time - start_test_time, "seconds")

# Save the main classifier
joblib.dump(rf_classifier, 'rf_classifier.joblib')

# --- Stress/Emotion Detection Model (Innovative) ---
# Use typing variability (std of dwell/flight times) as a proxy for stress
variability = X.std(axis=1)
stress_threshold = variability.quantile(0.8)
stress_labels = (variability > stress_threshold).astype(int)  # 1=stressed, 0=normal

X_train_s, X_test_s, y_train_s, y_test_s = train_test_split(X, stress_labels, test_size=0.2, random_state=42)
stress_clf = RandomForestClassifier(random_state=42)
stress_clf.fit(X_train_s, y_train_s)
stress_pred = stress_clf.predict(X_test_s)
print('\n--- Stress Detection Model (RF) ---')
print('Stress Detection Accuracy:', accuracy_score(y_test_s, stress_pred))

joblib.dump(stress_clf, 'stress_detect_model_rf.joblib')
