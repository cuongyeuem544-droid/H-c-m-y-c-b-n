import numpy as np
import matplotlib.pyplot as plt
import joblib
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay

# 1. Tạo và chia dữ liệu (75% Train - 25% Test)
X, y = make_classification(
    n_samples=1000, n_features=10, n_informative=6, n_redundant=2, random_state=42
)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# 2. Huấn luyện Baseline Model
baseline_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('model', LogisticRegression(random_state=42))
])
baseline_pipeline.fit(X_train, y_train)
print(f"[Baseline] Accuracy: {accuracy_score(y_test, baseline_pipeline.predict(X_test)):.4f}")

# 3. Tối ưu Random Forest với GridSearchCV
rf_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('model', RandomForestClassifier(random_state=42))
])
param_grid = {
    'model__n_estimators': [50, 100, 200],
    'model__max_depth': [None, 5, 10, 20]
}
grid_search = GridSearchCV(rf_pipeline, param_grid, cv=5, scoring='accuracy', n_jobs=-1)
grid_search.fit(X_train, y_train)

best_model = grid_search.best_estimator_
y_pred_best = best_model.predict(X_test)
print(f"[Best RF] Tham số tối ưu: {grid_search.best_params_}")
print(f"[Best RF] Accuracy: {accuracy_score(y_test, y_pred_best):.4f}\n")
print("Classification Report:\n", classification_report(y_test, y_pred_best))

# 4. Lưu mô hình ra file .pkl
model_filename = "best_rf_model.pkl"
joblib.dump(best_model, model_filename)
print(f"Đã lưu mô hình tại: {model_filename}")

# 5. Nạp lại mô hình và dự đoán thử với 1 mẫu dữ liệu mới
loaded_model = joblib.load(model_filename)
new_sample = np.random.randn(1, 10)  # 1 mẫu gồm 10 đặc trưng
prediction = loaded_model.predict(new_sample)
probability = loaded_model.predict_proba(new_sample)

print("\n--- DỰ ĐOÁN MẪU DỮ LIỆU MỚI ---")
print("Dữ liệu đầu vào:", np.round(new_sample, 2))
print("Nhãn dự đoán (Class):", prediction[0])
print("Xác suất từng lớp:", np.round(probability[0], 4))

# Hiển thị Confusion Matrix cuối cùng để không chặn bước lưu file ở trên
ConfusionMatrixDisplay.from_predictions(y_test, y_pred_best, cmap='Blues')
plt.title("Confusion Matrix - Best Random Forest")
plt.show()  