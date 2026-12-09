import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay

# Bước chuẩn bị dữ liệu (từ Bài 1)
X, y = make_classification(
    n_samples=1000, n_features=10, n_informative=6, n_redundant=2, random_state=42
)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# Đổi mô hình trong Pipeline sang RandomForestClassifier
rf_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('model', RandomForestClassifier(random_state=42))
])

# Lưới siêu tham số cần tối ưu
param_grid = {
    'model__n_estimators': [50, 100, 200],
    'model__max_depth': [None, 5, 10, 20]
}

# Tìm tham số tốt nhất bằng GridSearchCV
grid_search = GridSearchCV(
    estimator=rf_pipeline,
    param_grid=param_grid,
    cv=5,
    scoring='accuracy',
    n_jobs=-1
)
grid_search.fit(X_train, y_train)

# Lấy mô hình tối ưu nhất để dự đoán tập Test
best_model = grid_search.best_estimator_
y_pred_best = best_model.predict(X_test)

print("Tham số tốt nhất:", grid_search.best_params_)
print(f"Accuracy trên tập Test: {accuracy_score(y_test, y_pred_best):.4f}\n")
print("Classification Report:")
print(classification_report(y_test, y_pred_best))

# Vẽ Confusion Matrix
ConfusionMatrixDisplay.from_predictions(y_test, y_pred_best, cmap='Blues')
plt.title("Confusion Matrix - Best Random Forest")
plt.show()