from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# 1. Tải tập dữ liệu breast_cancer và chia Train/Test
data = load_breast_cancer()
X, y = data.data, data.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 2. Xây dựng Pipeline gồm StandardScaler và RandomForestClassifier
# Dùng make_pipeline sẽ tự động đặt tên bước là 'standardscaler' và 'randomforestclassifier'
pipe = make_pipeline(
    StandardScaler(),
    RandomForestClassifier(random_state=42)
)

# 3. Thiết lập lưới siêu tham số cho GridSearchCV
param_grid = {
    'randomforestclassifier__n_estimators': [50, 100, 200],
    'randomforestclassifier__max_depth': [None, 10, 20]
}

# 4. Khởi tạo và chạy GridSearchCV
grid_search = GridSearchCV(pipe, param_grid, cv=5, scoring='accuracy', n_jobs=-1)
grid_search.fit(X_train, y_train)

# 5. In ra tham số tốt nhất và độ chính xác tương ứng
print("Tham số tốt nhất:", grid_search.best_params_)
print(f"Độ chính xác tốt nhất (Cross-Validation): {grid_search.best_score_:.4f}")

# Đánh giá mô hình tốt nhất trên tập Test
best_model = grid_search.best_estimator_
test_acc = accuracy_score(y_test, best_model.predict(X_test))
print(f"Độ chính xác trên tập Test: {test_acc:.4f}")