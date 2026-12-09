from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Bước chuẩn bị dữ liệu (từ Bài 1)
X, y = make_classification(
    n_samples=1000, n_features=10, n_informative=6, n_redundant=2, random_state=42
)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# Xây dựng Pipeline cơ bản: Chuẩn hóa -> Logistic Regression
baseline_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('model', LogisticRegression(random_state=42))
])

# Huấn luyện Pipeline
baseline_pipeline.fit(X_train, y_train)

# Dự đoán và đánh giá Accuracy trên tập Test
y_pred = baseline_pipeline.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"Độ chính xác (Accuracy) của Baseline Model: {acc:.4f}")