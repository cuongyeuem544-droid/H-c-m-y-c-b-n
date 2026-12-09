from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

# Tạo tập dữ liệu giả lập cho bài toán phân loại (1000 mẫu, 10 đặc trưng)
X, y = make_classification(
    n_samples=1000,
    n_features=10,
    n_informative=6,
    n_redundant=2,
    random_state=42
)

# Chia tập dữ liệu thành Train (75%) và Test (25%)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

print(f"Tổng số mẫu: {X.shape[0]}, Số đặc trưng: {X.shape[1]}")
print(f"Kích thước tập Train: {X_train.shape}")
print(f"Kích thước tập Test:  {X_test.shape}")