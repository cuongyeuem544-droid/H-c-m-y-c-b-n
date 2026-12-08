import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# 1. Tạo tập dữ liệu giả có chứa giá trị khuyết thiếu (NaN)
np.random.seed(42)
X_dummy = np.random.randn(100, 4) * 10 + 50
y_dummy = np.random.randint(0, 2, size=100)

# Gán ngẫu nhiên một vài vị trí thành NaN
X_dummy[0, 1] = np.nan
X_dummy[15, 2] = np.nan
X_dummy[42, 0] = np.nan
X_dummy[88, 3] = np.nan

X_train, X_test, y_train, y_test = train_test_split(
    X_dummy, y_dummy, test_size=0.2, random_state=42
)

# 2. Xây dựng Pipeline gồm 3 bước: SimpleImputer -> StandardScaler -> RandomForestClassifier
pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler()),
    ('classifier', RandomForestClassifier(random_state=42))
])

# 3. Huấn luyện Pipeline trên dữ liệu
pipeline.fit(X_train, y_train)

# Kiểm tra dự đoán trên tập Test
y_pred = pipeline.predict(X_test)
print(f"Độ chính xác của Pipeline: {accuracy_score(y_test, y_pred):.4f}")