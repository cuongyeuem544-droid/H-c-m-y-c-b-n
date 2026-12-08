import pandas as pd

# 1. Tải tập dữ liệu Titanic từ URL
url = 'https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv'
df = pd.read_csv(url)

# 2. Hiển thị 5 dòng đầu tiên
print("--- 5 dòng đầu tiên ---")
print(df.head())

# 3. Kiểm tra thông tin dữ liệu (.info())
print("\n--- Thông tin dữ liệu ---")
df.info()

# 4. Tóm tắt thống kê (.describe())
print("\n--- Tóm tắt thống kê ---")
print(df.describe())

# 5. Nhận diện các cột có giá trị khuyết thiếu
print("\n--- Số lượng giá trị khuyết thiếu theo từng cột ---")
missing_values = df.isnull().sum()
print(missing_values[missing_values > 0])