# ==================================
# 1. IMPORT LIBRARIES
# ==================================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# ==================================
# 2. LOAD DATA
# ==================================
df = pd.read_csv("C:/Users/G UMESH/Downloads/hour.csv")

print(df.head())
print(df.info())

# ==================================
# 3. DATA CLEANING
# ==================================
print("Missing values:\n", df.isna().sum())

# ==================================
# 4. EDA
# ==================================
sns.histplot(df['cnt'], bins=30, kde=True)
plt.title("Distribution of Bike Rentals")
plt.show()

sns.boxplot(data=df[['temp', 'windspeed', 'hum']])
plt.title("Boxplots")
plt.show()

# ==================================
# 5. OUTLIER CLAMPING
# ==================================
for col in ['windspeed', 'hum']:
    q1, q3 = np.percentile(df[col], [25, 75])
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    df[col] = df[col].clip(lower, upper)

# ==================================
# 6. CORRELATION HEATMAP (FIXED)
# ==================================
plt.figure(figsize=(10, 8))
numeric_df = df.select_dtypes(include='number')
sns.heatmap(numeric_df.corr(), cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()

# ==================================
# 7. HOUR VS COUNT
# ==================================
plt.figure(figsize=(12, 5))
sns.barplot(x='hr', y='cnt', data=df, estimator=np.mean)
plt.title("Average Bike Rentals by Hour")
plt.xlabel("Hour")
plt.ylabel("Average Rentals")
plt.show()

# ==================================
# 8. FEATURE SELECTION
# ==================================
X = df.drop(columns=['instant', 'dteday', 'cnt', 'registered', 'casual'])
y = df['cnt']

X = pd.get_dummies(X, drop_first=True)

# ==================================
# 9. TRAIN TEST SPLIT
# ==================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ==================================
# 10. LINEAR REGRESSION
# ==================================
lr = LinearRegression()
lr.fit(X_train, y_train)

y_pred_lr = lr.predict(X_test)

print("\nLINEAR REGRESSION")
print("R2:", r2_score(y_test, y_pred_lr))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred_lr)))
print("MAE:", mean_absolute_error(y_test, y_pred_lr))

# ==================================
# 11. SCALING (FOR KNN & SVR)
# ==================================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ==================================
# 12. POLYNOMIAL REGRESSION
# ==================================
poly = PolynomialFeatures(degree=2, include_bias=False)
X_train_poly = poly.fit_transform(X_train_scaled)
X_test_poly = poly.transform(X_test_scaled)

poly_lr = LinearRegression()
poly_lr.fit(X_train_poly, y_train)

y_pred_poly = poly_lr.predict(X_test_poly)

print("\nPOLYNOMIAL REGRESSION")
print("R2:", r2_score(y_test, y_pred_poly))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred_poly)))

# ==================================
# 13. KNN REGRESSION (SAFE)
# ==================================
knn = KNeighborsRegressor(n_neighbors=7, metric='euclidean')
knn.fit(X_train_scaled, y_train)

y_pred_knn = knn.predict(X_test_scaled)

print("\nKNN REGRESSION")
print("R2:", r2_score(y_test, y_pred_knn))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred_knn)))

# ==================================
# 14. SVR REGRESSION
# ==================================
svr = SVR(kernel='rbf', C=10, gamma='scale')
svr.fit(X_train_scaled, y_train)

y_pred_svr = svr.predict(X_test_scaled)

print("\nSVR REGRESSION")
print("R2:", r2_score(y_test, y_pred_svr))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred_svr)))

# ==================================
# 15. RESIDUAL ANALYSIS (LINEAR)
# ==================================
residuals = y_test - y_pred_lr

plt.figure(figsize=(7,5))
sns.histplot(residuals, kde=True)
plt.title("Residual Distribution (Linear Regression)")
plt.show()

plt.figure(figsize=(7,5))
plt.scatter(y_pred_lr, residuals, alpha=0.4)
plt.axhline(0, color='red', linestyle='--')
plt.xlabel("Predicted")
plt.ylabel("Residuals")
plt.title("Residuals vs Predicted")
plt.show()
