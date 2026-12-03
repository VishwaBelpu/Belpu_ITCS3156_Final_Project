import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.linear_model import LinearRegression, RidgeCV
# Polynomial ridge regression will be used to predict the exact price of the diamond
df = pd.read_csv('diamonds_processed.csv')

# Since these are text based, the map feature will be used for turning the text
# into integers that the model can use for predictions.
df["cut"] =df["cut"].map({"Fair": 0, "Good": 1, "Very Good": 2, "Premium": 3, "Ideal": 4})
df["color"] = df["color"].map({c: i for i, c in enumerate("JIHGFED")})
df["clarity"] = df["clarity"].map({c: i for i, c in enumerate(["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"])})

# carat, x, y, and z are left out since we have the log carat feature
X = df[["log_carat", "cut", "color", "clarity", "depth","table"]]
D = df[["log_carat", "cut", "color", "clarity"]]
y = df["log_price"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Polynomial curve fitting pipeline to show curved relationship. Ridge penalty helps
# prevent overfitting in the model.
model = make_pipeline(PolynomialFeatures(degree=6, include_bias=False), StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13)))

y_pred = model.fit(X_train, y_train)

# np.exp coverts the log price prediction back into a proper price for dollars
pred = np.exp(model.predict(X_test))
actual = np.exp(y_test)
print("R2:", r2_score(actual, pred))
print("RMSE:", mean_squared_error(actual, pred) ** 0.5)

# Scatter plot to show the predicted vs actual pricing. Points closer
# to the red line are more accurate.
plt.scatter(actual, pred, color='blue', label='Actual')
plt.plot([0, actual.max()], [0, actual.max()], 'r--', label='Regression Line')
plt.xlabel('Feature inputs')
plt.ylabel('Log price predicted')
plt.legend()
plt.show()