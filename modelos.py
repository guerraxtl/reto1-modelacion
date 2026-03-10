import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from scipy.optimize import curve_fit


# MODELO EXPONENCIAL
def modelo_exponencial(t, A, B, k):
    return A + B * np.exp(-k * t)

def entrenar_exponencial(x, y):
    params, _ = curve_fit(modelo_exponencial, x, y, maxfev=10000)
    return params

# LINEAL
def modelo_lineal(x_train, y_train):
    modelo = LinearRegression()
    modelo.fit(x_train, y_train)
    return modelo

# POLINOMICO
def modelo_polinomico(x_train, y_train, grado=2):
    poly = PolynomialFeatures(grado)
    X_poly = poly.fit_transform(x_train)

    modelo = LinearRegression()
    modelo.fit(X_poly, y_train)

    return modelo, poly

# KNN
def modelo_knn(x_train, y_train, vecinos=5):
    modelo = KNeighborsRegressor(n_neighbors=vecinos)
    modelo.fit(x_train, y_train)
    return modelo

# ARBOL
def modelo_arbol(x_train, y_train):
    modelo = DecisionTreeRegressor(
        max_depth=4,
        random_state=42
    )
    modelo.fit(x_train, y_train)
    return modelo

# RANDOM FOREST
def modelo_rf(x_train, y_train):
    modelo = RandomForestRegressor()
    modelo.fit(x_train, y_train)
    return modelo

# RED NEURONAL
def modelo_nn(x_train, y_train, capas=(10,), max_iter=2000):

    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x_train)

    modelo = MLPRegressor(
        hidden_layer_sizes=capas,
        max_iter=max_iter,
        random_state=42
    )

    modelo.fit(x_scaled, y_train)

    return modelo, scaler
# SVR
def modelo_svr(x_train, y_train):
    modelo = SVR()
    modelo.fit(x_train, y_train)
    return modelo