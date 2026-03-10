import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from modelos import *
from utils import *

st.set_page_config(
    page_title="Sistema de Modelamiento",
    layout="wide"
)

st.title("Sistema de Modelamiento del Enfriamiento de Líquidos")

st.sidebar.header("Configuración del modelo")

# ===============================
# SELECCION DEL MODELO
# ===============================

modelo = st.sidebar.selectbox(
    "Selecciona el modelo",
    [
        "Lineal",
        "Polinomico",
        "KNN",
        "Arbol",
        "Random Forest",
        "Red Neuronal",
        "SVR",
        "Exponencial"
    ]
)

# ===============================
# PARAMETROS DINAMICOS
# ===============================

grado = None
vecinos = None
capas = None
iteraciones = None
arboles = None
C = None

if modelo == "Polinomico":

    grado = st.sidebar.slider(
        "Grado del polinomio",
        1, 10, 2
    )

elif modelo == "KNN":

    vecinos = st.sidebar.slider(
        "Número de vecinos",
        1, 10, 3
    )

elif modelo == "Random Forest":

    arboles = st.sidebar.slider(
        "Número de árboles",
        10, 300, 100
    )

elif modelo == "Red Neuronal":

    capas = st.sidebar.text_input(
        "Capas ocultas (ej: 10,10 o 20,10)",
        "10"
    )

    iteraciones = st.sidebar.slider(
        "Iteraciones máximas",
        500, 5000, 2000
    )

elif modelo == "SVR":

    C = st.sidebar.slider(
        "Parámetro C",
        0.1, 10.0, 1.0
    )

# ===============================
# SUBIR ARCHIVO
# ===============================

archivo = st.file_uploader("Sube un archivo CSV", type=["csv"])

if archivo:

    df = pd.read_csv(archivo)

    st.subheader("Datos cargados")
    st.dataframe(df)

    x = df.iloc[:,0].values.reshape(-1,1)
    y = df.iloc[:,1].values

    # ===============================
    # ENTRENAR MODELO INDIVIDUAL
    # ===============================

    if st.button("Entrenar modelo"):

        ecuacion = ""

        if modelo == "Lineal":

            m = modelo_lineal(x,y)
            y_pred = m.predict(x)

            a = m.intercept_
            b = m.coef_[0]

            ecuacion = f"T(t) = {a:.4f} + ({b:.4f})t"

        elif modelo == "Polinomico":

            m, poly = modelo_polinomico(x,y,grado)
            X_poly = poly.transform(x)
            y_pred = m.predict(X_poly)

            coef = m.coef_
            intercepto = m.intercept_

            ecuacion = f"T(t) = {intercepto:.4f}"

            for i in range(1,len(coef)):
                ecuacion += f" + ({coef[i]:.4f})t^{i}"

        elif modelo == "KNN":

            from sklearn.neighbors import KNeighborsRegressor
            m = KNeighborsRegressor(n_neighbors=vecinos)
            m.fit(x,y)
            y_pred = m.predict(x)

        elif modelo == "Arbol":

            m = modelo_arbol(x,y)
            y_pred = m.predict(x)

        elif modelo == "Random Forest":

            from sklearn.ensemble import RandomForestRegressor
            m = RandomForestRegressor(
                n_estimators=arboles,
                random_state=42
            )
            m.fit(x,y)
            y_pred = m.predict(x)

        elif modelo == "Red Neuronal":

            from sklearn.neural_network import MLPRegressor
            from sklearn.preprocessing import StandardScaler

            capas_tuple = tuple(map(int,capas.split(",")))

            scaler = StandardScaler()
            x_scaled = scaler.fit_transform(x)

            m = MLPRegressor(
                hidden_layer_sizes=capas_tuple,
                max_iter=iteraciones,
                random_state=42
            )

            m.fit(x_scaled,y)
            y_pred = m.predict(x_scaled)

        elif modelo == "SVR":

            from sklearn.svm import SVR
            m = SVR(C=C)
            m.fit(x,y)
            y_pred = m.predict(x)

        elif modelo == "Exponencial":

            params = entrenar_exponencial(x.flatten(),y)
            A,B,k = params
            y_pred = modelo_exponencial(x.flatten(),A,B,k)
            ecuacion = f"T(t) = {A:.4f} + {B:.4f} * exp(-{k:.4f}t)"

        # ===============================
        # METRICAS
        # ===============================

        mse,rmse,r2 = calcular_metricas(y,y_pred)

        st.subheader("Ecuación del modelo")
        st.latex(ecuacion)

        st.subheader("Métricas del modelo")

        col1,col2,col3 = st.columns(3)

        col1.metric("MSE",round(mse,5))
        col2.metric("RMSE",round(rmse,5))
        col3.metric("R²",round(r2,5))

        # ===============================
        # GRAFICA
        # ===============================

        st.subheader("Gráfica del modelo")

        fig,ax = plt.subplots()

        ax.scatter(x,y,color="#F8D1FF",label="Datos reales")

        orden = np.argsort(x.flatten())

        ax.plot(
            x.flatten()[orden],
            y_pred[orden], 
            color="#6600FF",
            label="Modelo",
            linewidth=2
        )

        ax.set_xlabel("Tiempo")
        ax.set_ylabel("Temperatura")

        ax.legend()

        fig.savefig("grafica.png")

        st.pyplot(fig)

        archivo_pdf = generar_pdf(modelo, mse, rmse, r2)

        with open(archivo_pdf, "rb") as file:

            st.download_button(
                label="Descargar reporte PDF",
                data=file,
                file_name="reporte_modelo.pdf",
                mime="application/pdf"
            )

    # ===============================
    # COMPARAR TODOS LOS MODELOS
    # ===============================

    if st.button("Comparar todos los modelos"):

        resultados = []

        # LINEAL
        m = modelo_lineal(x,y)
        y_pred = m.predict(x)
        mse,rmse,r2 = calcular_metricas(y,y_pred)
        resultados.append(["Lineal",mse,rmse,r2])

        # POLINOMICO
        m,poly = modelo_polinomico(x,y,3)
        y_pred = m.predict(poly.transform(x))
        mse,rmse,r2 = calcular_metricas(y,y_pred)
        resultados.append(["Polinomico",mse,rmse,r2])

        # KNN
        from sklearn.neighbors import KNeighborsRegressor
        m = KNeighborsRegressor(n_neighbors=3)
        m.fit(x,y)
        y_pred = m.predict(x)
        mse,rmse,r2 = calcular_metricas(y,y_pred)
        resultados.append(["KNN",mse,rmse,r2])

        # ARBOL
        m = modelo_arbol(x,y)
        y_pred = m.predict(x)
        mse,rmse,r2 = calcular_metricas(y,y_pred)
        resultados.append(["Arbol",mse,rmse,r2])

        # RANDOM FOREST
        from sklearn.ensemble import RandomForestRegressor
        m = RandomForestRegressor(n_estimators=100,random_state=42)
        m.fit(x,y)
        y_pred = m.predict(x)
        mse,rmse,r2 = calcular_metricas(y,y_pred)
        resultados.append(["Random Forest",mse,rmse,r2])

        # SVR
        from sklearn.svm import SVR
        m = SVR()
        m.fit(x,y)
        y_pred = m.predict(x)
        mse,rmse,r2 = calcular_metricas(y,y_pred)
        resultados.append(["SVR",mse,rmse,r2])

        # EXPONENCIAL
        params = entrenar_exponencial(x.flatten(),y)
        A,B,k = params
        y_pred = modelo_exponencial(x.flatten(),A,B,k)
        mse,rmse,r2 = calcular_metricas(y,y_pred)
        resultados.append(["Exponencial",mse,rmse,r2])

        #   RED NEURONAL
        from sklearn.neural_network import MLPRegressor
        from sklearn.preprocessing import StandardScaler

        scaler = StandardScaler()
        x_scaled = scaler.fit_transform(x)

        m = MLPRegressor(
            hidden_layer_sizes=(10,),
            max_iter=2000,
            random_state=42
        )

        m.fit(x_scaled,y)
        y_pred = m.predict(x_scaled)

        mse,rmse,r2 = calcular_metricas(y,y_pred)

        resultados.append(["Red Neuronal",mse,rmse,r2])

        df_resultados = pd.DataFrame(
            resultados,
            columns=["Modelo","MSE","RMSE","R2"]
        )

        df_resultados = df_resultados.sort_values(
            by="R2",
            ascending=False
        )

        st.subheader("Comparación de modelos")
        st.dataframe(df_resultados)

        archivo_pdf = generar_pdf_comparacion(df_resultados)

        with open(archivo_pdf, "rb") as file:

            st.download_button(
                label="Descargar reporte comparación PDF",
                data=file,
                file_name="reporte_comparacion_modelos.pdf",
                mime="application/pdf"
            )

        mejor = df_resultados.iloc[0]

        st.success(
            f"Mejor modelo: {mejor['Modelo']} con R² = {round(mejor['R2'],5)}"
        )