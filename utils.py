from sklearn.metrics import mean_squared_error, r2_score
import numpy as np
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
import datetime
from reportlab.platypus import Table, TableStyle
from reportlab.lib import colors

def calcular_metricas(y_real, y_pred):

    mse = mean_squared_error(y_real, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_real, y_pred)

    return mse, rmse, r2

def generar_pdf(modelo, mse, rmse, r2):

    styles = getSampleStyleSheet()

    archivo = "reporte_modelo.pdf"

    elementos = []

    elementos.append(Paragraph("Reporte de Modelamiento", styles['Title']))
    elementos.append(Spacer(1,20))

    elementos.append(Paragraph(f"Modelo utilizado: {modelo}", styles['Normal']))
    elementos.append(Paragraph(f"MSE: {round(mse,5)}", styles['Normal']))
    elementos.append(Paragraph(f"RMSE: {round(rmse,5)}", styles['Normal']))
    elementos.append(Paragraph(f"R2: {round(r2,5)}", styles['Normal']))
    elementos.append(Spacer(1,20))

    fecha = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")

    elementos.append(Paragraph(f"Fecha del reporte: {fecha}", styles['Normal']))
    elementos.append(Spacer(1,20))

    elementos.append(Image("grafica.png", width=5*inch, height=3*inch))

    pdf = SimpleDocTemplate(archivo, pagesize=letter)

    pdf.build(elementos)

    return archivo


def generar_pdf_comparacion(df_resultados):

    styles = getSampleStyleSheet()

    archivo = "reporte_comparacion_modelos.pdf"

    elementos = []

    elementos.append(Paragraph("Reporte de Comparación de Modelos", styles['Title']))
    elementos.append(Spacer(1,20))

    fecha = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")

    elementos.append(Paragraph(f"Fecha del reporte: {fecha}", styles['Normal']))
    elementos.append(Spacer(1,20))

    # Crear tabla
    data = [["Modelo","MSE","RMSE","R2"]]

    for i,row in df_resultados.iterrows():

        data.append([
            row["Modelo"],
            round(row["MSE"],5),
            round(row["RMSE"],5),
            round(row["R2"],5)
        ])

    tabla = Table(data)

    tabla.setStyle(TableStyle([
        ("BACKGROUND",(0,0),(-1,0),colors.grey),
        ("TEXTCOLOR",(0,0),(-1,0),colors.whitesmoke),
        ("ALIGN",(0,0),(-1,-1),"CENTER"),
        ("GRID",(0,0),(-1,-1),1,colors.black)
    ]))

    elementos.append(tabla)
    elementos.append(Spacer(1,20))


    pdf = SimpleDocTemplate(archivo, pagesize=letter)

    pdf.build(elementos)

    return archivo
def ecuacion_lineal(modelo):

    intercepto = modelo.intercept_
    coef = modelo.coef_[0]

    ecuacion = f"T(t) = {intercepto:.4f} + ({coef:.4f})t"

    return ecuacion

def ecuacion_lineal(modelo):

    intercepto = modelo.intercept_
    coef = modelo.coef_[0]

    ecuacion = f"T(t) = {intercepto:.4f} + ({coef:.4f})t"

    return ecuacion