from sklearn.metrics import mean_squared_error, r2_score
import numpy as np
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
import datetime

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