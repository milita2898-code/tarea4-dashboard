# 🔬 ¿Qué rasgos de las células distinguen un tumor de mama maligno de uno benigno?

Dashboard interactivo en **Streamlit** que comunica los resultados del análisis exploratorio de datos (EDA) del dataset *Breast Cancer Wisconsin (Diagnostic)*.

🔗 **Dashboard publicado:** [https://tarea4-camila-cardozo.streamlit.app](https://tarea4-camila-cardozo.streamlit.app)

---

## Descripción del proyecto

Este proyecto es la Tarea 4 del curso *Programación para el análisis de datos* (UNAD). Toma el análisis exploratorio hecho en la Tarea 3 y lo convierte en un tablero interactivo pensado para personas que **no son especialistas en datos**, como directivos de salud o personal administrativo de un hospital.

El dataset contiene **569 casos reales** de masas mamarias evaluadas en hospitales de Wisconsin (EE. UU.). A cada paciente se le tomó una muestra de células con aguja fina. En la imagen al microscopio se midieron 10 características del núcleo celular (tamaño, textura, irregularidad del borde, simetría, entre otras), y se conoce el diagnóstico confirmado: **maligno** (212 casos) o **benigno** (357 casos).

Se eligió este dataset porque es una base real y ampliamente documentada, combina variables numéricas con una variable categórica de alto interés y responde una pregunta útil para la toma de decisiones: **¿qué señales en las células ayudan a identificar los casos de mayor riesgo?**

## Captura del dashboard

![Captura del dashboard funcionando](captura_dashboard.png)

## Hallazgos principales del EDA

1. **Los núcleos de los tumores malignos son más grandes:** en promedio, su radio es cerca de un 44 % mayor que el de los benignos (prueba t de Welch, p < 0,001).
2. **El borde de las células malignas es más irregular:** el número de hendiduras en el borde es la característica más asociada con el diagnóstico maligno.
3. **El tamaño separa muy bien los extremos:** el 96 % de los núcleos más grandes (cuartil superior) son malignos, frente al 2 % de los más pequeños.
4. **Hay una zona gris:** en los tamaños intermedios, 1 de cada 4 casos es maligno, así que conviene combinar varias características.
5. Son **asociaciones, no causas**: estas medidas son señales de alerta que acompañan al cáncer, y no sustituyen la biopsia.

## Estructura del repositorio

| Archivo | Descripción |
|---|---|
| `app.py` | Código del dashboard (Streamlit) |
| `breast_cancer_wisconsin.csv` | Dataset (569 filas, 12 columnas) |
| `requirements.txt` | Librerías necesarias |
| `README.md` | Este documento |
| `captura_dashboard.png` | Captura del dashboard funcionando |

## Funcionalidades del dashboard

- **Filtros en la barra lateral:** diagnóstico (multiselect), tamaño del núcleo (selectbox), rango del radio (slider) y característica a analizar (selectbox).
- **Vista general:** métricas clave y gráfico principal (% de malignidad por tamaño del núcleo).
- **Exploración de datos:** tabla filtrable, media, desviación estándar, mediana y conteo, que se actualizan con los filtros.
- **Visualizaciones:** barras, boxplot, dispersión, violín e histograma de la Tarea 3, ahora interactivos.
- **Validación estadística:** prueba t de Welch explicada en lenguaje claro y recalculada con los filtros.
- **Hallazgos:** narrativa para audiencia no técnica (¿qué analicé?, ¿qué encontré?, ¿qué significa?, ¿qué se recomendaría?).

## Instalación y ejecución local

1. Instalar Python 3.10 o superior.
2. Clonar el repositorio:
   ```bash
   git clone https://github.com/milita2898-code/tarea4-dashboard.git
   cd tarea4-dashboard
   ```
3. (Opcional) Crear y activar un entorno virtual:
   ```bash
   python -m venv venv
   # Windows: venv\Scripts\activate    |    Mac/Linux: source venv/bin/activate
   ```
4. Instalar las dependencias:
   ```bash
   pip install -r requirements.txt
   ```
5. Ejecutar el dashboard:
   ```bash
   streamlit run app.py
   ```
6. Abrir en el navegador `http://localhost:8501`.

## Fuente de datos

Wolberg, W., Mangasarian, O., Street, N., & Street, W. (1995). *Breast Cancer Wisconsin (Diagnostic)* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5DW2B

---

**Estudiante:** Camila Cardozo  
**Curso:** Programación para el análisis de datos (203008069)  
**Programa:** Especialización en Ciencia de Datos y Analítica  
**Universidad:** Universidad Nacional Abierta y a Distancia – UNAD  
**Fecha:** diciembre de 2026
