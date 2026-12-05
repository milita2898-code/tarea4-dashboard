"""
Dashboard interactivo – Tarea 4, Programación para el análisis de datos (UNAD)
Estudiante: Camila Cardozo

Comunica los resultados del EDA de la Tarea 3 (dataset Breast Cancer Wisconsin
Diagnostic) a una audiencia no técnica.

Estructura (principio de Shneiderman: "vista general primero, filtros y zoom,
luego detalles a demanda"):
  1. Vista general: título, métricas clave y gráfico principal.
  2. Filtros en la barra lateral (siempre visibles).
  3. Detalles a demanda en pestañas: Exploración, Visualizaciones,
     Validación estadística, Hallazgos y Datos completos.

Ejecutar localmente:  streamlit run app.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from scipy import stats

# ---------------------------------------------------------------------------
# Configuración general
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Tumores de mama: ¿qué los distingue? | EDA Wisconsin",
    page_icon="🔬",
    layout="wide",
)
sns.set_theme(style="white")

# Colores con propósito: el mismo color siempre significa lo mismo en todo el tablero
COLORES = {"Benigno": "#66c2a5", "Maligno": "#fc8d62"}
ORDEN_DIAG = ["Benigno", "Maligno"]
ORDEN_TAM = ["Pequeño", "Mediano", "Grande"]

# Nombres legibles para personas no técnicas
NOMBRES = {
    "radio_medio": "Tamaño del núcleo (radio)",
    "textura_media": "Textura (variación de tonos de gris)",
    "perimetro_medio": "Contorno del núcleo (perímetro)",
    "area_media": "Superficie del núcleo (área)",
    "suavidad_media": "Suavidad del borde",
    "compacidad_media": "Compacidad",
    "concavidad_media": "Irregularidad del borde (concavidad)",
    "puntos_concavos_media": "Número de hendiduras en el borde",
    "simetria_media": "Simetría",
    "dim_fractal_media": "Complejidad del borde (dim. fractal)",
}


# ---------------------------------------------------------------------------
# Carga y preparación de datos (en caché para no releer el CSV en cada clic)
# ---------------------------------------------------------------------------
@st.cache_data
def cargar_datos(ruta: str = "breast_cancer_wisconsin.csv") -> pd.DataFrame:
    df = pd.read_csv(ruta)
    # Variable categorizada en la Tarea 3 (Parte 2): tamaño por cuartiles del área
    q1, q3 = df["area_media"].quantile([0.25, 0.75])
    df["tamano_nucleo"] = pd.cut(
        df["area_media"], bins=[-np.inf, q1, q3, np.inf],
        labels=ORDEN_TAM, right=False,
    ).astype(str)
    return df


@st.cache_data
def prueba_t(radio_mal: pd.Series, radio_ben: pd.Series):
    """t de Welch (varianzas distintas), como en la Tarea 3 – Parte 1."""
    t, p = stats.ttest_ind(radio_mal, radio_ben, equal_var=False)
    return t, p


df = cargar_datos()

# ---------------------------------------------------------------------------
# Barra lateral: filtros
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("🔎 Filtros")
    st.caption("Todos los números y gráficos se actualizan con estos filtros.")

    diag_sel = st.multiselect(
        "Resultado del diagnóstico",
        options=ORDEN_DIAG, default=ORDEN_DIAG,
        help="Benigno = no es cáncer. Maligno = es cáncer.",
    )
    tam_sel = st.selectbox(
        "Tamaño del núcleo celular",
        options=["Todos"] + ORDEN_TAM, index=0,
        help="Grupos según la superficie del núcleo: Pequeño (25 % más pequeño), "
             "Mediano (50 % del medio) y Grande (25 % más grande).",
    )
    # floor/ceil para que el rango inicial incluya todos los casos
    r_min = float(np.floor(df["radio_medio"].min()))
    r_max = float(np.ceil(df["radio_medio"].max()))
    radio_sel = st.slider(
        "Rango del tamaño del núcleo (radio)",
        min_value=r_min, max_value=r_max, value=(r_min, r_max), step=0.5,
    )
    var_sel = st.selectbox(
        "Característica a analizar en métricas y gráficos",
        options=list(NOMBRES.keys()),
        format_func=lambda c: NOMBRES[c],
        index=list(NOMBRES.keys()).index("concavidad_media"),
    )
    st.divider()
    st.caption("Fuente: Breast Cancer Wisconsin (Diagnostic), UCI Machine Learning Repository.")

# Aplicación de los filtros
mascara = (
    df["diagnostico"].isin(diag_sel)
    & df["radio_medio"].between(radio_sel[0], radio_sel[1])
)
if tam_sel != "Todos":
    mascara &= df["tamano_nucleo"] == tam_sel
dff = df[mascara]

# ---------------------------------------------------------------------------
# 1. VISTA GENERAL: título, métricas clave y gráfico principal
# ---------------------------------------------------------------------------
st.title("🔬 ¿Qué rasgos de las células distinguen un tumor de mama maligno de uno benigno?")
st.markdown(
    "Tablero basado en el análisis exploratorio (Tarea 3) de **569 casos reales** del "
    "estudio *Breast Cancer Wisconsin (Diagnostic)*. Cada caso es una muestra de células "
    "tomada con aguja fina; se midieron el tamaño y la forma de sus núcleos y se conoce "
    "si el tumor resultó **maligno** (cáncer) o **benigno**."
)

if dff.empty:
    st.warning("No hay casos que cumplan los filtros seleccionados. Amplía el rango o elige otra opción.")
    st.stop()

n = len(dff)
pct_mal = (dff["diagnostico"] == "Maligno").mean() * 100
k1, k2, k3, k4 = st.columns(4)
k1.metric("Casos analizados", f"{n}", f"{n - len(df)} vs. total" if n != len(df) else None)
k2.metric("Casos malignos", f"{pct_mal:.1f} %")
k3.metric(f"Promedio – {NOMBRES[var_sel]}", f"{dff[var_sel].mean():.3f}")
k4.metric("Variación (desv. estándar)", f"{dff[var_sel].std():.3f}" if n > 1 else "—")

# Gráfico principal: % de malignidad por tamaño del núcleo
st.subheader("Mientras más grande el núcleo de la célula, más frecuente es el cáncer")
resumen_tam = (
    dff.groupby("tamano_nucleo")["diagnostico"]
    .apply(lambda s: (s == "Maligno").mean() * 100)
    .reindex(ORDEN_TAM).dropna()
)
fig, ax = plt.subplots(figsize=(8, 3.2))
barras = ax.barh(resumen_tam.index, resumen_tam.values,
                 color=["#bdbdbd" if v < 50 else COLORES["Maligno"] for v in resumen_tam.values])
ax.bar_label(barras, fmt="%.0f %%", padding=4)
ax.set_xlim(0, 110)
ax.set_xlabel("Porcentaje de casos que resultaron malignos")
ax.set_ylabel("Tamaño del núcleo")
ax.invert_yaxis()
sns.despine(left=True)
st.pyplot(fig)
plt.close(fig)
st.caption("Cómo leerlo: cada barra muestra, de cada 100 casos de ese grupo de tamaño, "
           "cuántos fueron cáncer. En naranja, los grupos donde la mayoría fue maligno.")

# ---------------------------------------------------------------------------
# 2. DETALLES A DEMANDA (pestañas)
# ---------------------------------------------------------------------------
tab_exp, tab_vis, tab_est, tab_hall, tab_datos = st.tabs(
    ["📋 Exploración de datos", "📊 Visualizaciones", "🧪 Validación estadística",
     "💡 Hallazgos", "🗂️ Datos completos"]
)

# ---- Exploración de datos -------------------------------------------------
with tab_exp:
    st.subheader("Exploración de datos")
    st.markdown(f"Métricas de **{NOMBRES[var_sel]}** para los casos filtrados:")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Conteo de registros", n)
    c2.metric("Media", f"{dff[var_sel].mean():.3f}")
    c3.metric("Desviación estándar", f"{dff[var_sel].std():.3f}" if n > 1 else "—")
    c4.metric("Mediana", f"{dff[var_sel].median():.3f}")

    st.markdown("**Comparación por diagnóstico** (promedio de cada característica):")
    comp = dff.groupby("diagnostico")[list(NOMBRES)].mean().T
    comp.index = [NOMBRES[c] for c in comp.index]
    st.dataframe(comp.round(3))

    st.markdown("**Tabla de casos filtrados** (puedes ordenar haciendo clic en cada columna):")
    st.dataframe(dff.rename(columns=NOMBRES), hide_index=True)
    st.download_button("⬇️ Descargar casos filtrados (CSV)",
                       dff.to_csv(index=False).encode("utf-8"),
                       file_name="casos_filtrados.csv", mime="text/csv")

# ---- Visualizaciones (gráficos de la Tarea 3 – Parte 3, ahora interactivos) --
with tab_vis:
    st.subheader("Visualizaciones")
    col_a, col_b = st.columns(2)

    # Gráfico 1 – Barras: casos por tamaño y diagnóstico
    with col_a:
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.countplot(data=dff, x="tamano_nucleo", hue="diagnostico",
                      order=[t for t in ORDEN_TAM if t in dff["tamano_nucleo"].unique()],
                      hue_order=[d for d in ORDEN_DIAG if d in diag_sel],
                      palette=COLORES, ax=ax)
        for cont in ax.containers:
            ax.bar_label(cont, fontsize=9)
        ax.set_title("Número de casos por tamaño del núcleo y diagnóstico")
        ax.set_xlabel("Tamaño del núcleo")
        ax.set_ylabel("Número de casos")
        ax.legend(title="Diagnóstico")
        sns.despine()
        st.pyplot(fig)
        plt.close(fig)
        st.caption("En el grupo 'Grande' casi todos los casos son malignos; en 'Pequeño', casi ninguno.")

    # Gráfico 2 – Boxplot de la característica elegida
    with col_b:
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.boxplot(data=dff, x="diagnostico", y=var_sel, hue="diagnostico",
                    order=[d for d in ORDEN_DIAG if d in diag_sel],
                    palette=COLORES, legend=False, ax=ax)
        ax.set_title(f"{NOMBRES[var_sel]} según el diagnóstico")
        ax.set_xlabel("Diagnóstico")
        ax.set_ylabel(NOMBRES[var_sel])
        sns.despine()
        st.pyplot(fig)
        plt.close(fig)
        st.caption("La caja muestra dónde está la mitad central de los casos; la línea es el valor típico.")

    col_c, col_d = st.columns(2)

    # Gráfico 3 – Dispersión radio vs. característica elegida
    with col_c:
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.scatterplot(data=dff, x="radio_medio", y=var_sel, hue="diagnostico",
                        hue_order=[d for d in ORDEN_DIAG if d in diag_sel],
                        palette=COLORES, alpha=0.7, s=30, ax=ax)
        ax.set_title(f"Tamaño del núcleo vs. {NOMBRES[var_sel].lower()}")
        ax.set_xlabel(NOMBRES["radio_medio"])
        ax.set_ylabel(NOMBRES[var_sel])
        ax.legend(title="Diagnóstico")
        sns.despine()
        st.pyplot(fig)
        plt.close(fig)
        st.caption("Cada punto es un caso. Los malignos se agrupan arriba a la derecha.")

    # Gráfico 4 – Violín con la variable categorizada
    with col_d:
        tam_presentes = [t for t in ORDEN_TAM if t in dff["tamano_nucleo"].unique()]
        fig, ax = plt.subplots(figsize=(6, 4))
        dos_grupos = len(dff["diagnostico"].unique()) == 2
        sns.violinplot(data=dff, x="tamano_nucleo", y=var_sel, hue="diagnostico",
                       order=tam_presentes,
                       hue_order=[d for d in ORDEN_DIAG if d in diag_sel],
                       split=dos_grupos, inner="quart", cut=0,
                       density_norm="width", palette=COLORES, ax=ax)
        ax.set_title(f"{NOMBRES[var_sel]} por tamaño del núcleo")
        ax.set_xlabel("Tamaño del núcleo")
        ax.set_ylabel(NOMBRES[var_sel])
        ax.legend(title="Diagnóstico", fontsize=8)
        sns.despine()
        st.pyplot(fig)
        plt.close(fig)
        st.caption("La forma muestra cómo se reparten los valores; más ancho = más casos con ese valor.")

    # Gráfico 5 – Histograma de la característica elegida
    fig, ax = plt.subplots(figsize=(12, 3.5))
    sns.histplot(data=dff, x=var_sel, hue="diagnostico",
                 hue_order=[d for d in ORDEN_DIAG if d in diag_sel],
                 palette=COLORES, bins=30, alpha=0.6, ax=ax)
    ax.set_title(f"Distribución de {NOMBRES[var_sel].lower()} por diagnóstico")
    ax.set_xlabel(NOMBRES[var_sel])
    ax.set_ylabel("Número de casos")
    if ax.get_legend() is not None:
        ax.get_legend().set_title("Diagnóstico")
    sns.despine()
    st.pyplot(fig)
    plt.close(fig)
    st.caption("Si las dos montañas están separadas, esta característica ayuda a diferenciar los tumores.")

# ---- Validación estadística (Tarea 3 – Parte 1: t de Welch) ---------------
with tab_est:
    st.subheader("¿La diferencia de tamaño es real o pudo ser casualidad?")
    st.markdown(
        "En la Tarea 3 se comparó el **tamaño promedio del núcleo** entre tumores malignos y "
        "benignos con una prueba estadística (prueba t de Welch). La pregunta que responde es: "
        "*si en realidad no hubiera diferencia, ¿qué tan raro sería ver una diferencia como esta?*"
    )
    radio_mal = df.loc[df["diagnostico"] == "Maligno", "radio_medio"]
    radio_ben = df.loc[df["diagnostico"] == "Benigno", "radio_medio"]
    t_tot, p_tot = prueba_t(radio_mal, radio_ben)
    e1, e2, e3 = st.columns(3)
    e1.metric("Tamaño típico – malignos", f"{radio_mal.mean():.1f}")
    e2.metric("Tamaño típico – benignos", f"{radio_ben.mean():.1f}")
    e3.metric("Diferencia", f"{(radio_mal.mean() / radio_ben.mean() - 1) * 100:.0f} % mayor")
    st.success(
        "**Resultado en lenguaje claro:** los núcleos de los tumores malignos son, en promedio, "
        "cerca de un 44 % más grandes que los de los benignos. La diferencia es tan grande que "
        "**es prácticamente imposible que se deba al azar**: la probabilidad de verla por "
        "pura casualidad es menor que una en un billón."
    )
    st.info(
        "**Ojo:** esto muestra que el tamaño y el cáncer *van juntos*, no que el tamaño *cause* el "
        "cáncer. El núcleo crece porque el tumor maligno altera las células."
    )

    # Versión dinámica: la prueba recalculada con los filtros activos
    m_f = dff.loc[dff["diagnostico"] == "Maligno", "radio_medio"]
    b_f = dff.loc[dff["diagnostico"] == "Benigno", "radio_medio"]
    with st.expander("Ver la prueba con los filtros que seleccionaste"):
        if len(m_f) >= 3 and len(b_f) >= 3:
            t_f, p_f = prueba_t(m_f, b_f)
            veredicto = ("la diferencia sigue siendo clara y difícil de explicar por azar"
                         if p_f < 0.05 else
                         "con estos filtros la diferencia ya no es clara: podría deberse al azar")
            st.write(f"Con {len(m_f)} malignos y {len(b_f)} benignos, {veredicto}.")
            st.caption(f"Detalle técnico: t = {t_f:.2f}, p-value = {p_f:.2e}, α = 0,05.")
        else:
            st.write("Se necesitan al menos 3 casos de cada diagnóstico para comparar. "
                     "Ajusta los filtros para incluir ambos grupos.")
    st.caption(f"Detalle técnico (todos los datos): t de Welch = {t_tot:.2f}, "
               f"p-value = {p_tot:.1e}, α = 0,05 → se rechaza la hipótesis de igualdad de medias.")

# ---- Hallazgos: narrativa para audiencia no técnica ------------------------
with tab_hall:
    st.subheader("Hallazgos: lo que muestran los datos, en palabras sencillas")

    st.markdown("""
#### 1. ¿Qué analicé?
Revisé **569 casos de mujeres con una masa en la mama** atendidas en hospitales de
Wisconsin (Estados Unidos). A cada una se le tomó una pequeña muestra de células con
una aguja fina. Un programa de computador midió en la imagen del microscopio el
**tamaño** y la **forma** del núcleo de esas células, y después se confirmó si el tumor
era **maligno (cáncer)** o **benigno**. De los 569 casos, 212 fueron malignos (37 %).

#### 2. ¿Qué encontré?
- **Las células de los tumores malignos son más grandes.** Su núcleo es, en promedio,
  cerca de un 44 % más ancho que el de los tumores benignos.
- **Su borde es más irregular**, con más "hendiduras". Los casos con muchas hendiduras
  suelen ser malignos, y los de borde liso suelen ser benignos.
- **El tamaño separa muy bien a los extremos:** en la cuarta parte de casos con núcleos
  más grandes, 96 de cada 100 fueron cáncer; en la cuarta parte más pequeña, solo 2 de cada 100.
- **Hay una zona gris:** en los tamaños intermedios conviven ambos tipos de tumor
  (1 de cada 4 es maligno).

#### 3. ¿Qué significa?
El tamaño y la irregularidad del núcleo **van de la mano** con el cáncer: son **señales
de alerta**, no causas. Aparecen juntas porque el tumor maligno altera la forma en que
crecen las células. Por eso sirven para **identificar casos de riesgo**, pero ninguna
medida sola es suficiente, sobre todo en la zona intermedia.

#### 4. ¿Qué se recomendaría?
1. **Priorizar** la revisión por un especialista de los casos con núcleos grandes **y**
   bordes irregulares.
2. En los casos de **tamaño intermedio**, no decidir con una sola medida: combinar
   tamaño e irregularidad y confirmar siempre con el patólogo.
3. Usar este tablero como **apoyo**, nunca como reemplazo de la biopsia.
4. Antes de aplicarlo en Colombia, **probarlo con datos de hospitales locales**, porque
   estos casos vienen de un solo lugar y de hace varios años.
""")

    st.markdown("##### Dos gráficos que resumen los hallazgos")
    h1, h2 = st.columns(2)

    # Visual narrativa 1: tamaño típico por diagnóstico (todos los datos, mensaje estable)
    with h1:
        prom = df.groupby("diagnostico")["radio_medio"].mean().reindex(ORDEN_DIAG)
        fig, ax = plt.subplots(figsize=(5.5, 3.5))
        b = ax.bar(prom.index, prom.values, color=[COLORES[d] for d in prom.index])
        ax.bar_label(b, fmt="%.1f", padding=3)
        ax.set_title("Los núcleos de los tumores malignos son más grandes")
        ax.set_xlabel("Tipo de tumor")
        ax.set_ylabel("Tamaño típico del núcleo")
        ax.set_ylim(0, prom.max() * 1.2)
        sns.despine(left=True)
        ax.set_yticks([])
        st.pyplot(fig)
        plt.close(fig)

    # Visual narrativa 2: de cada 100 casos, cuántos son cáncer según el borde
    with h2:
        df_h = df.copy()
        df_h["borde"] = pd.qcut(df_h["puntos_concavos_media"], 3,
                                labels=["Liso", "Algo irregular", "Muy irregular"])
        pct = (df_h.groupby("borde", observed=True)["diagnostico"]
               .apply(lambda s: (s == "Maligno").mean() * 100))
        fig, ax = plt.subplots(figsize=(5.5, 3.5))
        b = ax.bar(pct.index.astype(str), pct.values,
                   color=["#bdbdbd", "#bdbdbd", COLORES["Maligno"]])
        ax.bar_label(b, fmt="%.0f de cada 100", padding=3, fontsize=9)
        ax.set_title("Mientras más irregular el borde, más casos de cáncer")
        ax.set_xlabel("Forma del borde del núcleo")
        ax.set_ylabel("Casos con cáncer por cada 100")
        ax.set_ylim(0, 115)
        sns.despine(left=True)
        ax.set_yticks([])
        st.pyplot(fig)
        plt.close(fig)

    st.caption("Estos dos gráficos usan todos los casos para mostrar el mensaje general; "
               "los filtros de la izquierda afectan las demás pestañas.")

# ---- Datos completos ------------------------------------------------------
with tab_datos:
    st.subheader("Datos completos y diccionario de variables")
    st.dataframe(df, hide_index=True)
    st.markdown("**Diccionario:** " + " · ".join(f"`{k}` = {v}" for k, v in NOMBRES.items()))
    st.markdown(
        "Fuente: Wolberg, W., Mangasarian, O., Street, N., & Street, W. (1995). "
        "*Breast Cancer Wisconsin (Diagnostic)* [Dataset]. UCI Machine Learning Repository. "
        "https://doi.org/10.24432/C5DW2B"
    )

st.divider()
st.caption("Camila Cardozo · Programación para el análisis de datos (203008069) · "
           "Especialización en Ciencia de Datos y Analítica · UNAD · 2026")
