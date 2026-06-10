# ============================================================
#  APP STREAMLIT — PREDICTOR PAES
#  Módulos: Predicción individual · Alertas tempranas · Ranking
#
#  Para ejecutar:
#    pip install streamlit scikit-learn pandas numpy plotly xgboost
#    streamlit run app_paes.py
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings("ignore")

# ── Configuración de página ─────────────────────────────────

st.set_page_config(
    page_title="Predictor PAES",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .metric-box {
        background: #f8f9fa;
        border-radius: 10px;
        padding: 16px 20px;
        text-align: center;
        border: 1px solid #e9ecef;
    }
    .metric-val  { font-size: 2rem; font-weight: 600; margin: 0; }
    .metric-lbl  { font-size: 0.8rem; color: #6c757d; margin: 0; }
    .alert-green { background:#d1fae5; border-left:4px solid #10b981;
                   padding:10px 14px; border-radius:6px; color:#065f46; }
    .alert-yellow{ background:#fef3c7; border-left:4px solid #f59e0b;
                   padding:10px 14px; border-radius:6px; color:#92400e; }
    .alert-red   { background:#fee2e2; border-left:4px solid #ef4444;
                   padding:10px 14px; border-radius:6px; color:#991b1b; }
    section[data-testid="stSidebar"] { background: #f1f5f9; }
</style>
""", unsafe_allow_html=True)


# ── Datos simulados y entrenamiento del modelo ──────────────

@st.cache_resource
def cargar_modelo():
    """Entrena y cachea el modelo. En producción, carga desde archivo."""
    np.random.seed(42)
    n = 400

    notas = {f"nota_{g}medio": np.clip(np.random.normal(5.2 + g * 0.1, 0.85, n), 1, 7)
             for g in range(1, 5)}
    ensayos = {f"ensayo_{i}": np.clip(np.random.normal(560 + i * 15, 65, n), 150, 850)
               for i in range(1, 4)}

    asistencia = np.clip(np.random.normal(88, 8, n), 50, 100)
    repitencia = np.random.choice([0, 1], n, p=[0.88, 0.12])
    nse_alto   = np.random.choice([0, 1], n, p=[0.75, 0.25])
    nse_bajo   = np.random.choice([0, 1], n, p=[0.75, 0.25])
    part_pagado = np.random.choice([0, 1], n, p=[0.80, 0.20])
    part_subv   = np.random.choice([0, 1], n, p=[0.55, 0.45])

    df = pd.DataFrame({**notas, **ensayos,
                       "asistencia": asistencia,
                       "repitencia": repitencia,
                       "nse_Alto": nse_alto,
                       "nse_Bajo": nse_bajo,
                       "tipo_Particular_Pagado": part_pagado,
                       "tipo_Particular_Subvencionado": part_subv})

    base = (
        20 * df["nota_1medio"] + 25 * df["nota_2medio"] +
        30 * df["nota_3medio"] + 40 * df["nota_4medio"] +
        0.10 * df["ensayo_1"] + 0.15 * df["ensayo_2"] + 0.20 * df["ensayo_3"] +
        1.5 * df["asistencia"] - 35 * df["repitencia"] +
        40 * df["nse_Alto"] - 20 * df["nse_Bajo"] +
        35 * df["tipo_Particular_Pagado"] + 10 * df["tipo_Particular_Subvencionado"]
    )
    mn, mx = base.min(), base.max()
    puntaje = np.clip(370 + (base - mn) / (mx - mn) * 470 + np.random.normal(0, 18, n), 150, 1000)
    df["puntaje_paes"] = puntaje.round(0)

    features = [c for c in df.columns if c != "puntaje_paes"]
    X, y = df[features], df["puntaje_paes"]
    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_train)

    modelo_lr = LinearRegression().fit(X_tr_s, y_train)
    modelo_gb = GradientBoostingRegressor(n_estimators=200, learning_rate=0.05,
                                          max_depth=4, random_state=42).fit(X_train, y_train)

    return modelo_lr, modelo_gb, scaler, features, df


@st.cache_data
def generar_curso_demo():
    """Genera un curso de 35 alumnos para demostración."""
    np.random.seed(7)
    n = 35
    nombres = [
        "Valentina Rojas","Sebastián Muñoz","Isidora Pérez","Matías González",
        "Camila Vega","Diego Contreras","Javiera Morales","Felipe Castillo",
        "Fernanda Torres","Nicolás Soto","Antonia Reyes","Cristóbal Fuentes",
        "Sofía Herrera","Tomás Martínez","Daniela Bravo","Ignacio Flores",
        "Renata Espinoza","Benjamín Vargas","Catalina Núñez","Rodrigo Poblete",
        "Amanda Silva","Gabriel Mena","Emilia Vera","Lucas Ortiz",
        "Constanza Pinto","Mateo Ramos","Victoria Lara","Andrés Campos",
        "Agustina Ríos","Maximiliano Cid","Josefina Aguirre","Alonso Paredes",
        "Belén Sandoval","Vicente Ibáñez","Pilar Guajardo"
    ]
    datos = {
        "alumno":    nombres[:n],
        "nota_1medio": np.clip(np.random.normal(5.3, 0.9, n), 1, 7).round(1),
        "nota_2medio": np.clip(np.random.normal(5.4, 0.9, n), 1, 7).round(1),
        "nota_3medio": np.clip(np.random.normal(5.5, 0.8, n), 1, 7).round(1),
        "nota_4medio": np.clip(np.random.normal(5.6, 0.7, n), 1, 7).round(1),
        "ensayo_1":  np.clip(np.random.normal(560, 75, n), 150, 850).round(0),
        "ensayo_2":  np.clip(np.random.normal(580, 70, n), 150, 850).round(0),
        "ensayo_3":  np.clip(np.random.normal(595, 65, n), 150, 850).round(0),
        "asistencia": np.clip(np.random.normal(88, 9, n), 50, 100).round(1),
        "repitencia": np.random.choice([0, 1], n, p=[0.88, 0.12]),
        "nse_Alto":   np.random.choice([0, 1], n, p=[0.75, 0.25]),
        "nse_Bajo":   np.random.choice([0, 1], n, p=[0.75, 0.25]),
        "tipo_Particular_Pagado":       np.zeros(n, dtype=int),
        "tipo_Particular_Subvencionado": np.ones(n, dtype=int),
    }
    return pd.DataFrame(datos)


def predecir(datos_dict, modelo_lr, modelo_gb, scaler, features):
    """Devuelve predicción promedio de ambos modelos."""
    row = pd.DataFrame([{f: datos_dict.get(f, 0) for f in features}])
    p_lr = modelo_lr.predict(scaler.transform(row))[0]
    p_gb = modelo_gb.predict(row)[0]
    return round((p_lr + p_gb) / 2)


def nivel_riesgo(puntaje):
    if puntaje >= 650: return "Bajo",   "green"
    if puntaje >= 500: return "Medio",  "yellow"
    return "Alto", "red"


def barra_riesgo(puntaje):
    pct = min(100, max(0, int((puntaje - 150) / 8.5)))
    color = "#10b981" if puntaje >= 650 else "#f59e0b" if puntaje >= 500 else "#ef4444"
    return f"""
    <div style="background:#e5e7eb;border-radius:8px;height:12px;margin:6px 0 14px;">
      <div style="width:{pct}%;background:{color};height:12px;border-radius:8px;transition:width .4s;"></div>
    </div>"""


# ── Carga del modelo ────────────────────────────────────────

modelo_lr, modelo_gb, scaler, features, df_train = cargar_modelo()
df_curso = generar_curso_demo()

# Predicciones para todo el curso
df_curso["puntaje_pred"] = df_curso.apply(
    lambda r: predecir(r.to_dict(), modelo_lr, modelo_gb, scaler, features), axis=1
)
df_curso["riesgo"] = df_curso["puntaje_pred"].apply(lambda p: nivel_riesgo(p)[0])


# ── Sidebar ─────────────────────────────────────────────────

with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/thumb/8/8e/"
             "School_icon.svg/120px-School_icon.svg.png", width=50)
    st.title("Predictor PAES")
    st.caption("Gestión Académica")
    st.divider()
    modulo = st.radio("Módulo", [
        "🎯 Predicción individual",
        "🚨 Alertas tempranas",
        "🏅 Ranking del curso",
    ])
    st.divider()
    st.caption("Modelo: Gradient Boosting + Regresión Lineal\n"
               "Variables: notas, ensayos, asistencia, NSE, tipo colegio")


# ══════════════════════════════════════════════════════════════
# MÓDULO 1 — PREDICCIÓN INDIVIDUAL
# ══════════════════════════════════════════════════════════════

if modulo == "🎯 Predicción individual":

    st.header("Predicción individual")
    st.caption("Ingresa el perfil del alumno para obtener su puntaje PAES estimado.")

    col_form, col_resultado = st.columns([1, 1], gap="large")

    with col_form:
        st.subheader("Datos del alumno")

        with st.expander("Notas de enseñanza media", expanded=True):
            c1, c2 = st.columns(2)
            n1 = c1.slider("1° medio", 1.0, 7.0, 5.5, 0.1)
            n2 = c2.slider("2° medio", 1.0, 7.0, 5.6, 0.1)
            n3 = c1.slider("3° medio", 1.0, 7.0, 5.8, 0.1)
            n4 = c2.slider("4° medio", 1.0, 7.0, 6.0, 0.1)

        with st.expander("Puntajes ensayos PAES", expanded=True):
            e1 = st.slider("Ensayo 1", 150, 850, 600, 5)
            e2 = st.slider("Ensayo 2", 150, 850, 630, 5)
            e3 = st.slider("Ensayo 3", 150, 850, 650, 5)

        with st.expander("Variables contextuales", expanded=True):
            asist = st.slider("Asistencia (%)", 50, 100, 92, 1)
            rep   = st.checkbox("Alumno repitente", value=False)
            nse   = st.selectbox("Nivel socioeconómico", ["Medio", "Alto", "Bajo"])
            tipo  = st.selectbox("Tipo de colegio",
                                 ["Particular Subvencionado", "Municipal", "Particular Pagado"])

        calcular = st.button("Calcular predicción", type="primary", use_container_width=True)

    with col_resultado:
        st.subheader("Resultado")

        datos = {
            "nota_1medio": n1, "nota_2medio": n2,
            "nota_3medio": n3, "nota_4medio": n4,
            "ensayo_1": e1,    "ensayo_2": e2,    "ensayo_3": e3,
            "asistencia": asist,
            "repitencia": int(rep),
            "nse_Alto":  int(nse == "Alto"),
            "nse_Bajo":  int(nse == "Bajo"),
            "tipo_Particular_Pagado":       int(tipo == "Particular Pagado"),
            "tipo_Particular_Subvencionado": int(tipo == "Particular Subvencionado"),
        }

        puntaje = predecir(datos, modelo_lr, modelo_gb, scaler, features)
        riesgo, color = nivel_riesgo(puntaje)
        percentil = min(99, max(1, int((puntaje - 150) / 8.5)))

        c1, c2, c3 = st.columns(3)
        c1.markdown(f"""<div class="metric-box">
            <p class="metric-val" style="color:{'#10b981' if color=='green' else '#f59e0b' if color=='yellow' else '#ef4444'}">
            {puntaje}</p>
            <p class="metric-lbl">Puntaje estimado</p></div>""", unsafe_allow_html=True)
        c2.markdown(f"""<div class="metric-box">
            <p class="metric-val">{percentil}°</p>
            <p class="metric-lbl">Percentil aprox.</p></div>""", unsafe_allow_html=True)
        c3.markdown(f"""<div class="metric-box">
            <p class="metric-val" style="color:{'#10b981' if color=='green' else '#f59e0b' if color=='yellow' else '#ef4444'}">
            {riesgo}</p>
            <p class="metric-lbl">Nivel de riesgo</p></div>""", unsafe_allow_html=True)

        st.markdown(barra_riesgo(puntaje), unsafe_allow_html=True)

        if riesgo == "Bajo":
            st.markdown('<div class="alert-green">Puntaje alto — alumno con buen perfil para postular a carreras selectivas.</div>', unsafe_allow_html=True)
        elif riesgo == "Medio":
            st.markdown('<div class="alert-yellow">Puntaje medio — puede mejorar con mayor dedicación a los ensayos y reforzamiento en las áreas más débiles.</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="alert-red">Riesgo alto — se recomienda intervención inmediata: clases de reforzamiento, tutorías y apoyo psicopedagógico.</div>', unsafe_allow_html=True)

        st.divider()
        st.subheader("Peso de cada variable")

        importancias = {
            "Nota 4° medio":    abs(40 * (n4 - 1) / 6),
            "Nota 3° medio":    abs(30 * (n3 - 1) / 6),
            "Ensayo 3":         abs(0.20 * (e3 - 150) / 700),
            "Nota 2° medio":    abs(25 * (n2 - 1) / 6),
            "Ensayo 2":         abs(0.15 * (e2 - 150) / 700),
            "Asistencia":       abs(1.5 * (asist - 50) / 50),
            "Nota 1° medio":    abs(20 * (n1 - 1) / 6),
            "Ensayo 1":         abs(0.10 * (e1 - 150) / 700),
        }
        total = sum(importancias.values()) or 1
        imp_df = pd.DataFrame({
            "Variable": list(importancias.keys()),
            "Contribución (%)": [round(v / total * 100, 1) for v in importancias.values()]
        }).sort_values("Contribución (%)", ascending=True)

        fig = px.bar(imp_df, x="Contribución (%)", y="Variable", orientation="h",
                     color="Contribución (%)",
                     color_continuous_scale=["#93c5fd", "#1d4ed8"],
                     height=280)
        fig.update_layout(showlegend=False, coloraxis_showscale=False,
                          margin=dict(l=0, r=10, t=10, b=10),
                          plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
        fig.update_xaxes(showgrid=True, gridcolor="#f0f0f0")
        st.plotly_chart(fig, use_container_width=True)


# ══════════════════════════════════════════════════════════════
# MÓDULO 2 — ALERTAS TEMPRANAS
# ══════════════════════════════════════════════════════════════

elif modulo == "🚨 Alertas tempranas":

    st.header("Alertas tempranas")
    st.caption("Identifica automáticamente los alumnos que requieren atención antes de la PAES.")

    n_alto  = int((df_curso["riesgo"] == "Alto").sum())
    n_medio = int((df_curso["riesgo"] == "Medio").sum())
    n_bajo  = int((df_curso["riesgo"] == "Bajo").sum())

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(f"""<div class="metric-box">
        <p class="metric-val">{len(df_curso)}</p>
        <p class="metric-lbl">Alumnos en curso</p></div>""", unsafe_allow_html=True)
    c2.markdown(f"""<div class="metric-box">
        <p class="metric-val" style="color:#ef4444">{n_alto}</p>
        <p class="metric-lbl">Riesgo alto</p></div>""", unsafe_allow_html=True)
    c3.markdown(f"""<div class="metric-box">
        <p class="metric-val" style="color:#f59e0b">{n_medio}</p>
        <p class="metric-lbl">Riesgo medio</p></div>""", unsafe_allow_html=True)
    c4.markdown(f"""<div class="metric-box">
        <p class="metric-val" style="color:#10b981">{n_bajo}</p>
        <p class="metric-lbl">Riesgo bajo</p></div>""", unsafe_allow_html=True)

    st.divider()
    col_graf, col_tabla = st.columns([1, 1], gap="large")

    with col_graf:
        fig_pie = go.Figure(go.Pie(
            labels=["Riesgo alto", "Riesgo medio", "Riesgo bajo"],
            values=[n_alto, n_medio, n_bajo],
            marker_colors=["#ef4444", "#f59e0b", "#10b981"],
            hole=0.55, textinfo="percent+label",
        ))
        fig_pie.update_layout(
            showlegend=False, height=280,
            margin=dict(l=0, r=0, t=10, b=10),
            paper_bgcolor="rgba(0,0,0,0)"
        )
        st.plotly_chart(fig_pie, use_container_width=True)

        fig_hist = px.histogram(
            df_curso, x="puntaje_pred", nbins=15,
            color="riesgo",
            color_discrete_map={"Alto": "#ef4444", "Medio": "#f59e0b", "Bajo": "#10b981"},
            title="Distribución de puntajes predichos",
            labels={"puntaje_pred": "Puntaje PAES predicho", "count": "Alumnos"},
            height=250
        )
        fig_hist.update_layout(showlegend=True,
                               margin=dict(l=0, r=10, t=40, b=10),
                               plot_bgcolor="rgba(0,0,0,0)",
                               paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_hist, use_container_width=True)

    with col_tabla:
        st.subheader("Alumnos en riesgo alto")
        riesgo_fil = st.selectbox("Filtrar por nivel", ["Alto", "Medio", "Bajo", "Todos"])

        df_show = df_curso if riesgo_fil == "Todos" else df_curso[df_curso["riesgo"] == riesgo_fil]
        df_tabla = df_show[["alumno", "nota_4medio", "ensayo_3",
                             "asistencia", "puntaje_pred", "riesgo"]].copy()
        df_tabla.columns = ["Alumno", "Nota 4°M", "Ensayo 3",
                             "Asistencia %", "Puntaje pred.", "Riesgo"]
        df_tabla = df_tabla.sort_values("Puntaje pred.")

        def color_riesgo(val):
            if val == "Alto":  return "background-color:#fee2e2; color:#991b1b"
            if val == "Medio": return "background-color:#fef3c7; color:#92400e"
            return "background-color:#d1fae5; color:#065f46"

        st.dataframe(
            df_tabla.style.applymap(color_riesgo, subset=["Riesgo"]),
            use_container_width=True, height=460, hide_index=True
        )

    st.divider()
    st.subheader("Factores críticos — alumnos de riesgo alto")
    df_alto = df_curso[df_curso["riesgo"] == "Alto"]
    if len(df_alto) > 0:
        promedios = {
            "Nota promedio (4° M)": df_alto["nota_4medio"].mean(),
            "Ensayo 3 promedio":    df_alto["ensayo_3"].mean(),
            "Asistencia promedio":  df_alto["asistencia"].mean(),
            "% con repitencia":     df_alto["repitencia"].mean() * 100,
        }
        c1, c2, c3, c4 = st.columns(4)
        for col, (lbl, val) in zip([c1, c2, c3, c4], promedios.items()):
            col.metric(lbl, f"{val:.1f}")


# ══════════════════════════════════════════════════════════════
# MÓDULO 3 — RANKING DEL CURSO
# ══════════════════════════════════════════════════════════════

elif modulo == "🏅 Ranking del curso":

    st.header("Ranking del curso")
    st.caption("Comparación de puntajes predichos entre todos los alumnos del curso.")

    col_ctrl, _ = st.columns([2, 1])
    with col_ctrl:
        orden = st.radio("Ordenar por", ["Puntaje predicho (mayor a menor)",
                                          "Puntaje predicho (menor a mayor)",
                                          "Nombre (A-Z)"],
                          horizontal=True)

    df_rank = df_curso[["alumno", "nota_4medio", "ensayo_3",
                         "asistencia", "puntaje_pred", "riesgo"]].copy()
    if "mayor" in orden:
        df_rank = df_rank.sort_values("puntaje_pred", ascending="menor" in orden)
    else:
        df_rank = df_rank.sort_values("alumno")

    df_rank.insert(0, "#", range(1, len(df_rank) + 1))

    fig_bar = px.bar(
        df_rank.sort_values("puntaje_pred", ascending=True),
        x="puntaje_pred", y="alumno", orientation="h",
        color="riesgo",
        color_discrete_map={"Alto": "#ef4444", "Medio": "#f59e0b", "Bajo": "#10b981"},
        labels={"puntaje_pred": "Puntaje PAES predicho", "alumno": ""},
        height=820,
        title="Ranking de puntajes predichos — curso completo",
    )
    fig_bar.add_vline(x=500, line_dash="dash", line_color="#ef4444",
                      annotation_text="Umbral riesgo alto (500)")
    fig_bar.add_vline(x=650, line_dash="dash", line_color="#10b981",
                      annotation_text="Umbral riesgo bajo (650)")
    fig_bar.update_layout(
        showlegend=True, legend_title="Riesgo",
        margin=dict(l=0, r=20, t=50, b=10),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)"
    )
    fig_bar.update_xaxes(showgrid=True, gridcolor="#f0f0f0", range=[0, 1000])
    st.plotly_chart(fig_bar, use_container_width=True)

    st.divider()
    st.subheader("Tabla completa del ranking")

    buscar = st.text_input("Buscar alumno", placeholder="Escribe un nombre...")
    if buscar:
        df_rank = df_rank[df_rank["alumno"].str.contains(buscar, case=False)]

    df_rank.columns = ["#", "Alumno", "Nota 4°M", "Ensayo 3",
                        "Asistencia %", "Puntaje pred.", "Riesgo"]

    def color_riesgo_rank(val):
        if val == "Alto":  return "background-color:#fee2e2; color:#991b1b"
        if val == "Medio": return "background-color:#fef3c7; color:#92400e"
        return "background-color:#d1fae5; color:#065f46"

    st.dataframe(
        df_rank.style.applymap(color_riesgo_rank, subset=["Riesgo"]),
        use_container_width=True, height=500, hide_index=True
    )

    col_dl1, col_dl2, _ = st.columns([1, 1, 2])
    with col_dl1:
        csv = df_rank.to_csv(index=False).encode("utf-8")
        st.download_button("Descargar CSV", csv, "ranking_paes.csv",
                           "text/csv", use_container_width=True)


# ── Footer ──────────────────────────────────────────────────

st.divider()
st.caption("Predictor PAES · Gestión Académica · Los puntajes son estimaciones del modelo "
           "y no reemplazan el análisis profesional del equipo docente.")
