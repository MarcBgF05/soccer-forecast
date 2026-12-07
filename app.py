"""Local Streamlit interface for the soccer forecast agent tools."""

import streamlit as st

from soccer_forecast_agent.prediction_model.model import (
    predict_exact_score,
    predict_match_outcome,
)


st.set_page_config(
    page_title="Pronósticos de fútbol",
    page_icon="⚽",
    layout="centered",
)


st.title("⚽ Pronósticos de fútbol")
st.caption("Modelo Dixon-Coles entrenado con resultados históricos de La Liga")

st.info(
    "Las predicciones son estimaciones estadísticas y no constituyen una garantía "
    "sobre el resultado de un partido."
)

with st.form("prediction_form"):
    st.subheader("Partido")
    home_team = st.text_input("Equipo local", placeholder="Ejemplo: Real Madrid")
    away_team = st.text_input("Equipo visitante", placeholder="Ejemplo: Barcelona")

    prediction_type = st.radio(
        "Tipo de pronóstico",
        options=("Resultado del partido", "Marcador exacto"),
        horizontal=True,
    )

    home_goals = away_goals = None
    if prediction_type == "Marcador exacto":
        col_home, col_away = st.columns(2)
        with col_home:
            home_goals = st.number_input("Goles del local", min_value=0, step=1, value=1)
        with col_away:
            away_goals = st.number_input("Goles del visitante", min_value=0, step=1, value=0)

    submitted = st.form_submit_button("Calcular pronóstico", type="primary")

if submitted:
    if not home_team.strip() or not away_team.strip():
        st.warning("Debes indicar el equipo local y el equipo visitante.")
    elif home_team.strip().casefold() == away_team.strip().casefold():
        st.warning("El equipo local y el visitante deben ser diferentes.")
    else:
        try:
            if prediction_type == "Resultado del partido":
                result = predict_match_outcome(home_team, away_team)
                st.subheader("Pronóstico")

                col_home, col_draw, col_away = st.columns(3)
                col_home.metric("Victoria local", f"{result['probabilidad_victoria_local']:.2f}%")
                col_draw.metric("Empate", f"{result['probabilidad_empate']:.2f}%")
                col_away.metric(
                    "Victoria visitante",
                    f"{result['probabilidad_victoria_visitante']:.2f}%",
                )

                st.write(
                    "Goles esperados: "
                    f"{result['local']} **{result['goles_esperados_local']:.3f}** - "
                    f"**{result['goles_esperados_visitante']:.3f}** {result['visitante']}"
                )
            else:
                result = predict_exact_score(
                    home_team,
                    away_team,
                    int(home_goals),
                    int(away_goals),
                )
                st.subheader("Pronóstico de marcador exacto")
                st.metric(result["marcador"], f"{result['probabilidad']:.2f}%")
        except FileNotFoundError as error:
            st.error(
                "No se pudieron encontrar los datasets. Revisa SP_2025_2026 y "
                f"SP_2026_2027 en las variables de entorno. Detalle: {error}"
            )
        except ValueError as error:
            st.error(str(error))
        except Exception as error:
            st.error(f"Ocurrió un error al generar el pronóstico: {error}")


with st.sidebar:
    st.header("Información")
    st.write(
        "Esta interfaz ejecuta localmente las herramientas `predict_match_outcome` "
        "y `predict_exact_score` del agente."
    )
    st.caption("Los parámetros del modelo se entrenan una sola vez por proceso y luego se reutilizan.")
