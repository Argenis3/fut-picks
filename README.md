# Fut picks

App para analizar apuestas de fútbol (1X2, over/under, ambos anotan, hándicaps, marcador exacto) con un modelo Dixon-Coles y compararlas contra las cuotas del mercado.

Ligas: Premier League, Championship, LaLiga, Serie A, Bundesliga, Ligue 1, Eredivisie, Süper Lig, Escocia, Portugal, Bélgica, Grecia, Liga MX y MLS con datos gratis de football-data.co.uk, más Champions League con un modelo conjunto europeo y copas nacionales (EFL Cup, FA Cup, Copa del Rey, Coppa Italia, DFB-Pokal, Coupe de France, KNVB Beker, Taça de Portugal) con un modelo por país y calendario de ESPN. Saudi Pro League se activa con una clave de API-Football.

## Arrancar (Windows)

Doble clic en `iniciar.bat`. La primera vez crea un entorno virtual e instala dependencias; después abre la app en el navegador.

A mano:

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Pruebas: `python -m pytest`

## Verla en el celular (Streamlit Community Cloud, gratis)

La app se publica desde GitHub en Streamlit Community Cloud y queda en una URL
tipo `https://fut-picks-xxxx.streamlit.app` que abres desde el navegador del
celular. Pasos (una sola vez):

1. Entra a https://share.streamlit.io e inicia sesión con tu cuenta de GitHub.
   La primera vez te pide permiso para leer tus repos (incluidos los privados).
2. "Create app" > "Deploy a public app from GitHub" (aunque diga "public", el
   repo puede ser privado). Repositorio `Argenis3/fut-picks`, rama `main`,
   archivo `app.py`. En "App URL" puedes elegir el nombre.
3. En "Advanced settings" deja la versión de Python que propone y en "Secrets" pega:
   `ODDS_API_KEY = "tu_clave"` (la misma que tienes en `.env`). Guarda y "Deploy".
4. La primera carga tarda 2-5 minutos (instala dependencias, baja el histórico y
   ajusta los modelos). Después es rápida.
5. En el celular abre la URL y usa "Agregar a pantalla de inicio" para tenerla
   como app. La barra lateral (ligas, secciones, filtros) se abre con la flecha
   de arriba a la izquierda.

Cómo se actualizan los datos:
- Partidos y cuotas se renuevan solos cada 30 minutos (calendario de
  fixturedownload, cuotas de football-data y The Odds API).
- El botón "Actualizar partidos y cuotas" (arriba en la página) los baja de
  nuevo al momento. Las cuotas de The Odds API solo se piden otra vez si tienen
  más de 1 hora, para no gastar los 500 créditos del mes.
- Resultados y modelos se renuevan solos cada 6 horas; "Datos > Actualizar
  resultados y modelos" en la barra lateral lo fuerza.
- Cada vez que subes cambios a GitHub (`git push`), la app en la nube se
  actualiza sola.

Limitaciones de la nube: si nadie abre la app en ~12 horas se "duerme" y al
abrirla tarda un minuto en despertar. El disco no es permanente, así que el
historial de predicciones de "Rendimiento > aciertos reales" empieza de cero
cada vez que la app se reinicia; en tu PC sí se conserva.

Alternativa sin nube: con `iniciar.bat` abierto en la PC, el celular en la misma
red Wi-Fi puede entrar a la "Network URL" que imprime Streamlit
(p. ej. `http://192.168.1.20:8501`). Solo funciona en casa y con la PC prendida.

## Estructura

```
app.py                  interfaz (Streamlit), separada por competición
futpicks/ui.py          piezas visuales: casillas 1 X 2, lista de partidos, tarjetas de picks (estilos en ui.css)
futpicks/config.py      ligas soportadas y parámetros por defecto
futpicks/data.py        descarga, caché y normalización de datos
futpicks/model.py       modelo Dixon-Coles (ajuste con gradiente analítico)
futpicks/counts.py      modelo de córners y tarjetas (binomial negativa)
futpicks/europe.py      modelo conjunto europeo para Champions, Europa y Conference League
futpicks/domestic.py    copas nacionales: calendario de ESPN y modelo por país (todas sus divisiones + copas)
futpicks/cup_backtest.py backtest de las copas europeas y nacionales
futpicks/explain.py     el porqué de cada pick
futpicks/espn.py        estadísticas por jugador de ESPN (remates, a puerta, tarjetas)
futpicks/schedule.py    calendario de próximos partidos (fixturedownload.com)
futpicks/upcoming.py    une calendario y cuotas
futpicks/names.py       empareja nombres de equipos entre fuentes
futpicks/halftime.py    mercados de medio tiempo y segundo tiempo
futpicks/players.py     props de jugadores (Premier League, vía Fantasy oficial)
futpicks/markets.py     de la matriz de marcadores a cada mercado
futpicks/value.py       devig, EV, Kelly, mezcla modelo/mercado
futpicks/picks.py       cruza modelo y cuotas para encontrar valor
futpicks/backtest.py    backtest walk-forward, log-loss, ROI, CLV, calibración
futpicks/tuning.py      automejora: ajusta xi, ridge y peso del modelo por liga cada semana
futpicks/tracker.py     guarda predicciones y picks y los evalúa contra resultados reales
futpicks/api_football.py cliente de API-Football (opcional)
futpicks/odds_api.py    cuotas de The Odds API (opcional)
docs/como_funciona.md   explicación del método y de los resultados
tests/                  pruebas del modelo y del parser de datos
```

## API-Football (opcional)

Copia `.env.example` como `.env` y pon tu clave en `API_FOOTBALL_KEY`. El plan gratis no da la temporada actual; el Pro cuesta unos 19 USD/mes.
