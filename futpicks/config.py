"""Configuración central: qué ligas soporta la app y de dónde sale cada una.

Cada liga tiene un código interno (el mismo que usa football-data.co.uk cuando
existe) y dice de qué fuente se obtiene:

- "fd_main":  ligas "principales" de football-data.co.uk. Un CSV por temporada
               con resultados, estadísticas y cuotas de apertura y cierre.
- "fd_extra": ligas "extra" de football-data.co.uk (México, USA...). Un único
               CSV con todas las temporadas, solo resultados y cuotas 1X2 de cierre.
- "cups":     Champions, Europa League y Conference League. Calendario y resultados de fixturedownload.com;
               el modelo se ajusta con TODAS las ligas europeas a la vez más los
               partidos de copas europeas (ver futpicks/europe.py).
- "api":      solo disponibles vía API-Football (requiere clave). Arabia no
               está en ninguna fuente gratis.

Además, `fixture_slug` es el nombre de la liga en fixturedownload.com, de donde
sale el calendario de próximos partidos (con hora), aunque las casas todavía
no hayan publicado cuotas.
"""

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"

FD_BASE = "https://www.football-data.co.uk"


@dataclass(frozen=True)
class League:
    code: str            # código interno (E0, MEX, CL...)
    name: str            # nombre para mostrar
    source: str          # "fd_main" | "fd_extra" | "api"
    api_football_id: int  # id de la liga en API-Football (para cuando haya clave)
    calendar_year: bool = False  # True si la temporada va de enero a diciembre o es Apertura/Clausura
    fixture_slug: str | None = None  # liga en fixturedownload.com (calendario)
    default: bool = True         # seleccionada por defecto en la app
    europe: bool = False         # entra al modelo conjunto europeo (para las copas europeas)
    fd_file: str | None = None   # nombre del CSV en football-data si no coincide con el código (SWZ, DNK...)


LEAGUES: dict[str, League] = {
    lg.code: lg
    for lg in [
        League("E0", "Premier League", "fd_main", 39, fixture_slug="epl", europe=True),
        League("E1", "Championship", "fd_main", 40, fixture_slug="championship", europe=True),
        League("SP1", "LaLiga", "fd_main", 140, fixture_slug="la-liga", europe=True),
        League("I1", "Serie A", "fd_main", 135, fixture_slug="serie-a", europe=True),
        League("D1", "Bundesliga", "fd_main", 78, fixture_slug="bundesliga", europe=True),
        League("F1", "Ligue 1", "fd_main", 61, fixture_slug="ligue-1", europe=True),
        League("N1", "Eredivisie", "fd_main", 88, fixture_slug="eredivisie", europe=True),
        League("T1", "Süper Lig (Turquía)", "fd_main", 203, fixture_slug="super-lig", europe=True),
        League("SC0", "Premiership (Escocia)", "fd_main", 179, fixture_slug="scottish-premiership", europe=True),
        League("P1", "Primeira Liga (Portugal)", "fd_main", 94, fixture_slug="primeira-liga", europe=True),
        League("B1", "Pro League (Bélgica)", "fd_main", 144, europe=True),
        League("G1", "Super League (Grecia)", "fd_main", 197, europe=True),
        League("MEX", "Liga MX", "fd_extra", 262, calendar_year=True),
        League("USA", "MLS", "fd_extra", 253, calendar_year=True, fixture_slug="mls"),
        League("CL", "Champions League", "cups", 2, fixture_slug="champions-league"),
        League("EL", "Europa League", "cups", 3, fixture_slug="europa-league"),
        League("ECL", "Conference League", "cups", 848, fixture_slug="conference-league"),
        # Ligas que no se muestran por defecto pero aportan al modelo europeo
        # (sus equipos juegan Champions/Europa y ayudan a comparar ligas entre sí)
        League("AUT", "Bundesliga (Austria)", "fd_extra", 218, default=False, europe=True),
        League("SUI", "Super League (Suiza)", "fd_extra", 207, default=False, europe=True, fd_file="SWZ"),
        League("DEN", "Superliga (Dinamarca)", "fd_extra", 119, default=False, europe=True, fd_file="DNK"),
        League("NOR", "Eliteserien (Noruega)", "fd_extra", 103, calendar_year=True, default=False, europe=True),
        League("SWE", "Allsvenskan (Suecia)", "fd_extra", 113, calendar_year=True, default=False, europe=True),
        # Sobre todo para Europa y Conference League, donde juegan muchos equipos de estas ligas
        League("POL", "Ekstraklasa (Polonia)", "fd_extra", 106, default=False, europe=True),
        League("ROU", "Superliga (Rumania)", "fd_extra", 283, default=False, europe=True),
        League("IRL", "Premier Division (Irlanda)", "fd_extra", 357, calendar_year=True, default=False, europe=True),
        League("FIN", "Veikkausliiga (Finlandia)", "fd_extra", 244, calendar_year=True, default=False, europe=True),
        League("SAU", "Saudi Pro League", "api", 307),
    ]
}

# Zona horaria para mostrar horarios de partidos
DISPLAY_TZ = "America/Mexico_City"
FIXTURES_BASE = "https://fixturedownload.com/feed/json"
# Copas europeas que se usan para conectar ligas en el modelo de Champions
EURO_CUPS = ["champions-league", "europa-league", "conference-league"]
CUP_CODES = ["CL", "EL", "ECL"]

# Grupos para navegar la app. El orden de cada lista es el orden en pantalla.
# Una liga que sigas y no esté en ningún grupo cae en "Más Europa".
GROUPS: dict[str, list[str]] = {
    "Ligas top": ["E0", "SP1", "I1", "D1", "F1"],
    "Copas europeas": ["CL", "EL", "ECL"],
    "Más Europa": ["E1", "N1", "P1", "SC0", "T1", "B1", "G1", "AUT", "SUI", "DEN", "NOR", "SWE", "POL", "ROU", "IRL", "FIN"],
    "América": ["MEX", "USA"],
    "Asia": ["SAU"],
}


def group_of(code: str) -> str:
    for g, cs in GROUPS.items():
        if code in cs:
            return g
    return "Más Europa"

# Parámetros del modelo por defecto.
# XI: decaimiento temporal por día. 0.0019 es el valor que usaron Dixon y Coles
# (1997); equivale a que un partido de hace ~1 año pese la mitad que uno de hoy.
DEFAULT_XI = 0.0019
# Cuántas temporadas hacia atrás se cargan para ajustar el modelo.
DEFAULT_SEASONS_BACK = 3
# Goles máximos por equipo que se consideran al construir la matriz de marcadores.
MAX_GOALS = 10
