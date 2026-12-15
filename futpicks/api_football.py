"""Cliente de API-Football (api-sports.io) para ligas sin datos gratis.

Se activa poniendo la variable de entorno API_FOOTBALL_KEY (o en el archivo
.env de la raíz del proyecto). Sin clave, la app funciona igual con las ligas
de football-data y simplemente oculta Champions y Arabia.

Notas importantes:
- El plan gratis da 100 peticiones/día y limita las temporadas accesibles;
  para la temporada actual necesitas un plan pago (Pro ~19 USD/mes).
- Todo se cachea en disco (data/api/) para no gastar peticiones al recargar.
- La temporada en API-Football es el AÑO DE INICIO: 2026 = 2026/27 en Europa,
  y 2026 = Apertura 2026 / Clausura 2027 en Liga MX.
- Champions: ajustar Dixon-Coles solo con partidos de Champions es pobre
  (pocos partidos entre equipos de ligas distintas). Es la liga donde el
  modelo es menos fiable; mejora futura: usar Elo de clubelo.com como prior.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from datetime import date

import pandas as pd
import requests

from .config import DATA_DIR, LEAGUES
from .data import NORMALIZED_COLUMNS, current_season_start

BASE_URL = "https://v3.football.api-sports.io"
CACHE_DIR = DATA_DIR / "api"

BET_MATCH_WINNER = 1   # ids de mercado en API-Football
BET_OVER_UNDER = 5
BET_BTTS = 8
DEFAULT_BOOKMAKER = 8  # Bet365


def _load_dotenv():
    """Lector mínimo de .env para no añadir otra dependencia."""
    env = DATA_DIR.parent / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def has_key() -> bool:
    _load_dotenv()
    return bool(os.environ.get("API_FOOTBALL_KEY"))


class ApiFootball:
    def __init__(self, key: str, cache_hours: float = 6):
        self.key = key
        self.cache_hours = cache_hours
        self.session = requests.Session()
        self.session.headers.update({"x-apisports-key": key})
        self.remaining: int | None = None  # peticiones restantes hoy (cabecera de la API)

    @classmethod
    def from_env(cls) -> "ApiFootball":
        _load_dotenv()
        key = os.environ.get("API_FOOTBALL_KEY")
        if not key:
            raise RuntimeError("Falta API_FOOTBALL_KEY (ponla en .env o como variable de entorno)")
        return cls(key)

    # ------------------------------------------------------------------ #
    def _get(self, endpoint: str, params: dict, cache_hours: float | None = None) -> list[dict]:
        """GET con caché en disco y paginación automática. Devuelve la lista 'response' completa."""
        cache_hours = self.cache_hours if cache_hours is None else cache_hours
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        key = hashlib.md5(f"{endpoint}{sorted(params.items())}".encode()).hexdigest()
        path = CACHE_DIR / f"{endpoint.strip('/').replace('/', '_')}_{key}.json"
        if path.exists() and time.time() - path.stat().st_mtime < cache_hours * 3600:
            return json.loads(path.read_text(encoding="utf-8"))

        out, page = [], 1
        while True:
            q = dict(params)
            if page > 1:
                q["page"] = page
            r = self.session.get(f"{BASE_URL}/{endpoint.strip('/')}", params=q, timeout=30)
            r.raise_for_status()
            rem = r.headers.get("x-ratelimit-requests-remaining")
            self.remaining = int(rem) if rem and rem.isdigit() else self.remaining
            body = r.json()
            if body.get("errors"):
                raise RuntimeError(f"API-Football: {body['errors']}")
            out.extend(body.get("response", []))
            paging = body.get("paging") or {}
            if paging.get("current", 1) >= paging.get("total", 1):
                break
            page += 1
        path.write_text(json.dumps(out), encoding="utf-8")
        return out

    # ------------------------------------------------------------------ #
    def fixtures(self, league_id: int, season: int, **extra) -> list[dict]:
        return self._get("fixtures", {"league": league_id, "season": season, **extra})

    def odds(self, league_id: int, season: int, bookmaker: int = DEFAULT_BOOKMAKER) -> list[dict]:
        return self._get("odds", {"league": league_id, "season": season, "bookmaker": bookmaker}, cache_hours=2)

    # ------------------------------------------------------------------ #
    @staticmethod
    def _fixture_row(code: str, season: int, f: dict) -> dict:
        row = {c: None for c in NORMALIZED_COLUMNS}
        row.update({
            "league": code, "season": str(season),
            "date": pd.Timestamp(f["fixture"]["date"]).tz_convert(None),
            "home": f["teams"]["home"]["name"], "away": f["teams"]["away"]["name"],
            "hg": f["goals"]["home"], "ag": f["goals"]["away"],
            "fixture_id": f["fixture"]["id"],
        })
        return row

    def load_results(self, code: str, seasons_back: int = 2, today: date | None = None) -> pd.DataFrame:
        """Partidos terminados de las últimas temporadas, en el esquema normalizado."""
        lg = LEAGUES[code]
        start = current_season_start(today)
        rows = []
        for season in range(start - seasons_back, start + 1):
            # temporadas cerradas: caché larga
            ttl = self.cache_hours if season == start else 24 * 365
            data = self._get("fixtures", {"league": lg.api_football_id, "season": season, "status": "FT-AET-PEN"}, ttl)
            rows += [self._fixture_row(code, season, f) for f in data]
        df = pd.DataFrame(rows)
        if df.empty:
            return pd.DataFrame(columns=NORMALIZED_COLUMNS)
        # En prórroga/penales, goals incluye la prórroga; para el modelo de 90' es ruido aceptable por ahora.
        return df[NORMALIZED_COLUMNS].astype({"hg": float, "ag": float}).sort_values("date").reset_index(drop=True)

    def load_fixtures_with_odds(self, code: str, next_n: int = 30, today: date | None = None) -> pd.DataFrame:
        """Próximos partidos con cuotas 1X2 y Over/Under 2.5 (Bet365 por defecto)."""
        lg = LEAGUES[code]
        season = current_season_start(today) if not lg.calendar_year else (today or date.today()).year
        fx = self._get("fixtures", {"league": lg.api_football_id, "season": season, "next": next_n}, cache_hours=3)
        rows = {f["fixture"]["id"]: self._fixture_row(code, season, f) for f in fx}
        for o in self.odds(lg.api_football_id, season):
            fid = o["fixture"]["id"]
            if fid not in rows:
                continue
            for bm in o.get("bookmakers", []):
                for bet in bm.get("bets", []):
                    vals = {v["value"]: float(v["odd"]) for v in bet.get("values", [])}
                    if bet["id"] == BET_MATCH_WINNER:
                        rows[fid].update(odds_h=vals.get("Home"), odds_d=vals.get("Draw"), odds_a=vals.get("Away"))
                    elif bet["id"] == BET_OVER_UNDER:
                        rows[fid].update(odds_over25=vals.get("Over 2.5"), odds_under25=vals.get("Under 2.5"))
        df = pd.DataFrame(list(rows.values()))
        if df.empty:
            return pd.DataFrame(columns=NORMALIZED_COLUMNS)
        df = df[NORMALIZED_COLUMNS]
        num = [c for c in NORMALIZED_COLUMNS if c.startswith(("odds_", "close_"))] + ["hg", "ag"]
        df[num] = df[num].apply(pd.to_numeric, errors="coerce")
        return df.sort_values("date").reset_index(drop=True)
