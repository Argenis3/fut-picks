"""Emparejar nombres de equipos entre fuentes.

Cada fuente escribe los nombres a su manera: football-data dice "Man United",
"Ath Madrid" y "Bayern Munich"; fixturedownload dice "Man Utd", "Atleti" y
"FC Bayern München". Para que el modelo (entrenado con nombres de
football-data) pueda predecir un partido del calendario, hay que traducir.

Estrategia, de más a menos segura:
1. Alias escritos a mano para los casos imposibles de adivinar ("Spurs" -> "Tottenham").
2. Igualdad tras normalizar (sin acentos, sin "FC", "CF", puntos, etc.).
3. Un nombre contiene todas las palabras del otro ("Blackburn Rovers" ⊇ "Blackburn"),
   solo si hay un único candidato.
4. Parecido de texto (difflib) con umbral alto.
Si nada funciona se devuelve None y la app avisa que ese equipo no tiene historial.
"""

from __future__ import annotations

import difflib
import re
import unicodedata

import pandas as pd

# Palabras que no ayudan a distinguir equipos
_STOP = {
    "fc", "cf", "sc", "ac", "afc", "cd", "rc", "ud", "sv", "sl", "as", "ss", "ssc", "tsg", "vfb", "vfl",
    "rcd", "ogc", "losc", "aj", "club", "de", "the", "fsv", "sk", "fk", "nk", "bk", "ca", "if", "1", "04", "05",
    "07", "29", "football", "calcio", "sco", "estac", "stade", "olympique", "athletic", "city", "united",
    "town", "county", "albion", "wanderers", "rovers", "athletico",
}
# Ojo: quitamos "city", "united", etc. solo para comparar. Por eso hay alias para
# los pares que quedarían ambiguos (Man City / Man United, Sheffield United / Weds...).

# Alias: nombre normalizado de otras fuentes -> nombre de football-data
ALIASES = {
    "man utd": "Man United", "manchester united": "Man United", "man united": "Man United",
    "manchester city": "Man City", "man city": "Man City",
    "spurs": "Tottenham", "tottenham hotspur": "Tottenham",
    "wolverhampton wanderers": "Wolves", "wolverhampton": "Wolves",
    "west bromwich albion": "West Brom", "queens park rangers": "QPR",
    "preston north end": "Preston", "sheffield wednesday": "Sheffield Weds",
    "sheffield united": "Sheffield United", "west ham united": "West Ham", "west ham": "West Ham",
    "nottingham forest": "Nott'm Forest", "newcastle united": "Newcastle",
    "leeds united": "Leeds", "brighton hove albion": "Brighton",
    # España
    "atletico madrid": "Ath Madrid", "atletico de madrid": "Ath Madrid", "atleti": "Ath Madrid",
    "athletic club": "Ath Bilbao", "athletic bilbao": "Ath Bilbao",
    "real betis": "Betis", "real sociedad": "Sociedad", "rayo vallecano": "Vallecano",
    "rcd espanyol barcelona": "Espanol", "rcd espanyol de barcelona": "Espanol", "espanyol barcelona": "Espanol", "espanyol": "Espanol", "r racing": "Santander",
    "racing santander": "Santander", "deportivo": "La Coruna", "deportivo la coruna": "La Coruna",
    "deportivo alaves": "Alaves", "barcelona": "Barcelona",
    # Italia
    "internazionale": "Inter", "inter milan": "Inter", "inter": "Inter", "milan": "Milan",
    # Alemania
    "bayern munchen": "Bayern Munich", "bayern": "Bayern Munich", "b dortmund": "Dortmund",
    "borussia dortmund": "Dortmund", "bayer leverkusen": "Leverkusen", "koln": "FC Koln",
    "eintracht frankfurt": "Ein Frankfurt", "frankfurt": "Ein Frankfurt",
    "borussia monchengladbach": "M'gladbach", "mainz": "Mainz", "rb leipzig": "RB Leipzig",
    "leipzig": "RB Leipzig", "hamburger": "Hamburg", "sport freiburg": "Freiburg",
    "schalke": "Schalke 04", "paderborn": "Paderborn", "werder bremen": "Werder Bremen",
    # Francia
    "paris saint germain": "Paris SG", "paris": "Paris SG", "psg": "Paris SG", "paris fc": "Paris FC",
    "marseille": "Marseille", "lyonnais": "Lyon", "lyon": "Lyon", "havre": "Le Havre",
    "brestois": "Brest", "strasbourg alsace": "Strasbourg", "rennais": "Rennes", "troyes": "Troyes",
    "angers": "Angers", "lille": "Lille", "le mans": "Le Mans",
    # Países Bajos
    "psv": "PSV Eindhoven", "az": "AZ Alkmaar", "n e c nijmegen": "Nijmegen", "n e c": "Nijmegen",
    "nec": "Nijmegen", "fortuna sittard": "For Sittard", "ado den haag": "Den Haag",
    "pec zwolle": "Zwolle", "excelsior rotterdam": "Excelsior", "cambuur": "Cambuur",
    # Turquía
    "istanbul basaksehir": "Buyuksehyr", "basaksehir": "Buyuksehyr", "caykur rizespor": "Rizespor",
    "goztepe": "Goztep",
    # Escocia
    "heart midlothian": "Hearts", "heart of midlothian": "Hearts", "st mirren": "St Mirren",
    "st johnstone": "St Johnstone",
    # Portugal
    "sporting cp": "Sp Lisbon", "sporting": "Sp Lisbon", "braga": "Sp Braga", "sc braga": "Sp Braga",
    "vitoria": "Guimaraes", "vitoria sc": "Guimaraes", "vitoria guimaraes": "Guimaraes",
    "estoril praia": "Estoril", "estrela amadora": "Estrela", "academico": "Academico Viseu",
    "maritimo m": "Maritimo", "benfica": "Benfica", "porto": "Porto",
    # Bélgica
    "union sg": "St. Gilloise", "union saint gilloise": "St. Gilloise", "sint truidense": "St Truiden",
    # Grecia
    "aek athens": "AEK", "olympiacos": "Olympiakos",
    # Otros europeos
    "bodo glimt": "Bodo/Glimt", "copenhagen": "FC Copenhagen", "malmo": "Malmo FF",
    "rapid": "SK Rapid", "sk rapid": "SK Rapid", "red bull salzburg": "Salzburg",
    # Liga MX (nombres de The Odds API / otras fuentes -> football-data)
    "tigres uanl": "U.A.N.L.- Tigres", "tigres": "U.A.N.L.- Tigres", "uanl": "U.A.N.L.- Tigres",
    "pumas unam": "U.N.A.M.- Pumas", "pumas": "U.N.A.M.- Pumas", "unam": "U.N.A.M.- Pumas",
    "guadalajara": "Guadalajara Chivas", "chivas": "Guadalajara Chivas", "cd guadalajara": "Guadalajara Chivas",
    "atletico san luis": "Atl. San Luis", "san luis": "Atl. San Luis", "leon": "Club Leon",
    "tijuana": "Club Tijuana", "club tijuana": "Club Tijuana", "america": "Club America",
    "club america": "Club America", "mazatlan": "Mazatlan FC", "fc juarez": "Juarez",
    "santos": "Santos Laguna", "queretaro": "Queretaro",
    # Nombres en inglés de The Odds API (Europa)
    "inter milan": "Inter", "sporting lisbon": "Sp Lisbon", "bayern munich": "Bayern Munich",
    "olympiakos": "Olympiakos", "olympiacos piraeus": "Olympiakos", "fc copenhagen": "FC Copenhagen",
    "brighton and hove albion": "Brighton", "wolverhampton": "Wolves", "nottingham": "Nott'm Forest",
    # MLS
    "st louis": "St. Louis City", "atlanta": "Atlanta Utd", "d c": "DC United", "dc": "DC United",
    "red bull new york": "New York Red Bulls", "new york": "New York Red Bulls",
    "new york city": "New York City", "new york city football club": "New York City", "nycfc": "New York City", "los angeles": "Los Angeles FC", "lafc": "Los Angeles FC",
    "la galaxy": "Los Angeles Galaxy", "la": "Los Angeles Galaxy", "montreal": "CF Montreal",
    "miami": "Inter Miami", "inter miami": "Inter Miami", "salt lake": "Real Salt Lake",
    "kansas city": "Sporting Kansas City", "chicago": "Chicago Fire", "houston": "Houston Dynamo",
    "minnesota": "Minnesota United", "seattle": "Seattle Sounders", "vancouver": "Vancouver Whitecaps",
    "colorado": "Colorado Rapids", "columbus": "Columbus Crew", "portland": "Portland Timbers",
    "new england": "New England Revolution", "philadelphia": "Philadelphia Union",
    "orlando": "Orlando City", "san jose": "San Jose Earthquakes", "dallas": "FC Dallas",
    "cincinnati": "FC Cincinnati", "nashville": "Nashville SC", "austin": "Austin FC",
    "toronto": "Toronto FC", "charlotte": "Charlotte", "san diego": "San Diego FC",
}


def normalize(name: str) -> str:
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode()
    s = re.sub(r"[^a-z0-9 ]", " ", s.lower())
    return " ".join(s.split())


def _key(name: str) -> str:
    toks = [t for t in normalize(name).split() if t not in _STOP]
    return " ".join(toks)


def match_team(name: str, candidates: list[str], strict: bool = False) -> str | None:
    """Traduce `name` al nombre equivalente dentro de `candidates` (o None).

    strict=True desactiva la regla de contención y endurece el parecido de texto.
    Se usa en copas europeas, donde "AEK Larnaca" (Chipre) NO es "AEK" (Atenas)
    e "Inter Escaldes" (Andorra) NO es el Inter.
    """
    if not candidates:
        return None
    cands = list(dict.fromkeys(candidates))
    if name in cands:
        return name
    n = normalize(name)
    k = _key(name)
    # 1. alias (probando el nombre completo y la versión sin palabras comunes)
    for probe in (n, k):
        target = ALIASES.get(probe)
        if target and target in cands:
            return target
    # 2. igualdad normalizada
    by_norm = {normalize(c): c for c in cands}
    if n in by_norm:
        return by_norm[n]
    by_key: dict[str, list[str]] = {}
    for c in cands:
        by_key.setdefault(_key(c), []).append(c)
    if k and len(by_key.get(k, [])) == 1:
        return by_key[k][0]
    # 3. contención de palabras
    kt = set(k.split())
    if kt and not strict:
        hits = [c for c in cands if (ct := set(_key(c).split())) and (ct <= kt or kt <= ct)]
        if len(hits) == 1:
            return hits[0]
    # 4. parecido de texto
    close = difflib.get_close_matches(k or n, list(by_key), n=2, cutoff=0.9 if strict else 0.8)
    if len(close) >= 1 and len(by_key[close[0]]) == 1:
        if len(close) == 1 or difflib.SequenceMatcher(None, k, close[0]).ratio() - difflib.SequenceMatcher(None, k, close[1]).ratio() > 0.05:
            return by_key[close[0]][0]
    return None


def unify_spellings(df: pd.DataFrame) -> pd.DataFrame:
    """football-data a veces escribe el mismo equipo de dos formas ("Nott'm Forest" / "Nottm Forest").

    Agrupa nombres que normalizados (sin puntuación ni espacios) son iguales y usa la
    grafía más frecuente, para que el modelo no los trate como dos equipos distintos.
    """
    names = pd.concat([df["home"], df["away"]])
    counts = names.value_counts()
    squash = {n: normalize(n).replace(" ", "") for n in counts.index}
    best: dict[str, str] = {}
    for n in counts.index:  # ordenados de más a menos frecuente
        best.setdefault(squash[n], n)
    mapping = {n: best[squash[n]] for n in counts.index if best[squash[n]] != n}
    if not mapping:
        return df
    return df.assign(home=df["home"].replace(mapping), away=df["away"].replace(mapping))
