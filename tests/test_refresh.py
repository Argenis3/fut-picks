import os
import time

from futpicks import data


def _touch(path, age_hours=0.0):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("x")
    t = time.time() - age_hours * 3600
    os.utime(path, (t, t))


def test_forget_downloads(tmp_path, monkeypatch):
    raw, api = tmp_path / "raw", tmp_path / "api"
    monkeypatch.setattr(data, "RAW_DIR", raw)
    monkeypatch.setattr(data, "DATA_DIR", tmp_path)
    sc = data.season_code(data.current_season_start())
    _touch(raw / "cal_epl_2026.json")
    _touch(raw / "fixtures_main.csv")
    _touch(raw / f"E0_{sc}.csv")
    _touch(raw / "E0_2223.csv")            # temporada cerrada: nunca se borra
    _touch(api / "odds_CL.json", 3)        # cuotas viejas: se borran
    _touch(api / "odds_MEX.json", 0.1)     # recién bajadas: se respetan (créditos)
    _touch(api / "odds_api_credits.json", 5)

    assert data.forget_downloads() == 3
    left = {p.name for p in tmp_path.rglob("*") if p.is_file()}
    assert left == {f"E0_{sc}.csv", "E0_2223.csv", "odds_MEX.json", "odds_api_credits.json"}

    assert data.forget_downloads(history=True) == 1
    assert not (raw / f"E0_{sc}.csv").exists() and (raw / "E0_2223.csv").exists()
