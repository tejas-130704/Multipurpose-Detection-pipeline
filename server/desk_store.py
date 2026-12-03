"""SQLite daily analytics store (additive upserts + CSV export) and JSON area layout persistence for Employee mode."""
import csv
import io
import json
import os
import sqlite3
import threading
from pipelines.desk.zones import validate_areas
from .sources import mask_url


def source_key(source, value):
    if source == "camera":
        return f"camera:{int(value)}"
    if source == "rtsp":
        return mask_url(str(value).strip())
    if source == "video":
        return f"video:{os.path.basename(str(value))}"
    return f"{source}:{value}"


class DeskStore:
    def __init__(self, data_dir=None):
        self.dir = data_dir or os.environ.get("UI_DATA_DIR", "data")
        os.makedirs(self.dir, exist_ok=True)
        self.layout_path = os.path.join(self.dir, "desk_layouts.json")
        self.lock = threading.Lock()
        self.db = sqlite3.connect(os.path.join(self.dir, "desk.db"), check_same_thread=False)
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS desk_days(day TEXT PRIMARY KEY, observed_s REAL NOT NULL DEFAULT 0)"
        )
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS desk_daily("
            "day TEXT NOT NULL, zone_id TEXT NOT NULL, name TEXT NOT NULL, "
            "present_s REAL NOT NULL DEFAULT 0, working_s REAL NOT NULL DEFAULT 0, "
            "idle_s REAL NOT NULL DEFAULT 0, unverified_s REAL NOT NULL DEFAULT 0, "
            "vacant_s REAL NOT NULL DEFAULT 0, entries INTEGER NOT NULL DEFAULT 0, "
            "idle_episodes INTEGER NOT NULL DEFAULT 0, longest_idle_s REAL NOT NULL DEFAULT 0, "
            "first_seen REAL, last_seen REAL, PRIMARY KEY (day, zone_id))"
        )
        self.db.commit()

    # ---- layouts -------------------------------------------------------------------------------------------
    def _read_layouts(self):
        if not os.path.isfile(self.layout_path):
            return {}
        try:
            with open(self.layout_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def get_layout(self, key):
        with self.lock:
            entry = self._read_layouts().get(str(key), {})
        return {"areas": entry.get("areas") or [], "settings": entry.get("settings") or {}}

    def save_layout(self, key, areas, settings=None):
        clean_areas = validate_areas(areas or [])
        with self.lock:
            all_layouts = self._read_layouts()
            prev = all_layouts.get(str(key), {})
            all_layouts[str(key)] = {
                "areas": clean_areas,
                "settings": settings if isinstance(settings, dict) else prev.get("settings") or {},
            }
            tmp = self.layout_path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(all_layouts, f, indent=2)
            os.replace(tmp, self.layout_path)
        return all_layouts[str(key)]

    # ---- daily totals --------------------------------------------------------------------------------------
    def upsert_delta(self, day, observed_delta, zone_deltas):
        if not day:
            return
        with self.lock:
            self.db.execute(
                "INSERT INTO desk_days(day, observed_s) VALUES(?, ?) "
                "ON CONFLICT(day) DO UPDATE SET observed_s = observed_s + excluded.observed_s",
                (day, float(observed_delta)),
            )
            for z in zone_deltas:
                self.db.execute(
                    "INSERT INTO desk_daily(day, zone_id, name, present_s, working_s, idle_s, unverified_s, vacant_s, "
                    "entries, idle_episodes, longest_idle_s, first_seen, last_seen) "
                    "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?) "
                    "ON CONFLICT(day, zone_id) DO UPDATE SET "
                    "name = excluded.name, "
                    "present_s = present_s + excluded.present_s, "
                    "working_s = working_s + excluded.working_s, "
                    "idle_s = idle_s + excluded.idle_s, "
                    "unverified_s = unverified_s + excluded.unverified_s, "
                    "vacant_s = vacant_s + excluded.vacant_s, "
                    "entries = entries + excluded.entries, "
                    "idle_episodes = idle_episodes + excluded.idle_episodes, "
                    "longest_idle_s = MAX(longest_idle_s, excluded.longest_idle_s), "
                    "first_seen = CASE WHEN first_seen IS NULL THEN excluded.first_seen "
                    "  WHEN excluded.first_seen IS NULL THEN first_seen ELSE MIN(first_seen, excluded.first_seen) END, "
                    "last_seen = CASE WHEN last_seen IS NULL THEN excluded.last_seen "
                    "  WHEN excluded.last_seen IS NULL THEN last_seen ELSE MAX(last_seen, excluded.last_seen) END",
                    (
                        day, str(z["id"]), str(z["name"]),
                        float(z["present_s"]), float(z["working_s"]), float(z["idle_s"]),
                        float(z["unverified_s"]), float(z["vacant_s"]),
                        int(z["entries"]), int(z["idle_episodes"]), float(z["longest_idle_s"]),
                        z.get("first_seen"), z.get("last_seen"),
                    ),
                )
            self.db.commit()

    def get_day(self, day):
        with self.lock:
            row = self.db.execute("SELECT observed_s FROM desk_days WHERE day=?", (day,)).fetchone()
            obs = float(row[0]) if row else 0.0
            rows = self.db.execute(
                "SELECT zone_id, name, present_s, working_s, idle_s, unverified_s, vacant_s, "
                "entries, idle_episodes, longest_idle_s, first_seen, last_seen "
                "FROM desk_daily WHERE day=? ORDER BY rowid",
                (day,),
            ).fetchall()
        zones = [{
            "id": r[0], "name": r[1],
            "present_s": round(r[2], 2), "working_s": round(r[3], 2),
            "idle_s": round(r[4], 2), "unverified_s": round(r[5], 2),
            "vacant_s": round(r[6], 2), "entries": r[7],
            "idle_episodes": r[8], "longest_idle_s": round(r[9], 2),
            "first_seen": r[10], "last_seen": r[11],
        } for r in rows]
        return {"day": day, "observed_s": round(obs, 2), "zones": zones}

    def reset_day(self, day):
        with self.lock:
            self.db.execute("DELETE FROM desk_days WHERE day=?", (day,))
            self.db.execute("DELETE FROM desk_daily WHERE day=?", (day,))
            self.db.commit()

    def export_csv(self, day, data=None):
        data = data or self.get_day(day)
        obs = float(data.get("observed_s") or 0.0)
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["day", "zone_id", "name", "observed_s", "present_s", "working_s", "idle_s", "unverified_s",
                    "vacant_s", "utilisation_pct", "entries", "idle_episodes", "longest_idle_s", "first_seen", "last_seen"])
        for z in data.get("zones", []):
            util = round(100.0 * z["working_s"] / obs, 1) if obs > 0 else 0.0
            w.writerow([
                day, z["id"], z["name"], round(obs, 2), z["present_s"], z["working_s"], z["idle_s"],
                z["unverified_s"], z["vacant_s"], util, z["entries"], z["idle_episodes"],
                z["longest_idle_s"], z.get("first_seen") or "", z.get("last_seen") or "",
            ])
        return buf.getvalue()


_STORE = None


def get_store():
    global _STORE
    d = os.environ.get("UI_DATA_DIR", "data")
    if _STORE is None or _STORE.dir != d:
        _STORE = DeskStore(d)
    return _STORE
