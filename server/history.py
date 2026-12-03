"""History store: annotated JPEG + thumb on disk, row + result JSON in SQLite. Newest first, capped."""
import json, os, sqlite3, threading, time
import cv2

DATA = os.environ.get("UI_DATA_DIR", "data")
HIST, MAX, DAYS = DATA + "/history", int(os.environ.get("HISTORY_MAX", 2000)), float(os.environ.get("HISTORY_DAYS", 7))


def dumps(o):
    return json.dumps(o, default=lambda x: x.item() if hasattr(x, "item") else str(x))


class History:
    def __init__(s):
        os.makedirs(HIST, exist_ok=True)
        s.lock, s.db = threading.Lock(), sqlite3.connect(DATA + "/history.db", check_same_thread=False)
        s.db.execute("CREATE TABLE IF NOT EXISTS h(id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, pipeline TEXT,"
                     " source TEXT, summary TEXT, path TEXT, result TEXT)")

    @staticmethod
    def _row(r, full=False):
        d = {"id": r[0], "ts": r[1], "pipeline": r[2], "source": r[3], "summary": r[4],
             "image": f"/media/{r[5]}.jpg", "thumb": f"/media/{r[5]}_t.jpg"}
        if full:
            d["result"] = json.loads(r[6])
        return d

    def add(s, pipeline, source, summary, image, result):
        day = time.strftime("%Y%m%d")
        os.makedirs(f"{HIST}/{day}", exist_ok=True)
        with s.lock:
            i = s.db.execute("INSERT INTO h(ts,pipeline,source,summary,path,result) VALUES(?,?,?,?,?,?)",
                             (time.time(), pipeline, source, summary, "", dumps(result))).lastrowid
            s.db.execute("UPDATE h SET path=? WHERE id=?", (f"{day}/{i}", i)); s.db.commit()
        cv2.imwrite(f"{HIST}/{day}/{i}.jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
        k = 240 / image.shape[1]
        cv2.imwrite(f"{HIST}/{day}/{i}_t.jpg", cv2.resize(image, None, fx=k, fy=k, interpolation=cv2.INTER_AREA))
        s._trim()
        return s.get(i)

    def list(s, pipeline=None, before=None, limit=50):
        q, a = "SELECT * FROM h WHERE 1", []
        if pipeline: q += " AND pipeline=?"; a.append(pipeline)
        if before: q += " AND id<?"; a.append(before)
        with s.lock:
            return [s._row(r) for r in s.db.execute(q + " ORDER BY id DESC LIMIT ?", (*a, min(int(limit), 200)))]

    def get(s, i):
        with s.lock:
            r = s.db.execute("SELECT * FROM h WHERE id=?", (i,)).fetchone()
        return s._row(r, True) if r else None

    def _drop(s, rows):
        for r in rows:
            for suf in (".jpg", "_t.jpg"):
                try: os.remove(f"{HIST}/{r[5]}{suf}")
                except OSError: pass
            s.db.execute("DELETE FROM h WHERE id=?", (r[0],))
        s.db.commit()

    def _trim(s):
        with s.lock:
            s._drop(s.db.execute("SELECT * FROM h WHERE ts<? OR id NOT IN (SELECT id FROM h ORDER BY id DESC LIMIT ?)",
                                 (time.time() - DAYS * 86400, MAX)).fetchall())

    def delete(s, i=None):
        with s.lock:
            s._drop(s.db.execute("SELECT * FROM h" + (" WHERE id=?" if i else ""), (i,) if i else ()).fetchall())
