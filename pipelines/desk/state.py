"""Pure deterministic state machine and daily time accounting for Employee (desk) areas."""
import os
from dataclasses import dataclass, field
from datetime import datetime

CAND_FLICKER_S = 0.5            # detector dropout < 0.5 s does not restart engage countdown
GAP_MAX_S = 0.5                 # dt > 0.5 s = stall/reconnect gap -> add no time
CONFIRM = 1                     # valid answers needed to flip working <-> idle


def local_day(ts, tz_name=None):
    tz_name = tz_name if tz_name is not None else os.environ.get("UI_TZ", "")
    if tz_name:
        from zoneinfo import ZoneInfo
        return datetime.fromtimestamp(ts, ZoneInfo(tz_name)).strftime("%Y-%m-%d")
    return datetime.fromtimestamp(ts).astimezone().strftime("%Y-%m-%d")


@dataclass
class AreaState:
    id: str
    name: str
    status: str = "VACANT"                      # VACANT | ENGAGED
    owner_track_id: int | None = None
    owner_epoch: int = 0
    cand_since: float | None = None
    cand_lost_since: float | None = None
    no_cand_since: float | None = None
    work_state: str = "checking"                # checking | working | idle | unverified
    last_check_req: float | None = None
    last_valid_ans: float | None = None
    idle_since: float | None = None
    current_idle_s: float = 0.0
    # Daily counters
    present_s: float = 0.0
    working_s: float = 0.0
    idle_s: float = 0.0
    unverified_s: float = 0.0
    vacant_s: float = 0.0
    entries: int = 0
    idle_episodes: int = 0
    longest_idle_s: float = 0.0
    first_seen: float | None = None
    last_seen: float | None = None
    # Pending delta baseline (for additive DB upserts)
    _f_present_s: float = field(default=0.0, repr=False)
    _f_working_s: float = field(default=0.0, repr=False)
    _f_idle_s: float = field(default=0.0, repr=False)
    _f_unverified_s: float = field(default=0.0, repr=False)
    _f_vacant_s: float = field(default=0.0, repr=False)
    _f_entries: int = field(default=0, repr=False)
    _f_idle_episodes: int = field(default=0, repr=False)

    def reset_daily(self):
        self.present_s = self.working_s = self.idle_s = self.unverified_s = self.vacant_s = 0.0
        self.entries = self.idle_episodes = 0
        self.longest_idle_s = 0.0
        self.first_seen = self.last_seen = None
        self._f_present_s = self._f_working_s = self._f_idle_s = self._f_unverified_s = self._f_vacant_s = 0.0
        self._f_entries = self._f_idle_episodes = 0

    def peek_delta(self):
        return {
            "id": self.id, "name": self.name,
            "present_s": self.present_s - self._f_present_s,
            "working_s": self.working_s - self._f_working_s,
            "idle_s": self.idle_s - self._f_idle_s,
            "unverified_s": self.unverified_s - self._f_unverified_s,
            "vacant_s": self.vacant_s - self._f_vacant_s,
            "entries": self.entries - self._f_entries,
            "idle_episodes": self.idle_episodes - self._f_idle_episodes,
            "longest_idle_s": self.longest_idle_s,
            "first_seen": self.first_seen, "last_seen": self.last_seen,
        }

    def take_delta(self):
        d = self.peek_delta()
        self._f_present_s, self._f_working_s = self.present_s, self.working_s
        self._f_idle_s, self._f_unverified_s = self.idle_s, self.unverified_s
        self._f_vacant_s = self.vacant_s
        self._f_entries, self._f_idle_episodes = self.entries, self.idle_episodes
        return d

    def to_dict(self):
        return {
            "id": self.id, "name": self.name, "state": self.status.lower(),
            "present_s": round(self.present_s, 2), "working_s": round(self.working_s, 2),
            "idle_s": round(self.idle_s, 2), "unverified_s": round(self.unverified_s, 2),
            "vacant_s": round(self.vacant_s, 2), "entries": self.entries,
            "idle_episodes": self.idle_episodes, "longest_idle_s": round(self.longest_idle_s, 2),
            "first_seen": self.first_seen, "last_seen": self.last_seen,
        }


class DeskState:
    def __init__(self, areas=(), tz_name=None):
        self.tz_name = tz_name
        self.day = None
        self.last_tick = None
        self.observed_s = 0.0
        self._f_observed_s = 0.0
        self.zones = {}
        self.sync_areas(areas)

    def sync_areas(self, areas):
        keep = {}
        for a in areas:
            aid, name = str(a["id"]), str(a["name"])
            if aid in self.zones:
                z = self.zones[aid]
                z.name = name
                keep[aid] = z
            else:
                keep[aid] = AreaState(id=aid, name=name)
        self.zones = keep

    def peek_delta(self):
        if self.day is None:
            return None
        return self.day, self.observed_s - self._f_observed_s, [z.peek_delta() for z in self.zones.values()]

    def take_delta(self):
        if self.day is None:
            return None
        obs = self.observed_s - self._f_observed_s
        self._f_observed_s = self.observed_s
        return self.day, obs, [z.take_delta() for z in self.zones.values()]

    def reset_day_counters(self):
        self.observed_s = self._f_observed_s = 0.0
        for z in self.zones.values():
            z.reset_daily()

    def step(self, now, assignments, engage_s=2.0, leave_s=3.0, check_s=2.0):
        """Advance area states, safety timeouts, idle timers, and time accounting for one tick.
        Returns (prev_day_delta_or_None, checks_needed: list[(area_id, epoch, track)])."""
        flushed = None
        day = local_day(now, self.tz_name)
        if self.day is not None and day != self.day:
            flushed = self.take_delta()
            self.reset_day_counters()
        self.day = day

        dt = (now - self.last_tick) if self.last_tick is not None else 0.0
        self.last_tick = now
        if dt <= 0.0 or dt > GAP_MAX_S:
            dt = 0.0

        if dt > 0.0:
            self.observed_s += dt
            for z in self.zones.values():
                if z.status == "VACANT":
                    z.vacant_s += dt
                else:
                    z.present_s += dt
                    if z.work_state == "working":
                        z.working_s += dt
                    elif z.work_state == "idle":
                        z.idle_s += dt
                    else:
                        z.unverified_s += dt

        safety_s = max(10.0, 4.0 * float(check_s))
        checks = []
        for aid, z in self.zones.items():
            cand = assignments.get(aid)
            cid = (cand["id"] if isinstance(cand, dict) else cand.id) if cand is not None else None
            if z.status == "VACANT":
                if cand is not None:
                    z.cand_lost_since = None
                    if z.cand_since is None:
                        z.cand_since = now
                    if now - z.cand_since >= engage_s:
                        z.status = "ENGAGED"
                        z.owner_track_id = cid
                        z.owner_epoch += 1
                        z.work_state = "checking"
                        z.last_valid_ans = now
                        z.last_check_req = None
                        z.idle_since = None
                        z.current_idle_s = 0.0
                        z.no_cand_since = None
                        z.entries += 1
                        z.first_seen = z.first_seen or now
                        z.last_seen = now
                        checks.append((aid, z.owner_epoch, cand))
                elif z.cand_since is not None:
                    if z.cand_lost_since is None:
                        z.cand_lost_since = now
                    if now - z.cand_lost_since >= CAND_FLICKER_S:
                        z.cand_since = z.cand_lost_since = None
            else:
                if cand is not None:
                    z.owner_track_id = cid
                    z.no_cand_since = None
                    z.first_seen = z.first_seen or now
                    z.last_seen = now
                else:
                    if z.no_cand_since is None:
                        z.no_cand_since = now
                    if now - z.no_cand_since >= leave_s:
                        z.status = "VACANT"
                        z.owner_track_id = None
                        z.cand_since = z.cand_lost_since = z.no_cand_since = None
                        z.work_state = "checking"
                        z.last_check_req = z.last_valid_ans = None
                        z.idle_since = None
                        z.current_idle_s = 0.0
                        continue

                if z.last_valid_ans is not None and (now - z.last_valid_ans) >= safety_s:
                    if z.work_state != "unverified":
                        z.work_state = "unverified"
                        z.idle_since = None
                        z.current_idle_s = 0.0

                if z.work_state == "idle" and z.idle_since is not None:
                    z.current_idle_s = max(0.0, now - z.idle_since)
                    if z.current_idle_s > z.longest_idle_s:
                        z.longest_idle_s = z.current_idle_s

                if cand is not None and (z.last_check_req is None or (now - z.last_check_req) >= check_s):
                    checks.append((aid, z.owner_epoch, cand))

        return flushed, checks

    def mark_check_sent(self, area_id, now):
        z = self.zones.get(area_id)
        if z is not None:
            z.last_check_req = now

    def apply_vlm(self, area_id, epoch, working, now):
        """Apply a VLM result (True / False / None). Stale or None answers leave state/colour unchanged."""
        z = self.zones.get(area_id)
        if z is None or z.status != "ENGAGED" or epoch != z.owner_epoch:
            return False
        if working is True:
            z.work_state = "working"
            z.last_valid_ans = now
            z.idle_since = None
            z.current_idle_s = 0.0
            return True
        if working is False:
            if z.work_state != "idle":
                z.idle_episodes += 1
                z.idle_since = now
            z.work_state = "idle"
            z.last_valid_ans = now
            z.current_idle_s = max(0.0, now - z.idle_since)
            if z.current_idle_s > z.longest_idle_s:
                z.longest_idle_s = z.current_idle_s
            return True
        return False

    def build_meta(self, norm_tracks, assignments):
        """Build frame header metadata (normalised 0..1 coordinates)."""
        owner_to_area = {}
        for aid, tr in assignments.items():
            tid = tr["id"] if isinstance(tr, dict) else tr.id
            z = self.zones.get(aid)
            if z is not None and z.status == "ENGAGED":
                owner_to_area[tid] = z

        persons = []
        for t in norm_tracks:
            tid = t["id"] if isinstance(t, dict) else t.id
            bb = t["bbox"] if isinstance(t, dict) else t.bbox
            z = owner_to_area.get(tid)
            if z is not None:
                persons.append({
                    "id": tid, "bbox": [round(float(v), 4) for v in bb],
                    "area": z.id, "state": z.work_state,
                    "timer": round(z.current_idle_s, 1) if z.work_state == "idle" else None,
                })
            else:
                persons.append({
                    "id": tid, "bbox": [round(float(v), 4) for v in bb],
                    "area": None, "state": "visitor", "timer": None,
                })
        areas = [{"id": z.id, "state": "engaged" if z.status == "ENGAGED" else "vacant"} for z in self.zones.values()]
        return {"persons": persons, "areas": areas}
