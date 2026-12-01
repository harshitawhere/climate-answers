"""Fixed-window rate limits, counted in Postgres so no extra service is needed."""

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Literal


@dataclass(frozen=True)
class LimitResult:
    allowed: bool
    reason: Literal["ip", "daily"] | None
    retry_after_s: int


class MemoryStore:
    def __init__(self):
        self.counts: dict[str, int] = {}

    def incr(self, key: str, ttl_s: int) -> int:
        self.counts[key] = self.counts.get(key, 0) + 1
        return self.counts[key]


class PostgresStore:
    SQL = """
        insert into rate_counters (key, count, expires_at) values (%(key)s, 1, now() + make_interval(secs => %(ttl)s))
        on conflict (key) do update set
          count = case when rate_counters.expires_at < now() then 1 else rate_counters.count + 1 end,
          expires_at = case when rate_counters.expires_at < now() then excluded.expires_at else rate_counters.expires_at end
        returning count"""

    def __init__(self, conn):
        self.conn = conn

    def incr(self, key: str, ttl_s: int) -> int:
        with self.conn.cursor() as cur:
            cur.execute(self.SQL, {"key": key, "ttl": ttl_s})
            count = cur.fetchone()[0]
        self.conn.commit()
        return count


def check_and_count(store, ip: str, now: datetime, ip_cap: int, daily_cap: int) -> LimitResult:
    # Per-IP first, so one client hammering the API can't use up everyone's daily allowance.
    if store.incr(f"ip:{ip}:{now:%Y%m%d%H}", 3600) > ip_cap:
        next_hour = (now + timedelta(hours=1)).replace(minute=0, second=0, microsecond=0)
        return LimitResult(False, "ip", int((next_hour - now).total_seconds()))
    if store.incr(f"day:{now:%Y%m%d}", 86400) > daily_cap:
        midnight = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
        return LimitResult(False, "daily", int((midnight - now).total_seconds()))
    return LimitResult(True, None, 0)
