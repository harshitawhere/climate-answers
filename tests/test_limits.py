from datetime import datetime, timezone

from app.limits import MemoryStore, check_and_count

T = datetime(2026, 12, 1, 10, 15, tzinfo=timezone.utc)


def test_ip_cap_blocks_eleventh_in_hour():
    store = MemoryStore()
    results = [check_and_count(store, "1.2.3.4", T, ip_cap=10, daily_cap=100) for _ in range(11)]
    assert all(r.allowed for r in results[:10])
    assert results[10].allowed is False and results[10].reason == "ip"
    assert results[10].retry_after_s == 45 * 60
    assert check_and_count(store, "5.6.7.8", T, ip_cap=10, daily_cap=100).allowed


def test_daily_cap_blocks_globally():
    store = MemoryStore()
    for i in range(3):
        assert check_and_count(store, f"ip{i}", T, ip_cap=10, daily_cap=3).allowed
    r = check_and_count(store, "fresh-ip", T, ip_cap=10, daily_cap=3)
    assert r.allowed is False and r.reason == "daily"
    assert r.retry_after_s == (13 * 60 + 45) * 60  # until midnight UTC


def test_new_hour_resets_ip():
    store = MemoryStore()
    for _ in range(10):
        check_and_count(store, "1.2.3.4", T, ip_cap=10, daily_cap=100)
    later = T.replace(hour=11, minute=1)
    assert check_and_count(store, "1.2.3.4", later, ip_cap=10, daily_cap=100).allowed


def test_ip_rejected_requests_do_not_spend_daily_cap():
    store = MemoryStore()
    for _ in range(50):
        check_and_count(store, "1.2.3.4", T, ip_cap=10, daily_cap=20)
    assert check_and_count(store, "fresh-ip", T, ip_cap=10, daily_cap=20).allowed
