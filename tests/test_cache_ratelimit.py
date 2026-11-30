from app.cache import TTLCache
from app.ratelimit import TokenBucketLimiter


class FakeClock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


def test_cache_hit_and_expiry():
    clock = FakeClock()
    c = TTLCache(maxsize=10, ttl_s=5, clock=clock)
    c.set("a", 1)
    assert c.get("a") == 1
    clock.t = 6
    assert c.get("a") is None
    assert c.hits == 1 and c.misses == 1


def test_cache_evicts_least_recently_used():
    c = TTLCache(maxsize=2, ttl_s=60)
    c.set("a", 1)
    c.set("b", 2)
    c.get("a")  # a is now most recent
    c.set("c", 3)
    assert c.get("b") is None
    assert c.get("a") == 1 and c.get("c") == 3


def test_rate_limiter_burst_then_refill():
    clock = FakeClock()
    rl = TokenBucketLimiter(rate_per_s=2, burst=3, clock=clock)
    assert [rl.allow("k")[0] for _ in range(4)] == [True, True, True, False]
    ok, retry = rl.allow("k")
    assert not ok and retry > 0
    clock.t = 1.0  # +2 tokens
    assert rl.allow("k")[0] and rl.allow("k")[0]
    assert not rl.allow("k")[0]


def test_rate_limiter_is_per_key():
    rl = TokenBucketLimiter(rate_per_s=0, burst=1)
    assert rl.allow("a")[0]
    assert not rl.allow("a")[0]
    assert rl.allow("b")[0]
