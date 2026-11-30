M1 partial: native loopback HTTP, read-only API and static UI smoke tests. CI pending. No cluster integration or WebSocket yet. Previous CI 46439033714 failed because dashboard directory was absent. Next: controller adapter, WebSocket and browser tests. No physical validation.

2026-11-30: CI 46443536023 passed native local-resource API tests (2aacbb9). e7d0a3c binds real host CPU threads, total/available RAM and derived RAM utilization to separate UI panel, polling every five seconds; errors clear stale metrics. Browser execution not yet verified. Cluster totals remain unknown. Production controller adapter and WebSocket pending.

## M1 batch update
CI #55 (46452725323) passed enrollment configuration. Added bounded 16 concurrent authentication sessions, mutex-protected registry, and WebSocket single-snapshot endpoint with browser reconnect and REST fallback. Latest batch CI pending. Persistent push, actual Windows/Linux joint test, browser screenshot and task protocol remain unverified. Fixed IPv4 enrollment selects a dedicated key; not automatic identity discovery.
