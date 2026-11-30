# Approved dashboard UI

User approved the dark dashboard concept on 2026-11-30. This is the implementation baseline, not a screenshot of a running product.

## Layout
- Desktop: fixed left navigation, top toolbar with notifications, theme switch and account menu.
- Navigation: overview, nodes, models, tasks, performance, system administration.
- Overview: four KPI cards (online nodes, CPU cores/threads, memory used/available, tokens/s); performance time series; CPU and memory gauges; cluster health; node table; active model and task cards.
- Node table: status, name, IP, OS, CPU, memory, utilization, latency and actions.
- Model card: name, parameter count, precision, memory requirement and placement. Task card: status, generated tokens, speed and elapsed time.

## Visual direction
Dark navy surfaces, restrained blue accent, green health indicators, purple inference accent, subtle borders, compact typography and consistent spacing. Support light theme and responsive layout. Exact design tokens and Open Design compliance remain to be verified; no claim of formal compliance yet.

## Implementation requirements
Native C++ backend; offline local assets, no external CDN. Reuse existing controller and FP32 compute engine. No fabricated live metrics: disconnected or unknown values must be explicit; demo data must be labeled. The approved concept's illustrative node counts, IPs and throughput are not measured results.

## Acceptance
Implement in dev/cluster-dashboard, PR #56 only. Verify actual browser screenshots, responsive layout, accessibility, API integration and independent CI. Keep M1–M7 roadmap unchanged. The visual concept is approved; production implementation and browser acceptance are pending. This document records the design in text; the generated reference image is not attached to this commit.
