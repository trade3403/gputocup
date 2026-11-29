# Round 4 upstream mechanism notes

Reviewed exact source blobs (not copied):
- [Gloo TCP pair](https://github.com/pytorch/gloo/blob/main/gloo/transport/tcp/pair.cc), blob 981ec9d8bbf4dd411f2bebd334129f19413106e3: line 308 uses writev; lines 699–710 handle EPOLLOUT and remove write interest when queue drains. Inspiration: isolate I/O ownership and pending work. No writev on TLS socket in this change.
- [Open MPI reduce](https://github.com/open-mpi/ompi/blob/main/ompi/mca/coll/base/coll_base_reduce.c), blob e0ecf1a9c4eb5d9dc57daba625a0e3c8355a4e9a: lines 252–336 bound outstanding sends, wait and reuse request slots. Inspiration: fixed outstanding window and backpressure.
- [UCX endpoint](https://github.com/openucx/ucx/blob/master/src/ucp/core/ucp_ep.c), blob 61dd2d13bec712f6a78a7937561e1ad8fca2a5db: function ucp_ep_config_calc_rndv_thresh and its call sites. Inspiration: choose a schedule from costs and budget rather than hardcoding always-on pipeline. This is NOT UCX eager/rendezvous implementation.

Independent Python implementation uses existing authenticated ReuseChannel, immutable payloads, one I/O owner, at most two pending payloads, and byte-budget admission. Depth 1/2 fixed A/B, suggested depth reported from measured timings only (not applied to benchmark or production). Synthetic SHAKE compute overlaps send/receive of previous independent message. Not an MPI collective, zero-copy, multiple network rails, actual model execution, or physical LAN test. No upstream code copied; upstream integration/licenses still separate.
