<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0f2027,50:203a43,100:2c5364&height=180&section=header&text=RaftLab&fontSize=64&fontColor=ffffff&animation=fadeIn&fontAlignY=38&desc=Raft%20consensus%20%2B%20deterministic%20chaos%20simulator&descAlignY=58&descSize=17" alt="RaftLab"/>

[![Live Demo](https://img.shields.io/badge/▶_Live_Demo-raftlab-34d399?style=for-the-badge)](https://amlakbekaluachule.github.io/raftlab/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/tests-74_passing-brightgreen?style=for-the-badge)](#testing)
[![Dependencies](https://img.shields.io/badge/runtime_deps-none-blue?style=for-the-badge)](#quick-start)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)](#license)

**A from-scratch implementation of the [Raft consensus algorithm](https://raft.github.io/raft.pdf),
a seeded fault-injection simulator that tries to break it, and an invariant
checker that proves it didn't.**

[▶ Live demo](https://amlakbekaluachule.github.io/raftlab/) · [Quick start](#quick-start) ·
[Scenarios](#scenarios) · [How it works](#how-it-works) · [Results](#measured-results) · [Limits](#limits)

</div>

---

## Why

Distributed consensus is where "it works on my machine" goes to die: leaders
crash mid-write, networks partition into split-brain, packets drop, duplicate
and reorder. RaftLab implements Raft faithfully — leader election with the
election restriction, log replication with fast backtracking, the
current-term commit rule, persistent vs. volatile state across restarts — and
then attacks it with a deterministic chaos simulator. Every run replays
bit-for-bit from its seed, and the four safety properties from Figure 3 of
the Raft paper are checked mechanically:

| Invariant | Meaning |
|---|---|
| **Election Safety** | at most one leader per term |
| **Log Matching** | same index + term ⇒ identical log prefixes |
| **State Machine Safety** | no two nodes ever apply different commands at an index |
| **Leader Completeness** | a committed entry is in every future leader's log |

## ▶ Live demo

**https://amlakbekaluachule.github.io/raftlab/** — the same Raft logic ported
to JavaScript: a live cluster ring with animated RPCs, click-to-crash nodes,
one-click partition (watch the minority leader fail to commit), client
writes, per-node log bars colored by term, and invariant lights evaluated
every frame. Clearly a simulation; the Python core is the reference.

## Quick start

No runtime dependencies — Python 3.10+ standard library only.

```bash
git clone https://github.com/amlakbekaluachule/raftlab.git
cd raftlab

python -m raftlab.cli election        # elect a leader, replicate writes
python -m raftlab.cli partition       # split-brain: minority cannot commit
python -m raftlab.cli crash-leader    # successor election + restart catch-up
python -m raftlab.cli packet-loss     # 35% loss, duplication, reordering
python -m raftlab.cli chaos           # randomized crashes/partitions/loss

python -m raftlab.cli chaos --nodes 7 --seed 42   # deterministic replay
```

Use it as a library:

```python
from raftlab import Simulator, set_command

sim = Simulator(cluster_size=5, seed=7)
sim.wait_for_leader()
leader, index = sim.client_write(set_command("greeting", "hello"))
assert sim.wait_committed(index)
sim.partition([[leader], [n.id for n in sim.nodes if n.id != leader]])
sim.run(200)                 # majority elects a new leader; old one is stuck
sim.heal(); sim.run(200)
assert sim.converged() and all(sim.check_invariants().values())
```

## Scenarios

| Scenario | What it proves |
|---|---|
| `election` | randomized timeouts elect exactly one leader; writes replicate to all nodes |
| `partition` | minority leader appends but **never commits**; majority progresses; heal overwrites the uncommitted suffix |
| `crash-leader` | successor elected after a crash; restarted node catches up from persistent state |
| `packet-loss` | 35% drop + 10% duplicate + variable delay still commits every write |
| `chaos` | 1,500 ticks of random crashes/restarts/partitions/loss, then heal + convergence |

Each prints an event timeline, message metrics, final per-node state and the
invariant verdict.

## How it works

```
raftlab/
├── raft.py        # transport-free Raft node: RPCs in, RPCs out
├── simulator.py   # discrete-event clock, faulty network, partitions,
│                  # crash/restart, chaos driver
├── invariants.py  # Figure-3 safety properties over nodes + run history
└── cli.py         # scenario runner
docs/              # live demo (JS port of the same rules)
tests/             # 74 pytest tests
```

Key design decisions:

- **Transport-free core.** `RaftNode` consumes messages/ticks and returns
  messages to send. The simulator owns time and the network, so tests can
  drive nodes directly *and* run full clusters deterministically.
- **One seeded RNG** for election timeouts, delay/drop/duplicate and the
  chaos schedule — `--seed 42` is a perfect replay, which makes failures
  debuggable instead of flaky.
- **Faithful details**: election restriction (§5.4.1), conflict-hint fast
  backtracking (§5.3), leaders only commit current-term entries directly
  and append a no-op on election (§5.4.2), one vote per term, persistent
  term/vote/log vs. volatile commit index and state machine rebuilt by
  replay after restart.
- **Replicated key-value state machine** (`set` / `delete` / `noop`) so
  commit semantics are observable end-to-end, not just log lengths.

## Measured results

Actual runs on this code (Python 3.12):

- **Chaos, 50 seeds** (5 nodes, 1,500 ticks of crashes/partitions/loss each):
  all 50 converged after heal with all four invariants holding; final commit
  index 17–42, ~3.9 successful elections per run, ~8.6s total wall time.
  These 50 seeds run in the default test suite (see Testing).
- **Packet loss**: 10/10 writes committed under 35% drop + 10% duplication
  (161 messages dropped, 36 duplicated along the way).
- **Partition**: minority leader's write stayed uncommitted for the whole
  partition and was overwritten after heal; zero committed data lost.
- **Test suite**: 74 tests, ~10s.

## Testing

```bash
pip install pytest        # or: pip install -r requirements-dev.txt
pytest -q                 # 74 passed
```

Coverage includes elections at cluster sizes 1/3/5/7, deterministic replay,
election restriction unit tests, conflicting-suffix overwrite, minority
cannot commit, no-quorum no-progress, restart persistence, majority-crash
recovery, packet loss, chaos across 50 seeds (plus 3- and 7-node chaos
runs), and every CLI scenario end-to-end.

## Limits

Honest scope — this is a teaching/research implementation, not production:

- No log compaction/snapshotting and no membership changes (fixed 3/5/7-node
  clusters); the log grows unboundedly.
- No real networking, disk persistence, or client session/linearizable-read
  protocol; persistence is modeled in-memory across simulated restarts.
- Single-threaded discrete-event time; no wall-clock or throughput claims.

## References

- Ongaro & Ousterhout, *In Search of an Understandable Consensus Algorithm*,
  USENIX ATC 2014 — [raft.github.io](https://raft.github.io/)
- MIT 6.824 distributed systems labs (design inspiration for the simulator)

## License

MIT

<div align="center">

Built by **Amlakbekalu Achule** · Columbia University, New York

⭐ If this helped you finally *see* Raft work, a star is appreciated.

</div>
