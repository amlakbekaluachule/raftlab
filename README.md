<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0f2027,50:203a43,100:2c5364&height=180&section=header&text=RaftLab&fontSize=64&fontColor=ffffff&animation=fadeIn&fontAlignY=38&desc=Raft%20consensus%20%2B%20deterministic%20chaos%20simulator&descAlignY=58&descSize=17" alt="RaftLab"/>

[![Live Demo](https://img.shields.io/badge/▶_Live_Demo-raftlab-34d399?style=for-the-badge)](https://amlakbekaluachule.github.io/raftlab/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/tests-381_passing-brightgreen?style=for-the-badge)](#testing)
[![Dependencies](https://img.shields.io/badge/runtime_deps-none-blue?style=for-the-badge)](#quick-start)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)](#license)

**A from-scratch implementation of the [Raft consensus algorithm](https://raft.github.io/raft.pdf)
— including joint-consensus membership changes, snapshotting, PreVote,
CheckQuorum, linearizable reads, client sessions with exactly-once
semantics, and learner nodes — attacked by a seeded fault-injection
simulator, with a mechanical invariant checker watching the servers and
a Jepsen-style linearizability checker watching the clients.**

[▶ Live demo](https://amlakbekaluachule.github.io/raftlab/) · [Quick start](#quick-start) ·
[Scenarios](#scenarios) · [Advanced features](#advanced-features) · [Results](RESULTS.md) · [Limits](#limits)

</div>

---

## Why

Distributed consensus is where "it works on my machine" goes to die: leaders
crash mid-write, networks partition into split-brain, packets drop, duplicate
and reorder, and clocks disagree about what time it is. RaftLab implements
Raft faithfully — leader election with the election restriction, log
replication with fast backtracking, the current-term commit rule, persistent
vs. volatile state across restarts — plus the major extensions from
Ongaro's dissertation, and then attacks the result with a deterministic
chaos simulator. Every run replays bit-for-bit from its seed, and the five
safety properties from Figure 3 of the Raft paper are checked mechanically:

| Invariant | Meaning |
|---|---|
| **Election Safety** | at most one leader per term |
| **Leader Append-Only** | a leader never overwrites or deletes entries in its own log |
| **Log Matching** | same index + term ⇒ identical log prefixes |
| **State Machine Safety** | no two nodes ever apply different commands at an index |
| **Leader Completeness** | a committed entry is in every future leader's log |

Passing tests are *evidence*, not proof — so the suite also includes
deliberately broken **mutant** implementations (see
[Mutation demos](#mutation-demos-the-checker-has-teeth)) demonstrating that
the checker actually catches violations when a safety rule is removed.

## ▶ Live demo

**https://amlakbekaluachule.github.io/raftlab/** — the core Raft protocol
ported to JavaScript: a live cluster ring with animated RPCs,
click-to-crash nodes, one-click partition (watch the minority leader fail
to commit), client writes, per-node log bars colored by term, and invariant
lights evaluated every frame. Clearly a simulation; the Python core —
including the advanced features below, which the demo does not port — is
the reference.

## Quick start

No runtime dependencies — Python 3.10+ standard library only.

```bash
git clone https://github.com/amlakbekaluachule/raftlab.git
cd raftlab

python -m raftlab.cli election        # elect a leader, replicate writes
python -m raftlab.cli partition       # split-brain: minority cannot commit
python -m raftlab.cli crash-leader    # successor election + restart catch-up
python -m raftlab.cli packet-loss     # 35% loss, duplication, reordering
python -m raftlab.cli reconfigure     # joint consensus: grow 3 -> 5, shrink back
python -m raftlab.cli snapshot        # compaction + chunked InstallSnapshot
python -m raftlab.cli reads           # ReadIndex vs an isolated stale leader
python -m raftlab.cli chaos           # randomized crashes/partitions/loss

python -m raftlab.cli chaos --nodes 7 --seed 42     # deterministic replay
python -m raftlab.cli report --seeds 150 --out RESULTS.md   # full sweep + mutants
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

| Scenario | What it shows |
|---|---|
| `election` | randomized timeouts elect exactly one leader; writes replicate to all nodes |
| `partition` | minority leader appends but **never commits**; majority progresses; heal overwrites the uncommitted suffix |
| `crash-leader` | successor elected after a crash; restarted node catches up from persistent state |
| `packet-loss` | 35% drop + 10% duplicate + variable delay still commits every write |
| `reconfigure` | joint consensus grows a 3-node cluster to 5, then shrinks it to 2 — writes commit throughout, removed servers go quiet |
| `snapshot` | logs compact past a threshold; a wiped follower catches up through chunked InstallSnapshot |
| `reads` | a partitioned leader's linearizable reads are rejected once it loses quorum; the new leader serves the fresh value |
| `chaos` | 1,500 ticks of random crashes/restarts/partitions/loss/delays, then heal + convergence |
| `report` | runs the full chaos sweep plus the mutant demos and writes a Markdown results table ([RESULTS.md](RESULTS.md)) |

Each prints an event timeline, message metrics, final per-node state and the
invariant verdict.

## Advanced features

Beyond the Raft paper's core protocol:

- **Joint-consensus membership changes** (§4.2 of the dissertation).
  Configuration changes are replicated as log entries: first a joint
  `C_old,new` entry that requires a majority of *both* configurations for
  every decision, then the final `C_new` entry. Clusters can grow, shrink,
  replace members, and remove the sitting leader (which steps down once
  the change commits). Tests cover a leader crash mid-reconfiguration,
  the joint-phase stall when only one side has a majority, and removed
  servers never campaigning again.
- **Log compaction & snapshotting** (§5.1, §7). Applied prefixes are
  compacted into snapshots of the state machine, history and configuration;
  the log uses absolute indexes throughout. Lagging followers that fall
  behind the leader's snapshot are caught up with **chunked
  InstallSnapshot** transfers that tolerate retransmission, reordering and
  the leader compacting again mid-transfer (transfers resync or restart
  cleanly instead of deadlocking — a bug the chaos suite actually found).
  Restarted nodes restore their state machine from the snapshot.
- **PreVote** (§4.2.3). A server that has heard from a live leader recently
  denies pre-votes, and a candidate whose log is stale is refused — so a
  disrupted server rejoining the cluster cannot inflate terms and depose a
  healthy leader.
- **CheckQuorum** (§4.2.3). A leader that stops hearing from a quorum of
  followers steps down on its own, instead of lingering as a stale leader
  in a minority partition.
- **Linearizable reads** (§6.4): **ReadIndex** (the leader confirms it is
  still leader with a quorum heartbeat round, then serves from its applied
  state) and **lease reads** (served locally while the leader's quorum
  lease is valid). Tests show an isolated leader's reads are rejected once
  the majority commits newer values.
- **Client sessions — exactly-once semantics** (§8). A client tags each
  request with a `(client_id, seq)` pair and retries the same pair until
  it learns the result. A retry that lands as a second log entry returns
  the *recorded* result instead of re-executing, identically on every
  replica; the session table is folded into snapshots, so dedup survives
  compaction, snapshot installs and restarts. The test workload is a
  deliberately non-idempotent list append: any double execution shows
  up as a duplicated element, and none occurs — including across leader
  changes and over a duplicating, lossy network.
- **Learner nodes** (non-voting members). A new server joins as a
  learner: it receives replication and applies committed entries but
  never votes, never campaigns, and never counts toward a quorum.
  Learner add/remove is a plain config entry (learners hold no vote, so
  there is no quorum to protect); promotion to voter goes through the
  full joint-consensus path once the learner has caught up — including
  catch-up by snapshot for a server that joins late.
- **Leadership transfer** (§3.10, TimeoutNow). A leader hands over to a
  caught-up voter: the transferee campaigns immediately (the old
  leader's heartbeats cannot postpone its election), the old leader
  refuses new client commands while the transfer is pending, and the
  transfer aborts after one maximum election timeout if the target
  never takes over. Lagging servers and learners can never be handed
  leadership.
- **Segmented on-disk log store** (`raftlab/logstore.py`). The log as
  a directory of segment files — length/payload/CRC framing, rotation
  by size, O(1) random access via a rebuilt index, crash recovery that
  truncates a torn tail at the last good record, and prefix/suffix
  truncation that stays exact across a reopen.
- **ReadIndex batching**. Reads that begin while a confirmation round
  is in flight ride that round (sharing its ack set) instead of each
  broadcasting its own heartbeat round; each read still serves at its
  own read index, and a batched read confirms only when the shared
  round reaches a quorum.
- **A Jepsen-style linearizability checker** (`raftlab/checker.py`).
  Where the invariant checker watches the servers, this one watches
  recorded *client* histories: it decides whether any sequential order
  respecting real-time order explains what clients observed (per-key,
  with failed/crashed operations decided both ways). It clears the
  control run of a partition scenario and convicts the
  premature-commit mutant on the same script: the mutant's ghost write
  completes, a later write truly commits, and a later read still
  observes the ghost — a history no correct implementation can produce.
- **A real network model**: per-link message reordering and duplication,
  *asymmetric* (one-way) partitions, per-link blocking, and per-node clock
  skew/drift — each node reads its own clock, so a fast clock campaigns
  early and a slow clock may never time out.

## Mutation demos: the checker has teeth

Three deliberately broken node variants ship in `raftlab/mutants.py`:

| Mutant | Broken rule | Caught by |
|---|---|---|
| `NoElectionRestrictionNode` | election restriction (§5.4.1) | Leader Completeness |
| `PrematureCommitNode` | quorum commit rule (§5.3) | State Machine Safety |
| `ForgetfulVoterNode` | one vote per term (§5.2) | Election Safety |

For each mutant, a scripted scenario drives the cluster into the failure
the rule exists to prevent, and the same scenario is run against the
unmodified protocol as a control. The mutants are caught; the controls
pass. See [RESULTS.md](RESULTS.md).

## How it works

```
raftlab/
├── raft.py        # transport-free Raft node: RPCs in, RPCs out
├── raft_types.py  # log commands (set/delete/noop, config entries)
├── config.py      # configurations: single + joint quorum arithmetic
├── snapshot.py    # snapshot values, chunking, receiver reassembly
├── network.py     # network model: drop/dup/delay/reorder, one-way
│                  # partitions, per-node clocks with skew/drift
├── simulator.py   # discrete-event clock, chaos driver, reconfig API
├── invariants.py  # Figure-3 safety properties over nodes + run history
├── mutants.py     # deliberately broken nodes (checker teeth demos)
├── report.py      # chaos sweep + mutant results generator
└── cli.py         # scenario runner + report command
docs/              # live demo (JS port of the core protocol)
tests/             # 381 pytest tests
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

Actual runs on this code (Python 3.12); full table in
[RESULTS.md](RESULTS.md):

- **Chaos, 150 seeds** (5 nodes, 1,500 ticks of crashes/partitions/loss
  each): all 150 converged after heal with all five invariants holding —
  **0 violations**; 544 leader elections and 3,584 committed client writes
  across the sweep, ~17s wall time. These 150 seeds run in the default
  test suite (see Testing).
- **Mutation demos**: all 3 mutants caught by the checker; all 3 stock-Raft
  control runs clean.
- **Packet loss**: 10/10 writes committed under 35% drop + 10% duplication
  (161 messages dropped, 36 duplicated along the way).
- **Partition**: minority leader's write stayed uncommitted for the whole
  partition and was overwritten after heal; zero committed data lost.
- **Test suite**: 381 tests, ~30s.

## Testing

```bash
pip install pytest        # or: pip install -r requirements-dev.txt
pytest -q                 # 381 passed
```

Coverage includes elections at cluster sizes 1/3/5/7, deterministic
replay, election restriction unit tests, conflicting-suffix overwrite,
minority cannot commit, no-quorum no-progress, restart persistence,
majority-crash recovery, packet loss, chaos across 150 seeds (plus 3- and
7-node chaos runs), joint-consensus reconfiguration (growth, shrinkage,
leader removal, mid-reconfiguration leader crash, joint-phase stalls),
snapshot compaction and chunked InstallSnapshot catch-up, PreVote and
CheckQuorum behavior, ReadIndex/lease reads including stale-read
rejection, the network model (reordering, duplication, asymmetric
partitions, clock skew), the mutant demos, the report generator,
client sessions (exactly-once under duplicate retries, leader changes,
snapshot installs and blind retries over a duplicating network),
learner nodes (quorum exclusion, snapshot catch-up, promotion, a
promoted node winning an election), the linearizability checker
(unit semantics plus its conviction of the premature-commit mutant),
combined sessions + learner chaos, leadership transfer (end-to-end
handover, abort, ineligible transferees), the segmented log store
(rotation, torn-tail recovery, compaction across reopens), ReadIndex
batching (one round for concurrent reads, no quorum no confirm), and
every CLI scenario end-to-end.

## Limits

Honest scope — this is a teaching/research implementation, not production:

- Persistence (term, vote, log, snapshots) is modeled in memory across
  simulated restarts; there is no real disk fsync or crash-recovery from
  actual files, and no real networking — transport is the simulator.
- Single-threaded discrete-event time; no wall-clock or throughput claims.
- Membership changes are driven one at a time by the simulator API (the
  standard one-change-at-a-time simplification), and only servers in the
  current configuration can be leaders.
- The invariant checker verifies the runs it is shown. Passing runs are
  evidence the protocol held under those schedules — not a proof that no
  failing schedule exists.

## References

- Ongaro & Ousterhout, *In Search of an Understandable Consensus Algorithm*,
  USENIX ATC 2014 — [raft.github.io](https://raft.github.io/)
- Ongaro, *Consensus: Bridging Theory and Practice* (PhD dissertation,
  Stanford 2014) — joint consensus, PreVote/CheckQuorum, ReadIndex
- MIT 6.824 distributed systems labs (design inspiration for the simulator)

## License

MIT

<div align="center">

Built by **Amlakbekalu Achule** · Columbia University, New York

⭐ If this helped you finally *see* Raft work, a star is appreciated.

</div>
