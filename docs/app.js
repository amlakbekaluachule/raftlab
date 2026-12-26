"use strict";
/* RaftLab live demo — a faithful JavaScript port of the Python core in
   raftlab/raft.py + simulator.py (same rules: election restriction,
   log matching, majority commit, current-term commit rule, no-op on
   election). Clearly a simulation: no real network, no persistence.
   The core is DOM-free and exported for headless tests under Node. */

function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

class RaftSim {
  constructor(size = 5, seed = 7) {
    this.size = size;
    this.rng = mulberry32(seed);
    this.now = 0;
    this.queue = []; // {deliverAt, msg, bornAt}
    this.blocked = new Set();
    this.metrics = { sent: 0, delivered: 0, dropped: 0, elections: 0, writes: 0 };
    this.leadersByTerm = new Map();
    this.committed = new Map(); // index -> JSON command
    this.events = [];
    this.nodes = [];
    for (let i = 0; i < size; i++) {
      this.nodes.push({
        id: i, alive: true, role: "follower", term: 0, votedFor: null,
        log: [], commit: -1, applied: -1, kv: {}, appliedHistory: {},
        votes: new Set(), next: {}, match: {}, knownLeader: null,
        deadline: 0,
      });
      this.resetTimer(this.nodes[i]);
    }
  }
  majority() { return Math.floor(this.size / 2) + 1; }
  peers(id) { return this.nodes.map(n => n.id).filter(i => i !== id); }
  resetTimer(n) { n.deadline = this.now + 14 + Math.floor(this.rng() * 14); }
  lastIndex(n) { return n.log.length - 1; }
  lastTerm(n) { return n.log.length ? n.log[n.log.length - 1].term : 0; }
  logEvent(s) { this.events.unshift(`t=${this.now} ${s}`); this.events = this.events.slice(0, 40); }

  send(msgs) {
    for (const m of msgs) {
      this.metrics.sent++;
      if (this.blocked.has(m.src + ">" + m.dst)) { this.metrics.dropped++; continue; }
      const delay = 1 + Math.floor(this.rng() * 3);
      this.queue.push({ deliverAt: this.now + delay, bornAt: this.now, msg: m });
    }
  }
  stepDown(n, term) {
    if (term > n.term) { n.term = term; n.votedFor = null; }
    n.role = "follower"; n.votes = new Set(); this.resetTimer(n);
  }
  startElection(n) {
    n.role = "candidate"; n.term++; n.votedFor = n.id;
    n.votes = new Set([n.id]); n.knownLeader = null; this.resetTimer(n);
    this.logEvent(`node ${n.id} starts election for term ${n.term}`);
    if (n.votes.size >= this.majority()) return this.becomeLeader(n);
    return this.peers(n.id).map(p => ({
      kind: "rv", src: n.id, dst: p, term: n.term,
      lastLogIndex: this.lastIndex(n), lastLogTerm: this.lastTerm(n),
    }));
  }
  becomeLeader(n) {
    n.role = "leader"; n.knownLeader = n.id; this.metrics.elections++;
    if (!this.leadersByTerm.has(n.term)) this.leadersByTerm.set(n.term, new Set());
    this.leadersByTerm.get(n.term).add(n.id);
    this.logEvent(`node ${n.id} elected leader of term ${n.term}`);
    n.next = {}; n.match = {};
    for (const p of this.peers(n.id)) { n.next[p] = n.log.length; n.match[p] = -1; }
    n.log.push({ term: n.term, cmd: { op: "noop" } });
    n.nextHeartbeat = this.now + 4;
    return this.broadcast(n);
  }
  appendFor(n, peer) {
    const next = n.next[peer] ?? n.log.length;
    const prev = next - 1;
    return {
      kind: "ae", src: n.id, dst: peer, term: n.term,
      prevLogIndex: prev, prevLogTerm: prev >= 0 ? n.log[prev].term : 0,
      entries: n.log.slice(next), leaderCommit: n.commit,
    };
  }
  broadcast(n) { return this.peers(n.id).map(p => this.appendFor(n, p)); }
  apply(n) {
    while (n.applied < n.commit) {
      n.applied++;
      const cmd = n.log[n.applied].cmd;
      if (cmd.op === "set") n.kv[cmd.key] = cmd.value;
      if (cmd.op === "delete") delete n.kv[cmd.key];
      n.appliedHistory[n.applied] = JSON.stringify(cmd);
      if (!this.committed.has(n.applied)) this.committed.set(n.applied, JSON.stringify(cmd));
    }
  }
  advanceCommit(n) {
    let advanced = false;
    for (let i = this.lastIndex(n); i > n.commit; i--) {
      if (n.log[i].term !== n.term) continue;
      let replicas = 1;
      for (const p of this.peers(n.id)) if ((n.match[p] ?? -1) >= i) replicas++;
      if (replicas >= this.majority()) { n.commit = i; advanced = true; break; }
    }
    if (advanced) this.apply(n);
    return advanced;
  }
  receive(n, m) {
    if (!n.alive) return [];
    if (m.kind === "rv") {
      let granted = false;
      if (m.term >= n.term) {
        if (m.term > n.term) this.stepDown(n, m.term);
        const upToDate = m.lastLogTerm > this.lastTerm(n) ||
          (m.lastLogTerm === this.lastTerm(n) && m.lastLogIndex >= this.lastIndex(n));
        if ((n.votedFor === null || n.votedFor === m.src) && upToDate) {
          granted = true; n.votedFor = m.src; this.resetTimer(n);
        }
      }
      return [{ kind: "rvr", src: n.id, dst: m.src, term: n.term, granted }];
    }
    if (m.kind === "rvr") {
      if (m.term > n.term) { this.stepDown(n, m.term); return []; }
      if (n.role !== "candidate" || m.term !== n.term || !m.granted) return [];
      n.votes.add(m.src);
      return n.votes.size >= this.majority() ? this.becomeLeader(n) : [];
    }
    if (m.kind === "ae") {
      const reply = (success, extra = {}) => [{ kind: "aer", src: n.id, dst: m.src, term: n.term, success, ...extra }];
      if (m.term < n.term) return reply(false);
      if (m.term > n.term) this.stepDown(n, m.term);
      else { n.role = "follower"; n.votes = new Set(); }
      n.knownLeader = m.src; this.resetTimer(n);
      if (m.prevLogIndex >= 0) {
        if (m.prevLogIndex > this.lastIndex(n))
          return reply(false, { conflictIndex: n.log.length, conflictTerm: -1 });
        const actual = n.log[m.prevLogIndex].term;
        if (actual !== m.prevLogTerm) {
          let ci = m.prevLogIndex;
          while (ci > 0 && n.log[ci - 1].term === actual) ci--;
          return reply(false, { conflictIndex: ci, conflictTerm: actual });
        }
      }
      m.entries.forEach((entry, off) => {
        const idx = m.prevLogIndex + 1 + off;
        if (idx < n.log.length) {
          if (n.log[idx].term !== entry.term) { n.log.length = idx; n.log.push(entry); }
        } else n.log.push(entry);
      });
      if (m.leaderCommit > n.commit) {
        n.commit = Math.min(m.leaderCommit, this.lastIndex(n));
        this.apply(n);
      }
      return reply(true, { matchIndex: m.prevLogIndex + m.entries.length });
    }
    if (m.kind === "aer") {
      if (m.term > n.term) { this.stepDown(n, m.term); return []; }
      if (n.role !== "leader" || m.term !== n.term) return [];
      if (m.success) {
        if (m.matchIndex > (n.match[m.src] ?? -1)) {
          n.match[m.src] = m.matchIndex; n.next[m.src] = m.matchIndex + 1;
        }
        return this.advanceCommit(n) ? this.broadcast(n) : [];
      }
      let next = n.next[m.src] ?? n.log.length;
      if (m.conflictTerm >= 0) {
        const idxs = n.log.map((e, i) => e.term === m.conflictTerm ? i : -1).filter(i => i >= 0);
        next = idxs.length ? idxs[idxs.length - 1] + 1 : m.conflictIndex;
      } else if (m.conflictIndex >= 0) next = m.conflictIndex;
      else next -= 1;
      n.next[m.src] = Math.max(0, Math.min(next, n.log.length));
      return [this.appendFor(n, m.src)];
    }
    return [];
  }
  tickNode(n) {
    if (!n.alive) return [];
    if (n.role === "leader") {
      if (this.now >= (n.nextHeartbeat ?? 0)) {
        n.nextHeartbeat = this.now + 4;
        return this.broadcast(n);
      }
      return [];
    }
    if (this.now >= n.deadline) return this.startElection(n);
    return [];
  }
  step() {
    this.now++;
    const due = this.queue.filter(q => q.deliverAt <= this.now);
    this.queue = this.queue.filter(q => q.deliverAt > this.now);
    for (const q of due) {
      this.metrics.delivered++;
      this.send(this.receive(this.nodes[q.msg.dst], q.msg));
    }
    for (const n of this.nodes) this.send(this.tickNode(n));
  }
  leader() {
    const leaders = this.nodes.filter(n => n.alive && n.role === "leader");
    return leaders.sort((a, b) => b.term - a.term || b.id - a.id)[0] || null;
  }
  clientWrite(key, value, nodeId = null) {
    const target = nodeId !== null ? this.nodes[nodeId] : this.leader();
    if (!target || !target.alive || target.role !== "leader") return null;
    target.log.push({ term: target.term, cmd: { op: "set", key, value } });
    this.metrics.writes++;
    const index = this.lastIndex(target);
    this.logEvent(`client set ${key}=${JSON.stringify(value)} -> leader ${target.id} @${index}`);
    this.advanceCommit(target);
    this.send(this.broadcast(target));
    return { leader: target.id, index };
  }
  partition(groups) {
    this.blocked = new Set();
    const owner = {};
    groups.forEach((g, gi) => g.forEach(id => owner[id] = gi));
    for (let a = 0; a < this.size; a++)
      for (let b = 0; b < this.size; b++)
        if (a !== b && owner[a] !== owner[b]) this.blocked.add(a + ">" + b);
    this.logEvent("PARTITION " + JSON.stringify(groups));
  }
  heal() { this.blocked = new Set(); this.logEvent("HEAL partition"); }
  crash(id) { this.nodes[id].alive = false; this.logEvent(`CRASH node ${id}`); }
  restart(id) {
    const n = this.nodes[id];
    n.alive = true; n.role = "follower"; n.commit = -1; n.applied = -1;
    n.kv = {}; n.votes = new Set(); n.knownLeader = null; this.resetTimer(n);
    this.logEvent(`RESTART node ${id} (term=${n.term}, log=${n.log.length})`);
  }
  invariants() {
    const election = [...this.leadersByTerm.values()].every(s => s.size <= 1);
    let logMatching = true, smSafety = true;
    for (const a of this.nodes) for (const b of this.nodes) {
      const shared = Math.min(a.log.length, b.log.length);
      for (let i = 0; i < shared; i++) {
        if (a.log[i].term === b.log[i].term &&
            JSON.stringify(a.log.slice(0, i + 1)) !== JSON.stringify(b.log.slice(0, i + 1)))
          logMatching = false;
      }
      for (const [idx, cmd] of Object.entries(a.appliedHistory))
        if (b.appliedHistory[idx] && b.appliedHistory[idx] !== cmd) smSafety = false;
    }
    let completeness = true;
    const leader = this.leader();
    if (leader) for (const [idx, cmd] of this.committed)
      if (!leader.log[idx] || JSON.stringify(leader.log[idx].cmd) !== cmd) completeness = false;
    return { election, logMatching, smSafety, completeness };
  }
}

if (typeof module !== "undefined" && module.exports) {
  module.exports = { RaftSim, mulberry32 };
}

/* ------------------------------------------------------------ browser UI */
if (typeof document !== "undefined") {
  const $ = id => document.getElementById(id);
  let sim = new RaftSim(5, 7);
  let playing = true, speed = 1, partitioned = false, autoWrite = false, writeNo = 0;
  const TERM_COLORS = ["#38bdf8", "#a78bfa", "#f472b6", "#fbbf24", "#34d399", "#fb7185", "#60a5fa", "#e879f9"];

  function nodePos(i, n) {
    const angle = (i / n) * Math.PI * 2 - Math.PI / 2;
    return [260 + 185 * Math.cos(angle), 230 + 175 * Math.sin(angle)];
  }

  function render() {
    const svg = $("ring");
    const n = sim.size;
    let html = "";
    // partition divider
    if (partitioned) html += `<line x1="260" y1="10" x2="260" y2="450" stroke="#f43f5e" stroke-width="2" stroke-dasharray="8 6" opacity="0.7"/><text x="130" y="28" fill="#fda4af" font-size="13" text-anchor="middle">minority</text><text x="390" y="28" fill="#6ee7b7" font-size="13" text-anchor="middle">majority</text>`;
    // links
    for (let a = 0; a < n; a++) for (let b = a + 1; b < n; b++) {
      const [x1, y1] = nodePos(a, n), [x2, y2] = nodePos(b, n);
      const cut = sim.blocked.has(a + ">" + b);
      html += `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${cut ? "#f43f5e" : "#1e3a5f"}" stroke-width="1" ${cut ? 'stroke-dasharray="3 5" opacity="0.5"' : ""}/>`;
    }
    // in-flight messages
    for (const q of sim.queue) {
      const [x1, y1] = nodePos(q.msg.src, n), [x2, y2] = nodePos(q.msg.dst, n);
      const span = Math.max(1, q.deliverAt - q.bornAt);
      const t = Math.min(1, (sim.now - q.bornAt + 0.5) / span);
      const color = q.msg.kind.startsWith("ae") ? "#34d399" : q.msg.kind === "rv" ? "#fbbf24" : "#64748b";
      html += `<circle cx="${x1 + (x2 - x1) * t}" cy="${y1 + (y2 - y1) * t}" r="4" fill="${color}"><title>${q.msg.kind} ${q.msg.src}→${q.msg.dst}</title></circle>`;
    }
    // nodes
    for (const node of sim.nodes) {
      const [x, y] = nodePos(node.id, n);
      const fill = !node.alive ? "#1f2937" : node.role === "leader" ? "#065f46" : node.role === "candidate" ? "#92400e" : "#1e3a5f";
      const stroke = !node.alive ? "#4b5563" : node.role === "leader" ? "#34d399" : node.role === "candidate" ? "#fbbf24" : "#38bdf8";
      html += `<g class="node" data-id="${node.id}" style="cursor:pointer">
        <circle cx="${x}" cy="${y}" r="34" fill="${fill}" stroke="${stroke}" stroke-width="3"/>
        <text x="${x}" y="${y - 4}" fill="#e5e7eb" font-size="17" font-weight="700" text-anchor="middle">${node.alive ? node.id : "✕"}</text>
        <text x="${x}" y="${y + 14}" fill="#cbd5e1" font-size="10.5" text-anchor="middle">${node.alive ? node.role : "down"} · t${node.term}</text>
        <title>click to ${node.alive ? "crash" : "restart"} node ${node.id}</title></g>`;
    }
    const leader = sim.leader();
    html += `<text x="260" y="225" fill="#94a3b8" font-size="14" text-anchor="middle">${leader ? "leader " + leader.id + " · term " + leader.term : "electing…"}</text>
             <text x="260" y="247" fill="#64748b" font-size="12" text-anchor="middle">tick ${sim.now} · click a node to crash/restart it</text>`;
    svg.innerHTML = html;
    svg.querySelectorAll(".node").forEach(el =>
      el.addEventListener("click", () => {
        const id = Number(el.dataset.id);
        sim.nodes[id].alive ? sim.crash(id) : sim.restart(id);
        render();
      }));

    // node cards with log bars
    $("nodes").innerHTML = sim.nodes.map(node => {
      const cells = node.log.slice(-28).map((e, i) => {
        const idx = node.log.length - Math.min(28, node.log.length) + i;
        const committed = idx <= node.commit;
        return `<span class="cell ${committed ? "committed" : ""}" style="background:${TERM_COLORS[e.term % TERM_COLORS.length]}" title="#${idx} term ${e.term} ${JSON.stringify(e.cmd)}${committed ? " (committed)" : ""}"></span>`;
      }).join("");
      const kv = Object.entries(node.kv).map(([k, v]) => `${k}=${JSON.stringify(v)}`).join("  ") || "—";
      return `<div class="card ${node.role} ${node.alive ? "" : "down"}">
        <div class="card-head"><b>node ${node.id}</b><span class="badge">${node.alive ? node.role : "down"}</span>
        <span>term ${node.term}</span><span>commit ${node.commit}</span></div>
        <div class="logbar">${cells || '<span class="empty">empty log</span>'}</div>
        <div class="kv">${kv}</div></div>`;
    }).join("");

    const inv = sim.invariants();
    const light = (ok, label) => `<span class="light ${ok ? "ok" : "bad"}">● ${label}</span>`;
    $("invariants").innerHTML =
      light(inv.election, "election safety") + light(inv.logMatching, "log matching") +
      light(inv.smSafety, "state-machine safety") + light(inv.completeness, "leader completeness");
    $("metrics").textContent =
      `sent ${sim.metrics.sent} · delivered ${sim.metrics.delivered} · dropped ${sim.metrics.dropped} · elections ${sim.metrics.elections} · writes ${sim.metrics.writes}`;
    $("events").innerHTML = sim.events.slice(0, 14).map(e => `<li>${e}</li>`).join("");
  }

  function frame() {
    if (playing) {
      for (let i = 0; i < speed; i++) sim.step();
      if (autoWrite && sim.now % 25 === 0) {
        writeNo++;
        sim.clientWrite("k" + (writeNo % 6), writeNo);
      }
      render();
    }
    setTimeout(frame, 110);
  }

  $("play").onclick = () => { playing = !playing; $("play").textContent = playing ? "⏸ pause" : "▶ play"; };
  $("speed").onchange = e => speed = Number(e.target.value);
  $("size").onchange = e => { sim = new RaftSim(Number(e.target.value), 7); partitioned = false; $("partition").textContent = "⚡ partition 2 | rest"; render(); };
  $("reset").onclick = () => { sim = new RaftSim(sim.size, Math.floor(Math.random() * 1e9)); partitioned = false; render(); };
  $("partition").onclick = () => {
    if (partitioned) { sim.heal(); partitioned = false; $("partition").textContent = "⚡ partition 2 | rest"; }
    else {
      const ids = sim.nodes.map(n => n.id);
      const cut = Math.floor(sim.size / 2);
      // Put the current leader in the minority to show it cannot commit.
      const leader = sim.leader();
      let minority = ids.slice(0, cut);
      if (leader && !minority.includes(leader.id)) minority = [leader.id, ...ids.filter(i => i !== leader.id).slice(0, cut - 1)];
      sim.partition([minority, ids.filter(i => !minority.includes(i))]);
      partitioned = true; $("partition").textContent = "🩹 heal partition";
    }
    render();
  };
  $("write").onclick = () => {
    const key = $("key").value.trim() || "key";
    const raw = $("value").value.trim();
    const value = raw === "" ? Math.floor(Math.random() * 1000) : (isNaN(Number(raw)) ? raw : Number(raw));
    if (!sim.clientWrite(key, value)) sim.logEvent("write rejected: no leader");
    render();
  };
  $("autowrite").onchange = e => autoWrite = e.target.checked;
  $("crash-leader").onclick = () => { const l = sim.leader(); if (l) sim.crash(l.id); render(); };

  render();
  frame();
}
