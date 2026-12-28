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
  clientDelete(key, nodeId = null) {
    const target = nodeId !== null ? this.nodes[nodeId] : this.leader();
    if (!target || !target.alive || target.role !== "leader") return null;
    target.log.push({ term: target.term, cmd: { op: "delete", key } });
    this.metrics.writes++;
    const index = this.lastIndex(target);
    this.logEvent(`client delete ${key} -> leader ${target.id} @${index}`);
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


/* Demo account store (browser localStorage only; NOT secure auth).
   Passwords are obfuscated with a demo hash, never sent anywhere. */
const AuthStore = (() => {
  const USERS = "raftlab.users.v1";
  const hash = (str) => { let h = 5381; for (let i = 0; i < str.length; i++) h = ((h << 5) + h + str.charCodeAt(i)) >>> 0; return "demo$" + h.toString(36); };
  const norm = (email) => String(email || "").trim().toLowerCase();
  const validEmail = (email) => /^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(norm(email));
  function load(storage) { try { return JSON.parse(storage.getItem(USERS) || "[]"); } catch { return []; } }
  function save(storage, users) { storage.setItem(USERS, JSON.stringify(users)); }
  function validate(name, email, password, needName) {
    if (needName && String(name || "").trim().length < 2) return "Enter your name (at least 2 characters).";
    if (!validEmail(email)) return "Enter a valid email address.";
    if (String(password || "").length < 8) return "Password must be at least 8 characters.";
    return null;
  }
  function signUp(storage, name, email, password) {
    const err = validate(name, email, password, true); if (err) return { error: err };
    const users = load(storage);
    if (users.some(u => u.email === norm(email))) return { error: "An account with this email already exists. Sign in instead." };
    const user = { name: String(name).trim(), email: norm(email), pass: hash(password), color: "#1d4ed8",
      prefs: { speed: 1, size: 5, autowrite: false, paused: false }, createdAt: Date.now() };
    users.push(user); save(storage, users);
    return { user: publicUser(user) };
  }
  function publicUser(u) { return u ? { name: u.name, email: u.email, color: u.color, prefs: u.prefs, createdAt: u.createdAt } : null; }
  function signIn(storage, email, password) {
    if (!validEmail(email)) return { error: "Enter a valid email address." };
    const user = load(storage).find(u => u.email === norm(email));
    if (!user || user.pass !== hash(password)) return { error: "Email or password is incorrect." };
    return { user: publicUser(user) };
  }
  function getUser(storage, email) { return publicUser(load(storage).find(u => u.email === norm(email))); }
  function updateProfile(storage, email, changes) {
    const users = load(storage); const i = users.findIndex(u => u.email === norm(email));
    if (i < 0) return { error: "Account not found." };
    if (changes.name !== undefined && String(changes.name).trim().length < 2) return { error: "Enter your name (at least 2 characters)." };
    if (changes.email !== undefined) {
      if (!validEmail(changes.email)) return { error: "Enter a valid email address." };
      if (users.some((u, j) => j !== i && u.email === norm(changes.email))) return { error: "That email is already in use." };
      users[i].email = norm(changes.email);
    }
    if (changes.name !== undefined) users[i].name = String(changes.name).trim();
    if (changes.color) users[i].color = changes.color;
    if (changes.prefs) users[i].prefs = { ...users[i].prefs, ...changes.prefs };
    save(storage, users); return { user: publicUser(users[i]) };
  }
  function changePassword(storage, email, current, next) {
    const users = load(storage); const i = users.findIndex(u => u.email === norm(email));
    if (i < 0 || users[i].pass !== hash(current)) return { error: "Current password is incorrect." };
    if (String(next || "").length < 8) return { error: "New password must be at least 8 characters." };
    users[i].pass = hash(next); save(storage, users); return { ok: true };
  }
  function resetPassword(storage, email, next) {
    const users = load(storage); const i = users.findIndex(u => u.email === norm(email));
    if (i < 0) return { error: "No account exists for this email." };
    if (String(next || "").length < 8) return { error: "New password must be at least 8 characters." };
    users[i].pass = hash(next); save(storage, users); return { ok: true };
  }
  function deleteAccount(storage, email) {
    save(storage, load(storage).filter(u => u.email !== norm(email)));
    storage.removeItem("raftlab.runs." + norm(email));
    return { ok: true };
  }
  function listRuns(storage, email) { try { return JSON.parse(storage.getItem("raftlab.runs." + norm(email)) || "[]"); } catch { return []; } }
  function saveRun(storage, email, run) {
    const runs = listRuns(storage, email); runs.unshift(run);
    storage.setItem("raftlab.runs." + norm(email), JSON.stringify(runs.slice(0, 50)));
    return runs;
  }
  function deleteRun(storage, email, id) {
    const runs = listRuns(storage, email).filter(r => r.id !== id);
    storage.setItem("raftlab.runs." + norm(email), JSON.stringify(runs));
    return runs;
  }
  return { signUp, signIn, getUser, updateProfile, changePassword, resetPassword, deleteAccount, listRuns, saveRun, deleteRun, validEmail };
})();

if (typeof module !== "undefined" && module.exports) {
  module.exports = { RaftSim, mulberry32, AuthStore };
}

/* ------------------------------------------------------------ browser UI */
if (typeof document !== "undefined") {
  const $ = id => document.getElementById(id);
  const esc = s => String(s).replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
  const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  let sim = new RaftSim(5, 7);
  let playing = !reduced, speed = 1, partitioned = false, autoWrite = false, writeNo = 0;
  const TERM_COLORS = ["#1d4ed8","#4f46e5","#15803d","#d97706","#bf5af2","#64d2ff","#ff9f0a","#30d158"];

  function nodePos(i, n) {
    const angle = (i / n) * Math.PI * 2 - Math.PI / 2;
    return [260 + 178 * Math.cos(angle), 228 + 168 * Math.sin(angle)];
  }
  function roleColor(node) {
    if (!node.alive) return ["#f1f5f9", "#cbd5e1", "#6e6e73"];
    if (node.role === "leader") return ["#e7f6ec", "#15803d", "#1d1d1f"];
    if (node.role === "candidate") return ["#fff4e5", "#d97706", "#1d1d1f"];
    return ["#eff6ff", "#1d4ed8", "#1d1d1f"];
  }

  function render() {
    const leader = sim.leader();
    const inv = sim.invariants();
    const allOk = Object.values(inv).every(Boolean);
    $("status-line").textContent = leader
      ? `Node ${leader.id} is leader for term ${leader.term}. ${partitioned ? "Cluster is partitioned." : "Cluster is connected."} Invariants ${allOk ? "holding" : "VIOLATED"}.`
      : "No leader. An election is in progress.";
    $("client-hint").textContent = leader ? `Writes go to leader node ${leader.id}` : "No leader available";

    const m = sim.metrics;
    $("metrics").innerHTML = [
      ["Tick", sim.now], ["Term", leader ? leader.term : Math.max(...sim.nodes.map(n => n.term))],
      ["Elections", m.elections], ["Writes", m.writes],
      ["Messages delivered", m.delivered], ["Messages dropped", m.dropped],
    ].map(([k, v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`).join("");

    // topology
    const n = sim.size;
    let html = "";
    if (partitioned) html += `<line x1="260" y1="14" x2="260" y2="446" stroke="#d70015" stroke-width="1.5" stroke-dasharray="6 6" opacity="0.55"/><text x="128" y="30" fill="#d70015" font-size="12" font-weight="600" text-anchor="middle">Minority</text><text x="392" y="30" fill="#15803d" font-size="12" font-weight="600" text-anchor="middle">Majority</text>`;
    for (let a = 0; a < n; a++) for (let b = a + 1; b < n; b++) {
      const [x1, y1] = nodePos(a, n), [x2, y2] = nodePos(b, n);
      const cut = sim.blocked.has(a + ">" + b);
      html += `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${cut ? "#f0b3ba" : "#e2e8f0"}" stroke-width="1.5" ${cut ? 'stroke-dasharray="3 5"' : ""}/>`;
    }
    if (!reduced) for (const q of sim.queue) {
      const [x1, y1] = nodePos(q.msg.src, n), [x2, y2] = nodePos(q.msg.dst, n);
      const span = Math.max(1, q.deliverAt - q.bornAt);
      const t = Math.min(1, (sim.now - q.bornAt + 0.5) / span);
      const color = q.msg.kind.startsWith("ae") ? "#15803d" : q.msg.kind === "rv" ? "#d97706" : "#86868b";
      html += `<circle cx="${(x1 + (x2 - x1) * t).toFixed(1)}" cy="${(y1 + (y2 - y1) * t).toFixed(1)}" r="3.5" fill="${color}"><title>${esc(q.msg.kind)} ${q.msg.src} to ${q.msg.dst}</title></circle>`;
    }
    for (const node of sim.nodes) {
      const [x, y] = nodePos(node.id, n);
      const [fill, stroke, ink] = roleColor(node);
      html += `<g class="node" data-id="${node.id}" tabindex="0" role="button" aria-label="${node.alive ? "Crash" : "Restart"} node ${node.id}" style="cursor:pointer">
        <circle cx="${x}" cy="${y}" r="36" fill="${fill}" stroke="${stroke}" stroke-width="2"/>
        <text x="${x}" y="${y - 3}" fill="${ink}" font-size="18" font-weight="700" text-anchor="middle">${node.alive ? node.id : "—"}</text>
        <text x="${x}" y="${y + 15}" fill="#6e6e73" font-size="10.5" text-anchor="middle">${node.alive ? node.role : "down"} · term ${node.term}</text>
        <title>${node.alive ? "Crash" : "Restart"} node ${node.id}</title></g>`;
    }
    html += `<text x="260" y="222" fill="#1d1d1f" font-size="15" font-weight="600" text-anchor="middle">${leader ? "Leader " + leader.id + " · term " + leader.term : "Electing…"}</text>
             <text x="260" y="244" fill="#6e6e73" font-size="12" text-anchor="middle">Tick ${sim.now} · majority is ${sim.majority()} of ${n}</text>`;
    const svg = $("ring");
    svg.innerHTML = html;
    svg.querySelectorAll(".node").forEach(el => {
      const toggle = () => { const id = Number(el.dataset.id); sim.nodes[id].alive ? sim.crash(id) : sim.restart(id); render(); };
      el.addEventListener("click", toggle);
      el.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); toggle(); } });
    });

    // committed KV from leader (or most-applied alive node)
    const source = leader || [...sim.nodes].filter(x => x.alive).sort((a, b) => b.applied - a.applied)[0];
    const entries = source ? Object.entries(source.kv) : [];
    $("kv-body").innerHTML = entries.length
      ? entries.sort().map(([k, v]) => `<tr><td>${esc(k)}</td><td>${esc(JSON.stringify(v))}</td></tr>`).join("")
      : `<tr><td colspan="2" class="empty-cell">Nothing committed yet. Write a key to begin.</td></tr>`;

    // node table
    $("nodes").innerHTML = sim.nodes.map(node => {
      const shown = node.log.slice(-28);
      const start = node.log.length - shown.length;
      const cells = shown.map((e, i) => {
        const idx = start + i, committed = idx <= node.commit;
        return `<span class="cell ${committed ? "committed" : ""}" style="background:${TERM_COLORS[e.term % TERM_COLORS.length]}" title="#${idx} · term ${e.term} · ${esc(JSON.stringify(e.cmd))}${committed ? " · committed" : ""}"></span>`;
      }).join("");
      const kv = Object.entries(node.kv).map(([k, v]) => `${k}=${JSON.stringify(v)}`).join("  ") || "—";
      const role = node.alive ? node.role : "down";
      return `<tr>
        <td><strong>Node ${node.id}</strong></td>
        <td class="role ${role}">${role}</td><td>${node.term}</td><td>${node.commit}</td>
        <td><div class="logbar">${cells || '<span class="empty-log">Empty log</span>'}</div></td>
        <td class="mono">${esc(kv)}</td>
        <td><button class="btn small node-toggle" data-id="${node.id}">${node.alive ? "Crash" : "Restart"}</button></td></tr>`;
    }).join("");
    document.querySelectorAll(".node-toggle").forEach(b => b.addEventListener("click", () => {
      const id = Number(b.dataset.id); sim.nodes[id].alive ? sim.crash(id) : sim.restart(id); render();
    }));

    const rows = [
      ["Election safety", inv.election, "At most one leader per term"],
      ["Log matching", inv.logMatching, "Same index and term means identical prefix"],
      ["State-machine safety", inv.smSafety, "No two nodes apply different commands at an index"],
      ["Leader completeness", inv.completeness, "Committed entries are present in the leader"],
    ];
    $("invariants").innerHTML = rows.map(([label, ok, desc]) =>
      `<li><span><strong>${label}</strong><br><span class="hint">${desc}</span></span><span class="pill ${ok ? "ok" : "bad"}">${ok ? "Holding" : "Violated"}</span></li>`).join("");

    $("events").innerHTML = sim.events.slice(0, 16).map(e => `<li>${esc(e)}</li>`).join("") || "<li>No events yet.</li>";
    $("partition").textContent = partitioned ? "Heal partition" : "Partition cluster";
    $("play").textContent = playing ? "Pause" : "Play";
    $("play").setAttribute("aria-pressed", String(playing));
  }

  function frame() {
    if (playing) {
      for (let i = 0; i < speed; i++) sim.step();
      if (autoWrite && sim.now % 25 === 0) { writeNo++; sim.clientWrite("k" + (writeNo % 6), writeNo); }
      render();
    }
    setTimeout(frame, 110);
  }
  function resetSim(seed) { sim = new RaftSim(sim.size, seed); partitioned = false; writeNo = 0; render(); }
  function doPartition() {
    if (partitioned) { sim.heal(); partitioned = false; $("fault-note").textContent = "Partition healed. Followers will reconcile with the leader and overwrite any uncommitted suffix."; }
    else {
      const ids = sim.nodes.map(n => n.id), cut = Math.floor(sim.size / 2), leader = sim.leader();
      let minority = ids.slice(0, cut);
      if (leader && !minority.includes(leader.id)) minority = [leader.id, ...ids.filter(i => i !== leader.id).slice(0, cut - 1)];
      sim.partition([minority, ids.filter(i => !minority.includes(i))]);
      partitioned = true;
      $("fault-note").textContent = `Partitioned: nodes ${minority.join(", ")} are cut off from the majority. Writes to a minority leader cannot commit.`;
    }
    render();
  }
  function scrollConsole() { document.getElementById("console").scrollIntoView({ behavior: reduced ? "auto" : "smooth" }); }

  $("play").onclick = () => { playing = !playing; render(); };
  $("step").onclick = () => { sim.step(); render(); };
  $("speed").onchange = e => speed = Number(e.target.value);
  $("size").onchange = e => { sim = new RaftSim(Number(e.target.value), 7); partitioned = false; render(); };
  $("reset").onclick = () => resetSim(Math.floor(Math.random() * 1e9));
  $("partition").onclick = doPartition;
  $("crash-leader").onclick = () => { const l = sim.leader(); if (l) { sim.crash(l.id); $("fault-note").textContent = `Leader node ${l.id} crashed. A successor should be elected within one election timeout.`; } else $("fault-note").textContent = "No leader to crash right now."; render(); };
  $("restart-all").onclick = () => { sim.nodes.forEach(n => { if (!n.alive) sim.restart(n.id); }); render(); };
  $("write").onclick = () => {
    const key = $("key").value.trim() || "key";
    const raw = $("value").value.trim();
    const value = raw === "" ? Math.floor(Math.random() * 1000) : (isNaN(Number(raw)) ? raw : Number(raw));
    const r = sim.clientWrite(key, value);
    $("client-result").textContent = r ? `Write accepted by leader ${r.leader} at log index ${r.index}. It commits once a majority replicates it.` : "Write rejected: no leader is available.";
    render();
  };
  $("delete").onclick = () => {
    const key = $("key").value.trim() || "key";
    const r = sim.clientDelete(key);
    $("client-result").textContent = r ? `Delete accepted by leader ${r.leader} at log index ${r.index}.` : "Delete rejected: no leader is available.";
    render();
  };
  $("read").onclick = () => {
    const key = $("key").value.trim() || "key";
    const leader = sim.leader();
    $("client-result").textContent = !leader ? "Read failed: no leader is available."
      : key in leader.kv ? `${key} = ${JSON.stringify(leader.kv[key])} (committed state on leader ${leader.id}, commit index ${leader.commit}).`
      : `${key} is not present in committed state.`;
    render();
  };
  $("autowrite").onchange = e => autoWrite = e.target.checked;
  $("clear-events").onclick = () => { sim.events = []; render(); };
  $("copy-state").onclick = async () => {
    const state = { tick: sim.now, partitioned, invariants: sim.invariants(), metrics: sim.metrics,
      nodes: sim.nodes.map(n => ({ id: n.id, alive: n.alive, role: n.role, term: n.term, commit: n.commit, log: n.log, kv: n.kv })) };
    try { await navigator.clipboard.writeText(JSON.stringify(state, null, 2)); $("client-result").textContent = "Cluster state JSON copied to clipboard."; }
    catch { $("client-result").textContent = "Clipboard unavailable in this browser context."; }
  };
  document.querySelectorAll(".scenario").forEach(b => b.addEventListener("click", () => {
    const kind = b.dataset.scenario;
    if (kind === "partition") { if (!partitioned) doPartition(); }
    if (kind === "crash") $("crash-leader").click();
    if (kind === "burst") {
      let accepted = 0;
      for (let i = 1; i <= 20; i++) if (sim.clientWrite("burst-" + i, i)) accepted++;
      $("client-result").textContent = accepted ? `${accepted} burst writes accepted by the leader. Watch commit indexes advance.` : "Burst rejected: no leader is available.";
      render();
    }
    if (!playing) { playing = true; render(); }
    scrollConsole();
  }));

  window.__raft = {
    getSim: () => sim, isPartitioned: () => partitioned,
    restore(state) {
      sim = new RaftSim(state.size, 7);
      sim.now = state.tick; sim.metrics = state.metrics; sim.events = state.events || [];
      sim.blocked = new Set(state.blocked || []); partitioned = !!state.partitioned;
      sim.leadersByTerm = new Map((state.leadersByTerm || []).map(([k, v]) => [k, new Set(v)]));
      sim.committed = new Map(state.committed || []);
      state.nodes.forEach((saved, i) => Object.assign(sim.nodes[i], saved, { votes: new Set(saved.votes || []) }));
      $("size").value = String(state.size); render();
    },
    serialize() {
      return { size: sim.size, tick: sim.now, partitioned, blocked: [...sim.blocked],
        metrics: sim.metrics, events: sim.events, invariants: sim.invariants(),
        leadersByTerm: [...sim.leadersByTerm].map(([k, v]) => [k, [...v]]),
        committed: [...sim.committed],
        nodes: sim.nodes.map(n => ({ ...n, votes: [...n.votes] })) };
    },
    applyPrefs(prefs) {
      if (prefs.speed) { speed = Number(prefs.speed); $("speed").value = String(speed); }
      if (prefs.size && Number(prefs.size) !== sim.size) { sim = new RaftSim(Number(prefs.size), 7); partitioned = false; $("size").value = String(prefs.size); }
      autoWrite = !!prefs.autowrite; $("autowrite").checked = autoWrite;
      playing = !prefs.paused; render();
    },
    render,
  };
  render();
  frame();
}

/* ------------------------------------------------------------ accounts UI */
if (typeof document !== "undefined") {
  const $ = id => document.getElementById(id);
  const esc = s => String(s).replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
  const COLORS = ["#1d4ed8", "#15803d", "#4f46e5", "#b25000", "#d70015", "#1d1d1f"];
  let mode = "signin", resetCode = null, pendingColor = null;

  function toast(msg) {
    const el = document.createElement("div");
    el.className = "toast";
    el.innerHTML = `<span>${esc(msg)}</span><button aria-label="Dismiss">&times;</button>`;
    el.querySelector("button").onclick = () => el.remove();
    $("toasts").appendChild(el);
    setTimeout(() => el.remove(), 5200);
  }
  function session() {
    try { return JSON.parse(localStorage.getItem("raftlab.session") || sessionStorage.getItem("raftlab.session") || "null"); }
    catch { return null; }
  }
  function currentUser() { const s = session(); return s ? AuthStore.getUser(localStorage, s.email) : null; }
  function setSession(email, remember) {
    localStorage.removeItem("raftlab.session"); sessionStorage.removeItem("raftlab.session");
    (remember ? localStorage : sessionStorage).setItem("raftlab.session", JSON.stringify({ email }));
  }
  function initials(name) { return name.trim().split(/\s+/).slice(0, 2).map(w => w[0].toUpperCase()).join("") || "?"; }

  function refreshAccount() {
    const user = currentUser();
    $("nav-signin").hidden = !!user;
    $("nav-account").hidden = !user;
    if (user) {
      const av = $("avatar-btn");
      av.textContent = initials(user.name); av.style.background = user.color || COLORS[0];
      $("menu-name").textContent = user.name; $("menu-email").textContent = user.email;
      $("profile-avatar").textContent = initials(user.name);
      $("profile-avatar").style.background = user.color || COLORS[0];
      $("profile-title").textContent = user.name;
      $("profile-subtitle").textContent = user.email + " · Member since " + new Date(user.createdAt).toLocaleDateString();
      $("pf-name").value = user.name; $("pf-email").value = user.email;
      pendingColor = user.color || COLORS[0]; renderSwatches(); renderRuns();
      const p = user.prefs || {};
      $("pref-speed").value = String(p.speed || 1); $("pref-size").value = String(p.size || 5);
      $("pref-autowrite").checked = !!p.autowrite; $("pref-paused").checked = !!p.paused;
    }
    return user;
  }
  function renderSwatches() {
    $("avatar-colors").innerHTML = COLORS.map(c =>
      `<button type="button" class="swatch" role="radio" aria-checked="${c === pendingColor}" aria-label="Avatar colour ${c}" data-color="${c}" style="background:${c}"></button>`).join("");
    document.querySelectorAll(".swatch").forEach(b => b.onclick = () => { pendingColor = b.dataset.color; renderSwatches(); });
  }
  function renderRuns() {
    const user = currentUser(); if (!user) return;
    const runs = AuthStore.listRuns(localStorage, user.email);
    $("runs-count").textContent = runs.length ? runs.length + " saved" : "";
    $("runs-list").innerHTML = runs.length ? runs.map(r => `
      <li><h4>${esc(r.name)}</h4>
      <p>${new Date(r.savedAt).toLocaleString()} · ${r.state.size} nodes · tick ${r.state.tick} · ${r.state.metrics.writes} writes · ${r.state.metrics.elections} elections · invariants ${Object.values(r.state.invariants).every(Boolean) ? "holding" : "violated"}</p>
      <div class="btn-row"><button class="btn small" data-load="${r.id}">Load run</button>
      <button class="btn small danger" data-del="${r.id}">Delete</button></div></li>`).join("")
      : `<li><p>No saved runs yet. Use Save run in the console event log.</p></li>`;
    document.querySelectorAll("[data-load]").forEach(b => b.onclick = () => {
      const run = AuthStore.listRuns(localStorage, user.email).find(r => r.id === b.dataset.load);
      if (run) { window.__raft.restore(run.state); closeProfile(); document.getElementById("console").scrollIntoView(); toast(`Loaded run "${run.name}".`); }
    });
    document.querySelectorAll("[data-del]").forEach(b => b.onclick = () => {
      AuthStore.deleteRun(localStorage, user.email, b.dataset.del); renderRuns(); toast("Run deleted.");
    });
  }

  function setMode(next) {
    mode = next; resetCode = null;
    $("reset-fields").hidden = next !== "forgot";
    $("auth-name-field").hidden = next !== "signup";
    $("auth-password-field").hidden = next === "forgot";
    $("auth-options").hidden = next !== "signin";
    $("tab-signin").setAttribute("aria-selected", String(next === "signin"));
    $("tab-signup").setAttribute("aria-selected", String(next === "signup"));
    $("auth-title").textContent = next === "signup" ? "Create account" : next === "forgot" ? "Reset password" : "Sign in";
    $("auth-sub").textContent = next === "signup" ? "Save runs and preferences in this browser."
      : next === "forgot" ? "We will generate a demo reset code for this browser." : "Welcome back to RaftLab.";
    $("auth-submit").textContent = next === "signup" ? "Create account" : next === "forgot" ? "Send reset code" : "Sign in";
    $("auth-error").textContent = "";
    $("auth-password").autocomplete = next === "signup" ? "new-password" : "current-password";
  }
  function openAuth(next = "signin") { setMode(next); $("auth-overlay").hidden = false; $("auth-email").focus(); }
  function closeAuth() { $("auth-overlay").hidden = true; }
  function openProfile(target) {
    if (!currentUser()) { openAuth("signin"); toast("Sign in to view your profile."); return; }
    refreshAccount();
    document.querySelectorAll(".hero, .section:not(.profile-view), footer").forEach(el => el.hidden = true);
    $("profile-view").hidden = false;
    window.scrollTo(0, 0);
    if (target === "runs") $("runs-card").scrollIntoView();
    if (target === "settings") $("settings-card").scrollIntoView();
  }
  function closeProfile() {
    document.querySelectorAll(".hero, .section:not(.profile-view), footer").forEach(el => el.hidden = false);
    $("profile-view").hidden = true;
  }
  function afterSignIn(user, remember) {
    setSession(user.email, remember); closeAuth(); refreshAccount();
    if (user.prefs) window.__raft.applyPrefs(user.prefs);
    toast(`Signed in as ${user.name}.`);
  }

  $("nav-signin").onclick = () => openAuth("signin");
  $("auth-close").onclick = closeAuth;
  $("auth-overlay").addEventListener("click", e => { if (e.target === $("auth-overlay")) closeAuth(); });
  $("tab-signin").onclick = () => setMode("signin");
  $("tab-signup").onclick = () => setMode("signup");
  $("forgot-link").onclick = () => setMode("forgot");
  $("toggle-password").onclick = () => {
    const input = $("auth-password"), show = input.type === "password";
    input.type = show ? "text" : "password";
    $("toggle-password").textContent = show ? "Hide" : "Show";
    $("toggle-password").setAttribute("aria-pressed", String(show));
  };
  $("auth-form").onsubmit = e => {
    e.preventDefault();
    const email = $("auth-email").value, password = $("auth-password").value;
    if (mode === "forgot") {
      if (!resetCode) {
        if (!AuthStore.getUser(localStorage, email)) { $("auth-error").textContent = "No account exists for this email."; return; }
        resetCode = String(Math.floor(100000 + Math.random() * 900000));
        $("reset-note").textContent = `Demo reset code for ${email}: ${resetCode} (shown here because this demo has no email service).`;
        $("auth-submit").textContent = "Reset password";
        return;
      }
      if ($("reset-code").value.trim() !== resetCode) { $("auth-error").textContent = "Reset code does not match."; return; }
      const r = AuthStore.resetPassword(localStorage, email, $("reset-password").value);
      if (r.error) { $("auth-error").textContent = r.error; return; }
      setMode("signin"); toast("Password reset. Sign in with your new password.");
      return;
    }
    const r = mode === "signup"
      ? AuthStore.signUp(localStorage, $("auth-name").value, email, password)
      : AuthStore.signIn(localStorage, email, password);
    if (r.error) { $("auth-error").textContent = r.error; return; }
    afterSignIn(r.user, mode === "signup" ? true : $("auth-remember").checked);
  };

  $("avatar-btn").onclick = () => {
    const menu = $("avatar-menu"), open = menu.hidden;
    menu.hidden = !open; $("avatar-btn").setAttribute("aria-expanded", String(open));
  };
  document.addEventListener("click", e => {
    if (!$("nav-account").contains(e.target)) { $("avatar-menu").hidden = true; $("avatar-btn").setAttribute("aria-expanded", "false"); }
  });
  document.querySelectorAll("[data-menu]").forEach(b => b.onclick = () => {
    $("avatar-menu").hidden = true;
    if (b.dataset.menu === "signout") signOut();
    else openProfile(b.dataset.menu === "profile" ? null : b.dataset.menu);
  });
  function signOut() {
    localStorage.removeItem("raftlab.session"); sessionStorage.removeItem("raftlab.session");
    closeProfile(); refreshAccount(); toast("Signed out.");
  }
  $("sign-out").onclick = signOut;
  $("profile-back").onclick = closeProfile;

  $("profile-form").onsubmit = e => {
    e.preventDefault();
    const user = currentUser(); if (!user) return;
    const oldEmail = user.email, newEmail = $("pf-email").value.trim().toLowerCase();
    const r = AuthStore.updateProfile(localStorage, oldEmail, { name: $("pf-name").value, email: newEmail, color: pendingColor });
    if (r.error) { $("pf-error").textContent = r.error; return; }
    $("pf-error").textContent = "";
    if (newEmail !== oldEmail) {
      const runs = localStorage.getItem("raftlab.runs." + oldEmail);
      if (runs) { localStorage.setItem("raftlab.runs." + newEmail, runs); localStorage.removeItem("raftlab.runs." + oldEmail); }
      setSession(newEmail, !!localStorage.getItem("raftlab.session"));
    }
    refreshAccount(); toast("Profile saved.");
  };
  $("pref-save").onclick = () => {
    const user = currentUser(); if (!user) return;
    const prefs = { speed: Number($("pref-speed").value), size: Number($("pref-size").value),
      autowrite: $("pref-autowrite").checked, paused: $("pref-paused").checked };
    AuthStore.updateProfile(localStorage, user.email, { prefs });
    window.__raft.applyPrefs(prefs); toast("Preferences saved and applied.");
  };
  $("password-form").onsubmit = e => {
    e.preventDefault();
    const user = currentUser(); if (!user) return;
    const r = AuthStore.changePassword(localStorage, user.email, $("pw-current").value, $("pw-new").value);
    $("pw-error").textContent = r.error || "";
    if (!r.error) { $("pw-current").value = ""; $("pw-new").value = ""; toast("Password changed."); }
  };
  $("delete-account").onclick = () => {
    const user = currentUser(); if (!user) return;
    if (!window.confirm("Delete your demo account and all saved runs from this browser?")) return;
    AuthStore.deleteAccount(localStorage, user.email);
    signOut(); toast("Account deleted.");
  };

  $("save-run").onclick = () => {
    const user = currentUser();
    if (!user) { openAuth("signup"); toast("Create an account to save this run."); return; }
    const state = window.__raft.serialize();
    const name = $("run-name").value.trim() || `Run at tick ${state.tick}`;
    AuthStore.saveRun(localStorage, user.email, { id: "run-" + Date.now(), name, savedAt: Date.now(), state });
    $("run-name").value = "";
    toast(`Saved run "${name}". Find it in your profile.`);
  };

  const openHelp = e => { if (e) e.preventDefault(); $("help-overlay").hidden = false; $("help-close").focus(); };
  $("nav-help").onclick = openHelp;
  $("foot-help").onclick = openHelp;
  $("help-close").onclick = () => $("help-overlay").hidden = true;
  $("help-overlay").addEventListener("click", e => { if (e.target === $("help-overlay")) $("help-overlay").hidden = true; });
  document.addEventListener("keydown", e => {
    if (e.key === "Escape") { closeAuth(); $("help-overlay").hidden = true; $("avatar-menu").hidden = true; }
  });

  const restored = refreshAccount();
  if (restored && restored.prefs) window.__raft.applyPrefs(restored.prefs);
}
