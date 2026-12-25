/**
 * Page 03 (Swarm) — Dual-Swarm Topology Inspector, L3 Meta-Evolution Ledger,
 * 4-Arm & 3-Arm Ablation Tables, and Unified EventBus Feed.
 */

import { AGENT_DOCS, state } from './state.js';

export function renderSwarmPage() {
  const b = state.bundle;
  showAgentDoc('swarm_a');

  const ledger = b.l3_meta_ledger || [];
  const l3El = document.getElementById('l3LedgerList');
  if (!ledger.length) {
    l3El.innerHTML = '<div class="muted">No L3 meta-evolution records yet.</div>';
  } else {
    l3El.innerHTML = ledger
      .map((d) => {
        const badge = d.promoted
          ? '<span class="badge badge-emerald">PROMOTED</span>'
          : '<span class="badge badge-rose">AUTO-ROLLBACK</span>';
        const mb = d.metrics_before || {};
        const ma = d.metrics_after || {};
        return `
          <div style="padding:14px;border-radius:14px;background:var(--surface-subtle);border:1px solid ${d.promoted ? 'var(--border)' : 'rgba(225,29,72,0.28)'};">
            <div class="row-between">
              <strong class="mono" style="font-size:12.5px;">${d.from_version} &rarr; ${ma.version || d.to_version}</strong>
              ${badge}
            </div>
            <p class="muted" style="margin:6px 0 8px;">${d.rationale}</p>
            <div class="mono" style="font-size:11.5px;color:#1d1d1f;">
              Hit Rate: ${(mb.valid_hit_rate * 100).toFixed(0)}% &rarr; ${(ma.valid_hit_rate * 100).toFixed(0)}% &nbsp;|&nbsp;
              Best: ${mb.best_speedup}× &rarr; ${ma.best_speedup}× &nbsp;|&nbsp;
              Speedup/min: ${mb.speedup_per_min} &rarr; ${ma.speedup_per_min}
            </div>
          </div>
        `;
      })
      .join('');
  }

  renderArch4AblationTable();
  renderAblationTable();
  renderEventFeed();
}

export function renderArch4AblationTable() {
  const ab4 = state.bundle.dual_rsi_4arm_ablation;
  const tbl = document.getElementById('arch4AblationTable');
  const badge = document.getElementById('arch4GainBadge');
  if (!tbl) return;
  if (!ab4 || !ab4.arms?.length) {
    tbl.innerHTML = '<tr><td class="muted">Awaiting 4-Arm Dual-RSI architecture ablation telemetry...</td></tr>';
    return;
  }
  if (badge) {
    badge.textContent = `${ab4.gain_arch4_vs_arch1_e2e_md}× vs Arch-1 Cold · ${ab4.gain_arch4_vs_arch2_e2e_md}× vs Arch-2 Greedy`;
  }
  tbl.innerHTML = `
    <thead>
      <tr>
        <th>Architecture Arm</th>
        <th>Hit Rate</th>
        <th>416-Atom Kernel</th>
        <th>3,328-Atom Scale</th>
        <th>E2E 600K MD (ms/step)</th>
        <th>20s Budget Sampling</th>
        <th>Pareto QD</th>
      </tr>
    </thead>
    <tbody>
      ${ab4.arms
        .map((a, idx) => {
          const isBest = idx === ab4.arms.length - 1;
          return `
            <tr style="${isBest ? 'background:var(--emerald-soft);' : ''}">
              <td>
                <strong class="mono" style="font-size:12px;">${a.arch}</strong>
                <div class="muted" style="font-size:11.5px;">${a.label}</div>
                <div class="muted" style="font-size:11px;color:${isBest ? 'var(--emerald)' : 'var(--ink-tertiary)'};">${a.blocked_bad_trial}</div>
              </td>
              <td><span class="badge ${a.valid_trial_hit_rate_pct >= 99 ? 'badge-emerald' : 'badge-rose'}">${a.valid_trial_hit_rate_pct.toFixed(0)}%</span></td>
              <td class="mono"><strong>${a.kernel_ms_416.toFixed(3)} ms</strong></td>
              <td class="mono">${a.kernel_ms_3328.toFixed(2)} ms</td>
              <td class="mono"><strong>${a.e2e_600k_md_ms_per_step.toFixed(2)} ms</strong></td>
              <td class="mono" style="color:${isBest ? 'var(--emerald)' : 'inherit'};"><strong>${a.ps_achievable_in_20s_3seeds.toFixed(2)} ps</strong></td>
              <td><span class="badge ${a.pareto_multiscale_optimal ? 'badge-emerald' : 'badge-gray'}">${a.pareto_multiscale_optimal ? '✓ OPTIMAL' : 'Sub-optimal'}</span></td>
            </tr>`;
        })
        .join('')}
    </tbody>
  `;
}

export function renderAblationTable() {
  const ab = state.bundle.rsi_3arm_ablation;
  const tbl = document.getElementById('ablationTable');
  if (!tbl) return;
  if (!ab || !ab.arms?.length) {
    tbl.innerHTML = '<tr><td class="muted">Awaiting 3-Arm RSI ablation telemetry...</td></tr>';
    return;
  }
  tbl.innerHTML = `
    <thead>
      <tr>
        <th>Arm / Swarm Topology</th>
        <th>Valid Hit Rate</th>
        <th>Best Verified Speedup</th>
        <th>Efficiency (Speedup/min)</th>
        <th>Executed Trials &amp; KDA² Verdicts</th>
      </tr>
    </thead>
    <tbody>
      ${ab.arms
        .map((a) => {
          const hitPct = (a.valid_hit_rate * 100).toFixed(0);
          const trialsHtml = (a.trials || [])
            .map(
              (t) =>
                `<span class="badge ${t.passed ? 'badge-emerald' : 'badge-rose'}" style="margin:2px 4px 2px 0;">${t.passed ? '✓' : '✗'} ${t.trial}${t.passed ? ' (' + t.speedup.toFixed(2) + '×)' : ' [' + (t.reject_reason || 'REJECT') + ']'}</span>`
            )
            .join('');
          return `
            <tr>
              <td class="mono"><strong>${a.arm}</strong></td>
              <td><span class="badge ${a.valid_hit_rate >= 0.99 ? 'badge-emerald' : 'badge-amber'}">${hitPct}% (${a.valid_trials}/${a.total_trials})</span></td>
              <td class="mono"><strong>${a.best_verified_speedup.toFixed(2)}×</strong></td>
              <td class="mono">${a.speedup_per_min.toFixed(1)} / min</td>
              <td>${trialsHtml}</td>
            </tr>`;
        })
        .join('')}
    </tbody>
  `;
}

export function showAgentDoc(key) {
  const info = AGENT_DOCS[key] || AGENT_DOCS.swarm_a;
  document.getElementById('agentInspectorBox').innerHTML = `
    <div class="row-between" style="margin-bottom:6px;">
      <strong>${info.title}</strong>
      <span class="badge badge-blue">${info.badge}</span>
    </div>
    <div class="muted" style="line-height:1.5;">${info.body}</div>
  `;
}

export function renderEventFeed() {
  const events = (state.bundle.events || []).filter((e) => {
    if (state.eventFilter === 'all') return true;
    const sw = String(e.swarm || '');
    if (state.eventFilter === 'swarm_a_infra') return sw.startsWith('swarm_a');
    if (state.eventFilter === 'swarm_b_science') return sw.startsWith('swarm_b');
    return sw === state.eventFilter || sw === 'dual_swarm';
  });
  const feed = document.getElementById('eventFeed');
  if (!events.length) {
    feed.innerHTML = '<div class="muted">No events match this filter.</div>';
    return;
  }
  feed.innerHTML = events
    .slice()
    .reverse()
    .map((ev) => {
      const evType = String(ev.event_type || ev.kind || 'event');
      const evLvl = String(ev.rsi_level || 'L1_ARTIFACT');
      const evAgent = String(ev.agent_id || ev.hardware || 'evomatter');
      const evSummary = String(ev.summary || ev.detail || ev.title || '');
      const evTs = String(ev.timestamp_utc || ev.ts || '').replace('T', ' ').slice(0, 19);
      const lvlBadge =
        evLvl === 'L3_SWARM_ARCH'
          ? 'badge-indigo'
          : evLvl === 'L2_STRATEGY'
          ? 'badge-amber'
          : evType.includes('reject') || evType.includes('rollback')
          ? 'badge-rose'
          : 'badge-emerald';
      return `
        <div class="event-item">
          <div class="row-between" style="margin-bottom:4px;">
            <div>
              <span class="badge ${lvlBadge}">${evLvl}</span>
              <strong style="margin-left:6px;">${evType}</strong>
              <span class="muted mono" style="margin-left:6px;">@${evAgent}</span>
            </div>
            <span class="mono muted" style="font-size:11px;">${evTs}</span>
          </div>
          <div>${evSummary}</div>
        </div>
      `;
    })
    .join('');
}
