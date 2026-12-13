"""Single-page dark HTML UI for Khmer AutoDub Dashboard."""

DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Khmer AutoDub Studio</title>
<style>
  :root { color-scheme: dark; --bg:#0b0f17; --card:#131a26; --border:#233044; --text:#e6edf7; --muted:#93a4bd; --accent:#38bdf8; --ok:#22c55e; --warn:#f59e0b; --err:#ef4444; }
  * { box-sizing: border-box; }
  body { margin:0; font-family: system-ui, -apple-system, sans-serif; background:var(--bg); color:var(--text); }
  .wrap { max-width: 1120px; margin: 0 auto; padding: 24px 16px 60px; }
  header { display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px; margin-bottom:20px; }
  h1 { margin:0; font-size:22px; }
  .pill { font-size:12px; padding:4px 10px; border-radius:999px; background:#1c2739; border:1px solid var(--border); color:var(--accent); }
  .grid { display:grid; grid-template-columns: 1fr 1fr; gap:16px; margin-bottom:20px; }
  @media (max-width: 860px) { .grid { grid-template-columns: 1fr; } }
  .card { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px; }
  h2 { margin:0 0 12px; font-size:16px; color:#cfe2ff; }
  label { display:block; font-size:12px; color:var(--muted); margin:10px 0 4px; }
  input, select { width:100%; padding:9px 10px; border-radius:8px; border:1px solid var(--border); background:#0d131d; color:var(--text); font-size:14px; }
  .row { display:grid; grid-template-columns: 1fr 1fr; gap:10px; }
  button { cursor:pointer; border:0; border-radius:8px; padding:9px 14px; font-weight:600; font-size:13px; background:var(--accent); color:#04111d; }
  button.sec { background:#1f2c40; color:var(--text); border:1px solid var(--border); }
  button.danger { background:#3a1820; color:#fda4af; border:1px solid #6b2332; }
  .list { max-height: 360px; overflow:auto; display:flex; flex-direction:column; gap:8px; margin-top:10px; }
  .item { padding:10px; border-radius:8px; background:#0d131d; border:1px solid var(--border); display:flex; justify-content:space-between; align-items:center; gap:10px; }
  .meta { font-size:12px; color:var(--muted); margin-top:2px; }
  .jobs { display:flex; flex-direction:column; gap:10px; }
  .job { padding:14px; border-radius:10px; background:#0d131d; border:1px solid var(--border); }
  .job-top { display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; }
  .badge { font-size:11px; font-weight:700; padding:3px 8px; border-radius:6px; text-transform:uppercase; }
  .QUEUED,.TAGGING { background:#1e293b; color:#93c5fd; }
  .DUBBING,.MUXING,.UPLOADING { background:#3b2b0c; color:var(--warn); }
  .COMPLETED { background:#0d331d; color:var(--ok); }
  .FAILED,.CANCELLED { background:#3b141a; color:var(--err); }
  .bar { height:6px; background:#1c2536; border-radius:999px; overflow:hidden; margin:8px 0; }
  .bar > div { height:100%; background:var(--accent); transition: width 0.3s; }
  pre { background:#070a10; border:1px solid var(--border); border-radius:8px; padding:10px; font-size:11px; overflow:auto; max-height:180px; color:#b8c7de; }
  a { color:var(--accent); text-decoration:none; }
  .actions { display:flex; gap:8px; flex-wrap:wrap; margin-top:8px; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>Khmer AutoDub Studio</h1>
      <div class="meta">Colab T4 · 14-Voice Khmer Cast Bank · Demucs M&amp;E · Stremio Addon</div>
    </div>
    <div class="pill" id="stremioUrl">Stremio: loading...</div>
  </header>

  <div class="grid">
    <section class="card">
      <h2>1. Pick Khmer Subtitle (from AutoSub)</h2>
      <div style="display:flex; gap:8px;">
        <input id="q" placeholder="Search title or IMDb (e.g. Wildwood, Shrek, Damsel)..." />
        <button class="sec" onclick="loadAutosub()">Search</button>
      </div>
      <div class="list" id="autosubList"></div>
    </section>

    <section class="card">
      <h2>2. Queue Auto-Dub Job</h2>
      <form onsubmit="submitJob(event)">
        <label>Title</label>
        <input id="title" required placeholder="Wildwood (2026)" />
        <div class="row">
          <div>
            <label>IMDb / Media ID</label>
            <input id="media_id" placeholder="tt2056785" />
          </div>
          <div>
            <label>AutoSub Cache Key</label>
            <input id="autosub_key" required placeholder="Select from left panel" />
          </div>
        </div>
        <label>Direct Video URL (Pixeldrain / R2 / MP4 / MKV)</label>
        <input id="video_url" required placeholder="https://pixeldrain.com/api/file/..." />
        <div class="row">
          <div>
            <label>Cast Mode</label>
            <select id="mode">
              <option value="llm-cast" selected>LLM Cast (14 Voices + Delivery)</option>
              <option value="cast-diarize">Audio Diarization Cast</option>
              <option value="auto-clone">Per-Cue Voice Clone</option>
            </select>
          </div>
          <div>
            <label>Output Format</label>
            <select id="output_format">
              <option value="mp4" selected>MP4 (H.264 Browser + Stremio)</option>
              <option value="mkv">MKV (Copy Video Stream)</option>
              <option value="mka">MKA (Khmer Audio Only)</option>
            </select>
          </div>
        </div>
        <div class="row">
          <div>
            <label>Diffusion Steps (6 fast, 8 quality)</label>
            <input id="steps" type="number" value="8" min="4" max="15" />
          </div>
          <div>
            <label>SFX Bed Gain</label>
            <input id="bed_volume" type="number" step="0.05" value="1.30" />
          </div>
        </div>
        <div class="row">
          <div>
            <label>Test Slice (seconds, blank = full movie)</label>
            <input id="max_seconds" type="number" placeholder="e.g. 180 for 3-min test" />
          </div>
          <div style="display:flex; align-items:flex-end;">
            <button type="submit" style="width:100%;">Queue Colab T4 Dub</button>
          </div>
        </div>
      </form>
      <div id="formMsg" class="meta" style="margin-top:8px;"></div>
    </section>
  </div>

  <section class="card">
    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:10px;">
      <h2 style="margin:0;">3. Dubbing Queue &amp; Completed Releases</h2>
      <button class="sec" onclick="loadJobs()">Refresh</button>
    </div>
    <div class="jobs" id="jobsList"></div>
  </section>
</div>

<script>
document.getElementById('stremioUrl').textContent = 'Stremio Manifest: ' + location.origin + '/manifest.json';

function esc(s) {
  return String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

async function loadAutosub() {
  const q = document.getElementById('q').value.trim();
  const res = await fetch('/api/autosub?q=' + encodeURIComponent(q));
  const data = await res.json();
  const box = document.getElementById('autosubList');
  if (!Array.isArray(data) || !data.length) {
    box.innerHTML = '<div class="meta">No cached subtitles found.</div>';
    return;
  }
  box.innerHTML = data.map(r => `
    <div class="item">
      <div>
        <div><strong>${esc(r.media_title || r.media_id)}</strong> <span class="meta">(${esc(r.media_id)})</span></div>
        <div class="meta">${r.cue_count} cues · ${esc(r.style)} · ${esc(r.cache_key.slice(0,10))}...</div>
      </div>
      <button class="sec" onclick='pickTrack(${JSON.stringify(r.media_title || "")}, ${JSON.stringify(r.media_id || "")}, ${JSON.stringify(r.cache_key)})'>Use</button>
    </div>
  `).join('');
}

function pickTrack(title, mediaId, key) {
  document.getElementById('title').value = title;
  document.getElementById('media_id').value = mediaId;
  document.getElementById('autosub_key').value = key;
}

async function submitJob(ev) {
  ev.preventDefault();
  const msg = document.getElementById('formMsg');
  const maxSecVal = document.getElementById('max_seconds').value.trim();
  const payload = {
    title: document.getElementById('title').value.trim(),
    media_id: document.getElementById('media_id').value.trim(),
    autosub_key: document.getElementById('autosub_key').value.trim(),
    video_url: document.getElementById('video_url').value.trim(),
    mode: document.getElementById('mode').value,
    output_format: document.getElementById('output_format').value,
    steps: Number(document.getElementById('steps').value || 8),
    bed_volume: Number(document.getElementById('bed_volume').value || 1.3),
    separate: true,
    max_seconds: maxSecVal ? Number(maxSecVal) : null
  };
  const res = await fetch('/api/jobs', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(payload)
  });
  const data = await res.json();
  msg.textContent = res.ok ? 'Queued job #' + data.id : ('Error: ' + (data.error || res.status));
  loadJobs();
}

async function jobAction(id, action) {
  await fetch('/api/jobs/' + encodeURIComponent(id) + '/' + action, {method:'POST'});
  loadJobs();
}

async function loadJobs() {
  const res = await fetch('/api/jobs');
  const jobs = await res.json();
  const box = document.getElementById('jobsList');
  if (!jobs.length) {
    box.innerHTML = '<div class="meta">No dubbing jobs yet.</div>';
    return;
  }
  box.innerHTML = jobs.map(j => {
    const pct = j.total_cues ? Math.round((j.progress_cues / j.total_cues) * 100) : 0;
    const cast = Object.entries(j.cast_map || {}).map(([k,v]) => `${k}: ${v}`).join(' · ');
    return `
      <div class="job">
        <div class="job-top">
          <div>
            <strong>${esc(j.title)}</strong> <span class="meta">(${esc(j.media_id || j.id)} · ${esc(j.mode)} · ${esc(j.output_format)})</span>
          </div>
          <span class="badge ${esc(j.state)}">${esc(j.state)} ${j.total_cues ? `${j.progress_cues}/${j.total_cues} (${pct}%)` : ''}</span>
        </div>
        ${j.total_cues ? `<div class="bar"><div style="width:${pct}%"></div></div>` : ''}
        ${cast ? `<div class="meta">Cast: ${esc(cast)}</div>` : ''}
        ${j.error ? `<div class="meta" style="color:var(--err);">Error: ${esc(j.error)}</div>` : ''}
        <div class="actions">
          ${j.pixeldrain_url ? `<a class="pill" target="_blank" href="${esc(j.pixeldrain_url)}">Watch on Pixeldrain</a>` : ''}
          ${j.pixeldrain_direct ? `<a class="pill" target="_blank" href="${esc(j.pixeldrain_direct)}">Direct Stream URL</a>` : ''}
          ${['QUEUED','TAGGING','DUBBING','MUXING','UPLOADING'].includes(j.state) ? `<button class="danger" onclick="jobAction('${esc(j.id)}','cancel')">Cancel</button>` : ''}
          ${['FAILED','CANCELLED'].includes(j.state) ? `<button class="sec" onclick="jobAction('${esc(j.id)}','retry')">Retry</button>` : ''}
        </div>
        ${j.log_tail ? `<details style="margin-top:8px;"><summary class="meta" style="cursor:pointer;">Logs</summary><pre>${esc(j.log_tail)}</pre></details>` : ''}
      </div>
    `;
  }).join('');
}

loadAutosub();
loadJobs();
setInterval(loadJobs, 5000);
</script>
</body>
</html>
"""
