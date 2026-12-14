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
  .wrap { max-width: 1180px; margin: 0 auto; padding: 24px 16px 60px; }
  header { display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px; margin-bottom:20px; }
  h1 { margin:0; font-size:22px; }
  h3 { margin:14px 0 6px; font-size:13px; color:#a9c4eb; text-transform:uppercase; letter-spacing:0.04em; }
  .pill { font-size:12px; padding:4px 10px; border-radius:999px; background:#1c2739; border:1px solid var(--border); color:var(--accent); display:inline-block; }
  .pill.ok { color:#86efac; border-color:#1f5133; background:#0d2918; }
  .pill.warn { color:#fcd34d; border-color:#5a4112; background:#2b1f09; }
  .grid { display:grid; grid-template-columns: 1.05fr 0.95fr; gap:16px; margin-bottom:20px; }
  @media (max-width: 920px) { .grid { grid-template-columns: 1fr; } }
  .card { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px; }
  h2 { margin:0 0 12px; font-size:16px; color:#cfe2ff; }
  label { display:block; font-size:12px; color:var(--muted); margin:10px 0 4px; }
  input, select { width:100%; padding:9px 10px; border-radius:8px; border:1px solid var(--border); background:#0d131d; color:var(--text); font-size:14px; }
  .row { display:grid; grid-template-columns: 1fr 1fr; gap:10px; }
  .toolbar { display:flex; gap:8px; flex-wrap:wrap; align-items:center; }
  button { cursor:pointer; border:0; border-radius:8px; padding:9px 14px; font-weight:600; font-size:13px; background:var(--accent); color:#04111d; }
  button.sec { background:#1f2c40; color:var(--text); border:1px solid var(--border); }
  button.danger { background:#3a1820; color:#fda4af; border:1px solid #6b2332; }
  .list { max-height: 240px; overflow:auto; display:flex; flex-direction:column; gap:8px; margin-top:8px; }
  .item { padding:10px; border-radius:8px; background:#0d131d; border:1px solid var(--border); display:flex; justify-content:space-between; align-items:center; gap:10px; }
  .poster { width:36px; height:52px; object-fit:cover; border-radius:4px; background:#192334; flex-shrink:0; }
  .meta { font-size:12px; color:var(--muted); margin-top:2px; word-break:break-word; }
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
      <div class="meta">Colab T4 · 14-Voice Khmer Cast Bank · Demucs M&amp;E · Stremio Addons</div>
    </div>
    <div class="pill" id="stremioUrl">Stremio: loading...</div>
  </header>

  <div class="grid">
    <section class="card">
      <h2>1. Pick Movie &amp; Addon Stream</h2>
      <div class="row">
        <div>
          <label>Addon Source</label>
          <select id="addonSource" onchange="onSourceChange()">
            <option value="all">All Addons (111477 + FlyStream + MkvBase + ArrowTV)</option>
          </select>
        </div>
        <div class="row">
          <div>
            <label>Type</label>
            <select id="mediaType" onchange="toggleEpisodeInput()">
              <option value="movie" selected>Movie</option>
              <option value="series">Series</option>
            </select>
          </div>
          <div id="epWrap" style="display:none;">
            <label>Season:Episode</label>
            <input id="seasonEp" value="1:1" placeholder="1:1" />
          </div>
        </div>
      </div>

      <div id="customAddonWrap" style="display:none;">
        <label>Custom Stremio Addon URL (stremio:// or https://.../manifest.json)</label>
        <input id="customAddonUrl" placeholder="https://.../manifest.json" onchange="saveCustomAddon()" />
      </div>

      <div class="toolbar" style="margin-top:10px;">
        <input id="movieQ" style="flex:1; min-width:180px;" placeholder="Search movie title or IMDb ID (e.g. Peabody, tt0864835)..." onkeydown="if(event.key==='Enter'){event.preventDefault();loadCatalog();}" />
        <button class="sec" onclick="loadCatalog()">Search</button>
        <button class="sec" onclick="loadCatalog(true)">Trending</button>
      </div>
      <div class="list" id="movieList"></div>

      <div style="display:flex; justify-content:space-between; align-items:center; margin-top:12px;">
        <h3 style="margin:0;">Video Streams</h3>
        <button class="sec" style="padding:5px 10px; font-size:12px;" onclick="loadStreamsForCurrent()">Fetch Streams</button>
      </div>
      <div class="list" id="streamList"><div class="meta">Pick a movie or click "Fetch Streams" after entering an IMDb ID.</div></div>
    </section>

    <section class="card">
      <h2>2. Khmer Subtitle &amp; Queue Job</h2>
      <div class="toolbar">
        <input id="q" style="flex:1; min-width:160px;" placeholder="Search AutoSub cache (title or tt...)..." onkeydown="if(event.key==='Enter'){event.preventDefault();loadAutosub();}" />
        <button class="sec" onclick="loadAutosub()">Search Sub</button>
      </div>
      <div class="list" id="autosubList" style="max-height:170px;"></div>

      <form onsubmit="submitJob(event)" style="margin-top:10px;">
        <label>Title</label>
        <input id="title" required placeholder="Mr. Peabody &amp; Sherman" />
        <div class="row">
          <div>
            <label>IMDb / Media ID</label>
            <input id="media_id" placeholder="tt0864835" />
          </div>
          <div>
            <label>AutoSub Cache Key</label>
            <input id="autosub_key" required placeholder="Select above or auto-matched" />
          </div>
        </div>
        <label>Direct Video URL (Auto-filled from Addon Stream or paste URL)</label>
        <input id="video_url" required placeholder="https://... or http://127.0.0.1:7220/dl/..." />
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
const savedCustom = localStorage.getItem('khmer_autodub_custom_addon') || '';
if (savedCustom) document.getElementById('customAddonUrl').value = savedCustom;

function esc(s) {
  return String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

function saveCustomAddon() {
  localStorage.setItem('khmer_autodub_custom_addon', document.getElementById('customAddonUrl').value.trim());
}

function onSourceChange() {
  const src = document.getElementById('addonSource').value;
  document.getElementById('customAddonWrap').style.display = src === 'custom' ? 'block' : 'none';
}

function toggleEpisodeInput() {
  const t = document.getElementById('mediaType').value;
  document.getElementById('epWrap').style.display = t === 'series' ? 'block' : 'none';
}

async function loadAddons() {
  const res = await fetch('/api/addons');
  const presets = await res.json();
  const sel = document.getElementById('addonSource');
  sel.innerHTML = '<option value="all">All Addons (111477 + FlyStream + MkvBase + ArrowTV + Telegram)</option>' +
    presets.map(p => `<option value="${esc(p.id)}">${esc(p.name)}</option>`).join('') +
    '<option value="custom">Custom Stremio URL (stremio:// or manifest.json)</option>';
}

async function loadCatalog(browseTrending = false) {
  const box = document.getElementById('movieList');
  box.innerHTML = '<div class="meta">Searching catalog...</div>';
  const q = browseTrending ? '' : document.getElementById('movieQ').value.trim();
  const type = document.getElementById('mediaType').value;
  const source = document.getElementById('addonSource').value;
  const custom = document.getElementById('customAddonUrl').value.trim();
  const url = '/api/addon/catalog?type=' + encodeURIComponent(type) +
    '&source=' + encodeURIComponent(source) +
    '&q=' + encodeURIComponent(q) +
    (custom ? '&custom_url=' + encodeURIComponent(custom) : '');
  const res = await fetch(url);
  const data = await res.json();
  const metas = data.metas || [];
  if (!metas.length) {
    box.innerHTML = `<div class="meta">${esc(data.error || 'No movies found in catalog.')}</div>`;
    return;
  }
  box.innerHTML = metas.map(m => `
    <div class="item">
      <div style="display:flex; gap:10px; align-items:center; min-width:0;">
        ${m.poster ? `<img class="poster" src="${esc(m.poster)}" loading="lazy" alt="" />` : ''}
        <div style="min-width:0;">
          <div><strong>${esc(m.name)}</strong> ${m.year ? `<span class="meta">(${esc(m.year)})</span>` : ''}</div>
          <div class="meta">${esc(m.id)} · ${esc(m.source || '')}</div>
        </div>
      </div>
      <button class="sec" onclick='pickMovie(${JSON.stringify(m.name || "")}, ${JSON.stringify(m.id || "")}, ${JSON.stringify(m.type || "movie")})'>Select</button>
    </div>
  `).join('');
}

async function pickMovie(title, mediaId, mediaType) {
  document.getElementById('title').value = title;
  document.getElementById('media_id').value = mediaId;
  document.getElementById('mediaType').value = mediaType === 'series' ? 'series' : 'movie';
  toggleEpisodeInput();
  document.getElementById('q').value = mediaId || title;
  await Promise.all([
    loadAutosub(true, title),
    loadStreams(mediaId, mediaType),
  ]);
}

async function loadStreamsForCurrent() {
  const mediaId = document.getElementById('media_id').value.trim() || document.getElementById('movieQ').value.trim();
  const mediaType = document.getElementById('mediaType').value;
  await loadStreams(mediaId, mediaType);
}

async function loadStreams(mediaId, mediaType = 'movie') {
  const box = document.getElementById('streamList');
  if (!mediaId) {
    box.innerHTML = '<div class="meta">Enter or select an IMDb / Media ID first.</div>';
    return;
  }
  let targetId = mediaId;
  if (mediaType === 'series' && !mediaId.includes(':')) {
    const ep = (document.getElementById('seasonEp').value || '1:1').trim();
    if (ep) targetId = mediaId + ':' + ep;
  }
  box.innerHTML = '<div class="meta">Querying addons for streams (' + esc(targetId) + ')...</div>';
  const source = document.getElementById('addonSource').value;
  const custom = document.getElementById('customAddonUrl').value.trim();
  const url = '/api/addon/streams?type=' + encodeURIComponent(mediaType) +
    '&id=' + encodeURIComponent(targetId) +
    '&source=' + encodeURIComponent(source) +
    (custom ? '&custom_url=' + encodeURIComponent(custom) : '');
  const res = await fetch(url);
  const data = await res.json();
  const streams = data.streams || [];
  if (!streams.length) {
    const errs = (data.errors || []).map(e => `${e.source}: ${e.error}`).join(' | ');
    box.innerHTML = `<div class="meta">No playable HTTP streams found.${errs ? ' (' + esc(errs) + ')' : ''}</div>`;
    return;
  }
  box.innerHTML = streams.map(s => {
    const tags = [
      s.source,
      s.size_gb != null ? (s.size_gb + ' GB') : null,
      s.is_h264 ? 'H264' : null,
      s.is_mp4 ? 'MP4' : (s.is_hls ? 'HLS' : 'MKV'),
    ].filter(Boolean).join(' · ');
    const badgeCls = s.oversized ? 'warn' : (s.is_mp4 && !s.is_hls ? 'ok' : '');
    const note = s.oversized ? 'Over 9.8GB cap (will transcode)' : (s.is_mp4 && !s.is_hls ? 'Recommended fast MP4' : '');
    return `
      <div class="item">
        <div style="min-width:0; flex:1;">
          <div>
            <span class="pill ${badgeCls}">${esc(tags)}</span>
            ${note ? `<span class="meta" style="margin-left:6px;">${esc(note)}</span>` : ''}
          </div>
          <div class="meta" style="margin-top:4px;">${esc((s.title || s.name || s.url).replace(/\\n+/g, ' · '))}</div>
        </div>
        <button class="sec" onclick='useStream(${JSON.stringify(s.url)})'>Use</button>
      </div>
    `;
  }).join('');
}

function useStream(url) {
  document.getElementById('video_url').value = url;
  document.getElementById('formMsg').textContent = 'Stream URL loaded into queue form.';
}

async function loadAutosub(autoSelect = false, fallbackTitle = '') {
  const q = document.getElementById('q').value.trim();
  let res = await fetch('/api/autosub?q=' + encodeURIComponent(q));
  let data = await res.json();
  if ((!Array.isArray(data) || !data.length) && fallbackTitle && q !== fallbackTitle) {
    res = await fetch('/api/autosub?q=' + encodeURIComponent(fallbackTitle));
    data = await res.json();
  }
  const box = document.getElementById('autosubList');
  if (!Array.isArray(data) || !data.length) {
    box.innerHTML = '<div class="meta">No cached subtitles found for "' + esc(q || fallbackTitle) + '".</div>';
    return;
  }
  if (autoSelect && data[0] && data[0].cache_key) {
    document.getElementById('autosub_key').value = data[0].cache_key;
    document.getElementById('formMsg').textContent = 'Auto-matched Khmer AutoSub key: ' + data[0].cache_key.slice(0, 12) + '...';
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
  if (mediaId) {
    loadStreams(mediaId, document.getElementById('mediaType').value);
  }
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

const openLogs = new Set();
let lastJobsRaw = '';

async function loadJobs() {
  const res = await fetch('/api/jobs');
  const raw = await res.text();
  if (raw === lastJobsRaw) return;
  lastJobsRaw = raw;
  const jobs = JSON.parse(raw);
  const box = document.getElementById('jobsList');
  const scrollMap = {};
  for (const d of box.querySelectorAll('details[data-job-id]')) {
    const id = d.dataset.jobId;
    if (d.open) {
      openLogs.add(id);
      const pre = d.querySelector('pre');
      if (pre) {
        const atBottom = pre.scrollTop + pre.clientHeight >= pre.scrollHeight - 16;
        scrollMap[id] = atBottom ? -1 : pre.scrollTop;
      }
    } else {
      openLogs.delete(id);
    }
  }
  if (!jobs.length) {
    box.innerHTML = '<div class="meta">No dubbing jobs yet.</div>';
    return;
  }
  box.innerHTML = jobs.map(j => {
    const pct = j.total_cues ? Math.round((j.progress_cues / j.total_cues) * 100) : 0;
    const cast = Object.entries(j.cast_map || {}).map(([k,v]) => `${k}: ${v}`).join(' · ');
    const isOpen = openLogs.has(j.id);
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
        ${j.log_tail ? `<details data-job-id="${esc(j.id)}" ${isOpen ? 'open' : ''} ontoggle="if(this.open)openLogs.add('${esc(j.id)}');else openLogs.delete('${esc(j.id)}');" style="margin-top:8px;"><summary class="meta" style="cursor:pointer;">Logs</summary><pre>${esc(j.log_tail)}</pre></details>` : ''}
      </div>
    `;
  }).join('');
  for (const d of box.querySelectorAll('details[data-job-id][open]')) {
    const id = d.dataset.jobId;
    const pre = d.querySelector('pre');
    if (!pre) continue;
    if (scrollMap[id] === undefined || scrollMap[id] === -1) {
      pre.scrollTop = pre.scrollHeight;
    } else {
      pre.scrollTop = scrollMap[id];
    }
  }
}

loadAddons();
loadCatalog(true);
loadAutosub();
loadJobs();
setInterval(loadJobs, 5000);
</script>
</body>
</html>
"""
