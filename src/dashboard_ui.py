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
  .QUEUED,.TRANSLATING_SUB,.TAGGING { background:#1e293b; color:#93c5fd; }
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
      <div class="meta">Colab GPU Pool (Free T4 + Paid L4/A100/G4) · 14-Voice Khmer Cast Bank · Demucs M&amp;E · Stremio Addons</div>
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
            <option value="arrowtv" selected>ArrowTV Ultra (Local 7195)</option>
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

      <div id="metaCastBox" class="list" style="display:none; max-height:240px; margin-top:10px; border:1px solid var(--border); border-radius:8px; padding:10px; background:#0b101b;"></div>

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
            <label>AutoSub Cache Key (optional if IMDb ID is set)</label>
            <input id="autosub_key" placeholder="Leave blank to auto-translate via AutoSub" />
          </div>
        </div>
        <label>Direct Video URL (Auto-filled from Addon Stream or paste URL)</label>
        <input id="video_url" required placeholder="https://... or http://127.0.0.1:7220/dl/..." />
        <div class="row">
          <div>
            <label>Cast Mode</label>
            <select id="mode" onchange="onModeChange()">
              <option value="llm-cast" selected>LLM Cast (Auto-Match Voice Bank to Original Audio)</option>
              <option value="clone-actors">Clone Original Actors (Character-Locked Movie Voices)</option>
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
            <label>Subtitle Source</label>
            <select id="subtitle_source">
              <option value="autosub" selected>AutoSub / OpenSubtitles (Fast)</option>
              <option value="transcribe">Transcribe Audio First (Colab Whisper + WavLM)</option>
            </select>
          </div>
          <div>
            <label>Source Audio Language</label>
            <select id="audio_lang">
              <option value="eng" selected>English (eng)</option>
              <option value="auto">Auto-detect (Multilingual)</option>
              <option value="hin">Hindi (hin)</option>
              <option value="zho">Chinese (zho)</option>
              <option value="kor">Korean (kor)</option>
              <option value="jpn">Japanese (jpn)</option>
              <option value="tha">Thai (tha)</option>
            </select>
          </div>
        </div>
        <div class="row">
          <div>
            <label>Voice Bank Profile (Animation vs Human)</label>
            <select id="voice_profile">
              <option value="auto" selected>Auto (Detect Animation vs Live-Action)</option>
              <option value="animation">Animation Voices</option>
              <option value="human">Human Movie Voices</option>
            </select>
          </div>
          <div>
            <label>Colab GPU Runtime</label>
            <select id="gpu">
              <option value="T4" selected>Free Pool — T4 (Free Accounts Only · 0 Credits)</option>
              <option value="L4">Paid Turbo — L4 (~2.5× Faster · Paid Account Only)</option>
              <option value="A100">Paid Ultra — A100 (~3.5× Faster · Paid Account Only)</option>
              <option value="G4">Paid Blackwell — G4 96GB (~4.5× Faster · Paid Account Only)</option>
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
          <div style="display:flex; align-items:flex-end; gap:8px;">
            <button type="button" class="sec" onclick="previewCast()" style="flex:1;">Preview Cast</button>
            <button type="submit" style="flex:1.4;">Queue AutoDub Job</button>
          </div>
        </div>
        <div id="castPreviewBox" class="list" style="max-height:200px; display:none; margin-top:10px;"></div>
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

  <section class="card" style="margin-top:16px;">
    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:10px;">
      <h2 style="margin:0;">4. Studio Voice Bank Audition &amp; Selector</h2>
      <button class="sec" onclick="loadVoiceBank()">Refresh Voices</button>
    </div>
    <div id="voiceBankMsg" class="meta" style="margin-bottom:8px;">Click play on any individual voice or choose between candidates below.</div>
    <div class="jobs" id="voiceBankList"></div>
  </section>

  <section class="card" style="margin-top:16px;">
    <div style="display:flex; justify-content:space-between; align-items:center; gap:8px; flex-wrap:wrap; margin-bottom:10px;">
      <h2 style="margin:0;">5. Colab GPU Account Pool (Free T4 Pool + Paid On-Demand)</h2>
      <div style="display:flex; gap:8px; flex-wrap:wrap; align-items:center;">
        <a class="pill" target="_blank" rel="noopener" href="https://colab.research.google.com/">Open Colab ↗</a>
        <button class="sec" onclick="loadColabPool(true)">Check Live GPUs</button>
      </div>
    </div>
    <div id="colabPoolMsg" class="meta" style="margin-bottom:8px;">Free <strong>T4</strong> jobs rotate only across <code>FREE</code> accounts (0 credits). <strong>L4 / A100 / G4</strong> jobs attach to connected <code>PAID</code> runtimes or auto-fallback when enabled.</div>
    <div class="job" style="margin-bottom:10px; padding:10px 12px;">
      <div style="display:flex; gap:16px; flex-wrap:wrap; align-items:center;">
        <label style="display:flex; align-items:center; gap:6px; margin:0; cursor:pointer; color:var(--text);">
          <input id="chkAutoDisconnect" type="checkbox" style="width:auto;" checked onchange="savePoolSettings()" />
          <span>Auto-disconnect Paid GPU when queue finishes (saves Compute Units)</span>
        </label>
        <label style="display:flex; align-items:center; gap:6px; margin:0; cursor:pointer; color:var(--text);">
          <input id="chkFallbackT4" type="checkbox" style="width:auto;" checked onchange="savePoolSettings()" />
          <span>Auto-fallback Paid GPU (L4/A100/G4) → Free T4 Pool if no Paid GPU is connected</span>
        </label>
      </div>
    </div>
    <div class="jobs" id="colabPoolList"></div>
    <div class="job" style="margin-top:12px;">
      <strong>Connect Another Google / Paid Colab Account (e.g. <code>chumlayan95@gmail.com</code>)</strong>
      <div class="row" style="margin-top:6px;">
        <div>
          <label>Profile Name (No spaces)</label>
          <input id="oauthName" value="pro_chumlayan" placeholder="pro_chumlayan" />
        </div>
        <div>
          <label>Account Tier</label>
          <select id="oauthTier">
            <option value="paid" selected>Paid (L4 / A100 / G4 On-Demand Only)</option>
            <option value="free">Free Pool (T4 Only)</option>
          </select>
        </div>
      </div>
      <div class="toolbar" style="margin-top:10px;">
        <input id="oauthProxy" style="flex:1; min-width:180px;" placeholder="Optional proxy URL (e.g. http://127.0.0.1:7005 for Cambodia Proxy Pool)" />
        <button type="button" onclick="startColabOAuth()">1. Get Google Login Link</button>
      </div>
      <div id="oauthStep2" style="display:none; margin-top:10px; padding-top:10px; border-top:1px solid var(--border);">
        <div id="oauthLinkBox" style="margin-bottom:8px;"></div>
        <div class="toolbar">
          <input id="oauthCode" style="flex:1; min-width:220px;" placeholder="Paste Google authorization code here..." />
          <button type="button" onclick="finishColabOAuth()">2. Complete Sign-In</button>
        </div>
      </div>
      <div id="oauthMsg" class="meta" style="margin-top:8px;"></div>
    </div>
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
  const allOpt = presets.length > 1
    ? `<option value="all">All Addons (${presets.map(p => esc(p.name)).join(' + ')})</option>`
    : '';
  sel.innerHTML = allOpt +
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

let metaRolePicks = {};
let vbAllCandidates = [];

function _buildCastOptions(archs, selectedVal) {
  const modeOpts = `
    <optgroup label="Original Audio Modes">
      <option value="auto_match" ${selectedVal === 'auto_match' ? 'selected' : ''}>🎯 Auto-Match Khmer Voice (Age + Pitch)</option>
      <option value="clone_original" ${selectedVal === 'clone_original' ? 'selected' : ''}>🎙️ Clone Original Actor Voice</option>
    </optgroup>`;
  const roleOpts = (archs || []).map(
    a => `<option value="${esc(a)}" ${a === selectedVal ? 'selected' : ''}>${esc(a)}</option>`
  ).join('');
  const cands = vbAllCandidates || [];
  if (!cands.length) return modeOpts + `<optgroup label="14 Actor Roles">${roleOpts}</optgroup>`;
  const order = (archs && archs.length)
    ? archs
    : [...new Set(cands.map(c => c.guessed_archetype).filter(Boolean))];
  const orderSet = new Set(order);
  const candOpt = (c) => {
    const val = 'cand:' + c.name;
    const f0 = c.f0_hz != null ? ` (${c.f0_hz} Hz)` : '';
    return `<option value="${esc(val)}" ${val === selectedVal ? 'selected' : ''}>${esc((c.label || c.name) + f0)}</option>`;
  };
  let candGroups = '';
  for (const a of order) {
    const grp = cands.filter(c => c.guessed_archetype === a);
    if (grp.length) {
      candGroups += `<optgroup label="Candidates · ${esc(a)} (${grp.length})">${grp.map(candOpt).join('')}</optgroup>`;
    }
  }
  const other = cands.filter(c => !c.guessed_archetype || !orderSet.has(c.guessed_archetype));
  if (other.length) {
    candGroups += `<optgroup label="Candidates · Other (${other.length})">${other.map(candOpt).join('')}</optgroup>`;
  }
  return modeOpts + `<optgroup label="14 Actor Roles">${roleOpts}</optgroup>${candGroups}`;
}

function onModeChange() {
  const modeVal = (document.getElementById('mode') || {}).value || 'llm-cast';
  const defPick = (modeVal === 'clone-actors') ? 'clone_original' : 'auto_match';
  document.querySelectorAll('#metaCastBox select[data-role], #castPreviewBox select[data-speaker]').forEach(sel => {
    const key = sel.dataset.role || sel.dataset.speaker || '';
    const hasExplicit = Boolean((sel.dataset.role && metaRolePicks[sel.dataset.role]) || (key && castOverrides[key]));
    if (!hasExplicit && (sel.value === 'auto_match' || sel.value === 'clone_original')) {
      sel.value = defPick;
    }
  });
}

function _normRole(s) {
  return String(s || '').toLowerCase().replace(/[^a-z0-9]+/g, ' ').trim();
}

function onMetaRoleSelect(sel) {
  const roleKey = sel.dataset.role || '';
  const arch = sel.value;
  if (roleKey) {
    metaRolePicks[roleKey] = arch;
    castOverrides[roleKey] = arch;
    for (const spk of Object.keys(castOverrides)) {
      const ns = _normRole(spk);
      const nr = _normRole(roleKey);
      if (ns === nr || (ns.length >= 3 && nr.split(' ').includes(ns)) || (nr.length >= 3 && ns.split(' ').includes(nr))) {
        castOverrides[spk] = arch;
      }
    }
    const mType = document.getElementById('mediaType').value;
    const mid = (document.getElementById('media_id').value || '').trim();
    if (mType === 'series' && mid) {
      saveSeriesCast({[roleKey]: arch}, true);
    }
  }
  if (castPreviewBtn && castPreviewBtn.dataset.role === roleKey) stopCastAudio();
}

async function saveSeriesCast(mapToSave = null, quiet = false) {
  const mid = (document.getElementById('media_id').value || '').trim();
  if (!mid) return;
  const payload = {media_id: mid, cast_map: mapToSave || Object.assign({}, metaRolePicks, castOverrides), merge: true};
  const res = await fetch('/api/series-cast', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(payload)
  });
  if (!quiet && res.ok) {
    const data = await res.json();
    const n = Object.keys(data.saved_cast || {}).length;
    document.getElementById('formMsg').textContent = `Saved series cast lock (${n} characters) across all episodes.`;
    const pill = document.getElementById('seriesCastPill');
    if (pill) pill.textContent = `SERIES CAST (${n})`;
  }
}

function baseMediaId(raw) {
  const parts = String(raw || '').trim().split(':').filter(Boolean);
  if (parts[0] && parts[0].toLowerCase() === 'tmdb' && parts.length >= 2) {
    return parts[0].toLowerCase() + ':' + parts[1];
  }
  return parts[0] || '';
}

function hasEpisodeSuffix(raw) {
  const parts = String(raw || '').trim().split(':').filter(Boolean);
  if (!parts.length) return false;
  return parts[0].toLowerCase() === 'tmdb' ? parts.length >= 3 : parts.length >= 2;
}

async function resetSeriesCast() {
  const mid = (document.getElementById('media_id').value || '').trim();
  if (!mid) return;
  const res = await fetch('/api/series-cast', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({media_id: mid, reset: true})
  });
  if (res.ok) {
    metaRolePicks = {};
    castOverrides = {};
    document.getElementById('formMsg').textContent = 'Reset saved series cast for ' + baseMediaId(mid);
    loadMediaMeta(mid, document.getElementById('mediaType').value);
  }
}

async function loadMediaMeta(mediaId, mediaType = 'movie') {
  const box = document.getElementById('metaCastBox');
  if (!mediaId) {
    box.style.display = 'none';
    return;
  }
  const baseId = baseMediaId(mediaId);
  box.style.display = 'flex';
  box.innerHTML = '<div class="meta">Fetching movie metadata &amp; real cast (' + esc(baseId) + ')...</div>';
  try {
    const res = await fetch('/api/addon/meta?type=' + encodeURIComponent(mediaType) + '&id=' + encodeURIComponent(baseId));
    const data = await res.json();
    if (!res.ok) {
      box.innerHTML = '<div class="meta">Metadata unavailable (' + esc(data.error || ('HTTP ' + res.status)) + ').</div>';
      return;
    }
    const genres = (data.genres || []).join(', ');
    const suggested = data.suggested_voice_profile || 'human';
    const vpSel = document.getElementById('voice_profile');
    if (vpSel && vpSel.value === 'auto') {
      document.getElementById('formMsg').textContent = 'Metadata loaded · Auto Voice Bank detected: ' + suggested.toUpperCase() + (genres ? ' (' + genres + ')' : '');
    }
    if (Array.isArray(data.candidates)) vbAllCandidates = data.candidates;
    const savedCast = data.saved_cast || {};
    const savedNorm = {};
    for (const [sk, sv] of Object.entries(savedCast)) {
      const nk = _normRole(sk);
      if (nk) savedNorm[nk] = sv;
    }
    const savedCount = Object.keys(savedCast).length;
    const archs = data.archetypes || [];
    const cast = data.cast || [];
    const seriesControls = (mediaType === 'series') ? `
      <span class="pill ok" id="seriesCastPill" title="Voices stay locked across all episodes">${savedCount ? `SERIES LOCKED (${savedCount})` : 'SERIES AUTO-SAVE'}</span>
      ${savedCount ? `<button type="button" class="sec" style="padding:4px 8px; font-size:11px;" onclick="resetSeriesCast()">Reset</button>` : ''}
    ` : '';
    const header = `
      <div style="display:flex; gap:10px; align-items:center; width:100%; padding-bottom:6px; border-bottom:1px solid var(--border); flex-wrap:wrap;">
        ${data.poster ? `<img class="poster" src="${esc(data.poster)}" loading="lazy" alt="" style="width:42px; height:60px;" />` : ''}
        <div style="min-width:0; flex:1;">
          <div><strong>${esc(data.title || baseId)}</strong> ${data.year ? `<span class="meta">(${esc(data.year)})</span>` : ''}</div>
          <div class="meta">${[data.runtime, genres, 'Suggested Bank: ' + suggested].filter(Boolean).join(' · ')}</div>
        </div>
        ${seriesControls}
        <span class="pill ok">${esc(suggested.toUpperCase())}</span>
      </div>
    `;
    if (!cast.length) {
      box.innerHTML = header + '<div class="meta">No cast credits listed for this title.</div>';
      return;
    }
    const defaultPick = (document.getElementById('mode').value === 'clone-actors') ? 'clone_original' : 'auto_match';
    box.innerHTML = header + cast.map(c => {
      const charName = (c.character || '').replace(/\\([^)]*\\)/g, '').trim() || c.actor || '';
      const roleKey = charName.replace(/\\s+/g, '_');
      const savedHit = savedCast[roleKey] || savedCast[charName] || savedNorm[_normRole(charName)];
      const curArch = metaRolePicks[roleKey] || savedHit || defaultPick;
      if (savedHit && !metaRolePicks[roleKey]) metaRolePicks[roleKey] = savedHit;
      if (roleKey && (metaRolePicks[roleKey] || savedHit)) castOverrides[roleKey] = curArch;
      return `
        <div class="item" style="flex-wrap:wrap; gap:8px;">
          <div style="display:flex; gap:8px; align-items:center; min-width:180px; flex:1;">
            ${c.profile_url ? `<img src="${esc(c.profile_url)}" loading="lazy" alt="" style="width:28px; height:28px; border-radius:50%; object-fit:cover;" />` : ''}
            <div style="min-width:0;">
              <div><strong>${esc(charName || c.actor)}</strong>${c.actor && charName && c.actor !== charName ? ` <span class="meta">· ${esc(c.actor)}</span>` : ''}</div>
              <div class="meta">${esc(c.gender || 'unknown')}${c.age ? ' · age ' + esc(c.age) : ''} · hint: ${esc(c.suggested_archetype || '')}</div>
            </div>
          </div>
          <div style="display:flex; gap:6px; align-items:center; flex-shrink:0;">
            <select data-role="${esc(roleKey)}" data-hint="${esc(c.suggested_archetype || 'female_warm')}" style="width:auto; min-width:190px; max-width:260px;" onchange="onMetaRoleSelect(this)">
              ${_buildCastOptions(archs, curArch)}
            </select>
            <button type="button" class="sec" data-role="${esc(roleKey)}" data-hint="${esc(c.suggested_archetype || 'female_warm')}" style="padding:7px 10px; min-width:36px;" title="Play selected voice" onclick="toggleCastVoice(this)">▶</button>
          </div>
        </div>
      `;
    }).join('');
  } catch (err) {
    box.innerHTML = '<div class="meta">Metadata error: ' + esc(err && err.message ? err.message : err) + '</div>';
  }
}

async function pickMovie(title, mediaId, mediaType) {
  document.getElementById('title').value = title;
  document.getElementById('media_id').value = mediaId;
  document.getElementById('mediaType').value = mediaType === 'series' ? 'series' : 'movie';
  toggleEpisodeInput();
  document.getElementById('q').value = mediaId || title;
  metaRolePicks = {};
  castOverrides = {};
  document.getElementById('castPreviewBox').style.display = 'none';
  await Promise.all([
    loadMediaMeta(mediaId, mediaType),
    loadAutosub(true, title),
    loadStreams(mediaId, mediaType),
  ]);
}

async function loadStreamsForCurrent() {
  const mediaId = document.getElementById('media_id').value.trim() || document.getElementById('movieQ').value.trim();
  const mediaType = document.getElementById('mediaType').value;
  await Promise.all([
    loadMediaMeta(mediaId, mediaType),
    loadStreams(mediaId, mediaType),
  ]);
}

async function loadStreams(mediaId, mediaType = 'movie') {
  const box = document.getElementById('streamList');
  if (!mediaId) {
    box.innerHTML = '<div class="meta">Enter or select an IMDb / Media ID first.</div>';
    return;
  }
  let targetId = mediaId;
  if (mediaType === 'series' && !hasEpisodeSuffix(mediaId)) {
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
      s.resolution_p ? (s.resolution_p + 'p') : null,
      s.is_h264 ? 'H264' : (s.is_hevc ? 'HEVC' : null),
      s.is_mp4 ? 'MP4' : (s.is_hls ? 'HLS' : 'MKV'),
    ].filter(Boolean).join(' · ');
    const badgeCls = s.oversized ? 'warn' : (s.is_mp4 && !s.is_hls ? 'ok' : '');
    const note = s.oversized
      ? 'Over 9.8GB cap (will transcode)'
      : (s.is_hevc ? 'HEVC (use MKV to skip CPU encode)' : (s.is_mp4 && !s.is_hls ? 'Fast MP4' : ''));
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
    if (autoSelect) {
      document.getElementById('autosub_key').value = '';
      document.getElementById('formMsg').textContent = 'No cached Khmer sub yet — queuing with IMDb ID will auto-translate it first.';
    }
    box.innerHTML = '<div class="meta">No cached subtitles found for "' + esc(q || fallbackTitle) + '". You can still queue with an IMDb ID to auto-translate first.</div>';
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
  metaRolePicks = {};
  castOverrides = {};
  document.getElementById('castPreviewBox').style.display = 'none';
  if (mediaId) {
    const mType = document.getElementById('mediaType').value;
    loadMediaMeta(mediaId, mType);
    loadStreams(mediaId, mType);
  }
}

let castOverrides = {};

let castPollSeq = 0;
let castPreviewAudio = null;
let castPreviewBtn = null;

function stopCastAudio() {
  if (castPreviewAudio) {
    castPreviewAudio.pause();
    castPreviewAudio = null;
  }
  if (castPreviewBtn) {
    castPreviewBtn.textContent = '▶';
    castPreviewBtn = null;
  }
}

function onCastSelect(sel) {
  const spk = sel.dataset.speaker || '';
  if (spk) castOverrides[spk] = sel.value;
  if (castPreviewBtn && castPreviewBtn.dataset.speaker === spk) stopCastAudio();
}

function toggleCastVoice(btn) {
  const samePlaying = castPreviewBtn === btn && castPreviewAudio && !castPreviewAudio.paused;
  stopCastAudio();
  if (samePlaying) return;
  const sel = btn.parentElement ? btn.parentElement.querySelector('select') : null;
  const spk = btn.dataset.speaker || '';
  const roleKey = btn.dataset.role || '';
  let arch = (sel && sel.value) || castOverrides[spk] || metaRolePicks[roleKey] || 'female_warm';
  if (arch === 'clone_original') {
    document.getElementById('formMsg').textContent = 'Original actor voice will be cloned directly from the movie audio track during dubbing.';
    return;
  }
  if (arch === 'auto_match') {
    arch = btn.dataset.hint || (sel && sel.dataset.hint) || 'female_warm';
  }
  const voiceUrl = arch.startsWith('cand:')
    ? '/api/voice-bank/file/' + encodeURIComponent(arch.slice(5)) + '?v=' + Date.now()
    : '/api/voice-bank/file/cast_' + encodeURIComponent(arch) + '__normal.wav?v=' + Date.now();
  const audio = new Audio(voiceUrl);
  castPreviewAudio = audio;
  castPreviewBtn = btn;
  btn.textContent = '⏹';
  audio.onended = () => { if (castPreviewBtn === btn) stopCastAudio(); };
  audio.onerror = () => {
    if (castPreviewBtn === btn) stopCastAudio();
    document.getElementById('formMsg').textContent = 'Could not load voice sample for ' + arch;
  };
  audio.play().catch(() => { if (castPreviewBtn === btn) stopCastAudio(); });
}

async function previewCast() {
  const seq = ++castPollSeq;
  const msg = document.getElementById('formMsg');
  const box = document.getElementById('castPreviewBox');
  const maxSecVal = document.getElementById('max_seconds').value.trim();
  msg.textContent = 'Loading / tagging cast preview...';
  const payload = {
    title: document.getElementById('title').value.trim(),
    media_id: document.getElementById('media_id').value.trim(),
    autosub_key: document.getElementById('autosub_key').value.trim(),
    max_seconds: maxSecVal ? Number(maxSecVal) : null
  };
  try {
    while (seq === castPollSeq) {
      const res = await fetch('/api/cast/preview', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify(payload)
      });
      const raw = await res.text();
      let data = {};
      try {
        data = raw ? JSON.parse(raw) : {};
      } catch (_e) {
        throw new Error('Server returned HTTP ' + res.status);
      }
      if (seq !== castPollSeq) return;
      if (!res.ok) {
        msg.textContent = data.error || ('Cast preview unavailable (HTTP ' + res.status + ')');
        box.style.display = 'none';
        return;
      }
      if (data.autosub_key && !document.getElementById('autosub_key').value.trim()) {
        document.getElementById('autosub_key').value = data.autosub_key;
        payload.autosub_key = data.autosub_key;
      }
      if (res.status === 202 || data.status === 'running') {
        const done = data.done_cues || 0;
        const tot = data.total_cues || 0;
        const pct = tot > 0 ? Math.round((done / tot) * 100) : 0;
        const spks = (data.speakers || []).slice(0, 6).join(', ');
        msg.textContent = tot > 0
          ? `Tagging cast preview... ${done}/${tot} cues (${pct}%)${spks ? ' — ' + spks : ''}`
          : 'Tagging cast preview with LLM...';
        await new Promise(r => setTimeout(r, 2500));
        continue;
      }
      if (Array.isArray(data.candidates)) vbAllCandidates = data.candidates;
      const castMap = Object.assign({}, data.cast_map || {});
      const counts = data.counts || {};
      const archs = data.archetypes || [];
      const defaultPrevPick = (document.getElementById('mode').value === 'clone-actors') ? 'clone_original' : 'auto_match';
      const displayMap = {};
      for (const spk of Object.keys(castMap)) {
        const ns = _normRole(spk);
        let picked = castOverrides[spk] || '';
        if (!picked) {
          for (const [rk, rv] of Object.entries(metaRolePicks)) {
            const nr = _normRole(rk);
            if (ns === nr || (ns.length >= 3 && nr.split(' ').includes(ns)) || (nr.length >= 3 && ns.split(' ').includes(nr))) {
              picked = rv;
              break;
            }
          }
        }
        if (picked) castOverrides[spk] = picked;
        displayMap[spk] = picked || defaultPrevPick;
      }
      const entries = Object.entries(castMap).sort((a, b) => (counts[b[0]] || 0) - (counts[a[0]] || 0));
      stopCastAudio();
      box.style.display = 'flex';
      box.innerHTML = entries.map(([spk, hintArch]) => `
        <div class="item" style="flex-wrap:wrap; gap:8px;">
          <div style="flex:1; min-width:150px;"><strong>${esc(spk)}</strong> <span class="meta">(${counts[spk] || 0} cues · hint: ${esc(hintArch)})</span></div>
          <div style="display:flex; gap:6px; align-items:center; flex-shrink:0;">
            <select data-speaker="${esc(spk)}" data-hint="${esc(hintArch)}" style="width:auto; min-width:190px; max-width:260px;" onchange="onCastSelect(this)">
              ${_buildCastOptions(archs, displayMap[spk])}
            </select>
            <button type="button" class="sec" data-speaker="${esc(spk)}" data-hint="${esc(hintArch)}" style="padding:7px 10px; min-width:36px;" title="Play selected voice" onclick="toggleCastVoice(this)">▶</button>
          </div>
        </div>
      `).join('');
      msg.textContent = 'Cast preview ready (' + entries.length + ' characters, ' + (data.total_cues || 0) + ' cues).';
      return;
    }
  } catch (err) {
    if (seq === castPollSeq) {
      msg.textContent = 'Cast preview error: ' + (err && err.message ? err.message : err);
    }
  }
}

async function submitJob(ev) {
  ev.preventDefault();
  const msg = document.getElementById('formMsg');
  const maxSecVal = document.getElementById('max_seconds').value.trim();
  const mType = document.getElementById('mediaType').value;
  let mediaId = document.getElementById('media_id').value.trim();
  if (mType === 'series' && mediaId && !hasEpisodeSuffix(mediaId)) {
    const ep = (document.getElementById('seasonEp').value || '1:1').trim();
    if (ep) mediaId = mediaId + ':' + ep;
  }
  const payload = {
    title: document.getElementById('title').value.trim(),
    media_id: mediaId,
    autosub_key: document.getElementById('autosub_key').value.trim(),
    video_url: document.getElementById('video_url').value.trim(),
    mode: document.getElementById('mode').value,
    output_format: document.getElementById('output_format').value,
    voice_profile: document.getElementById('voice_profile').value,
    gpu: document.getElementById('gpu').value,
    subtitle_source: document.getElementById('subtitle_source').value,
    audio_lang: document.getElementById('audio_lang').value,
    steps: Number(document.getElementById('steps').value || 8),
    bed_volume: Number(document.getElementById('bed_volume').value || 1.3),
    separate: true,
    max_seconds: maxSecVal ? Number(maxSecVal) : null,
    cast_overrides: Object.keys(castOverrides).length ? castOverrides : null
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
            <strong>${esc(j.title)}</strong> <span class="meta">(${esc(j.media_id || j.id)} · ${esc(j.mode)} · ${esc(j.gpu || 'T4')} · ${esc(j.subtitle_source || 'autosub')} · ${esc(j.output_format)})</span>
          </div>
          <span class="badge ${esc(j.state)}">${esc(j.state)} ${j.total_cues ? `${j.progress_cues}/${j.total_cues} (${pct}%)` : ''}</span>
        </div>
        ${j.total_cues ? `<div class="bar"><div style="width:${pct}%"></div></div>` : ''}
        ${cast ? `<div class="meta">Cast: ${esc(cast)}</div>` : ''}
        ${j.error ? `<div class="meta" style="color:var(--err);">Error: ${esc(j.error)}</div>` : ''}
        <div class="actions">
          ${j.pixeldrain_url ? `<a class="pill" target="_blank" href="${esc(j.pixeldrain_url)}">Watch on Pixeldrain</a>` : ''}
          ${j.pixeldrain_direct ? `<a class="pill" target="_blank" href="${esc(j.pixeldrain_direct)}">Direct Stream URL</a>` : ''}
          ${['QUEUED','TRANSCRIBING','TRANSLATING_SUB','TAGGING','DUBBING','MUXING','UPLOADING'].includes(j.state) ? `<button class="danger" onclick="jobAction('${esc(j.id)}','cancel')">Cancel</button>` : ''}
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

async function loadVoiceBank() {
  const res = await fetch('/api/voice-bank');
  const data = await res.json();
  const box = document.getElementById('voiceBankList');
  const voices = data.voices || [];
  const allCandidates = data.all_candidates || [];
  vbAllCandidates = allCandidates;
  const archetypes = (data.archetypes && data.archetypes.length)
    ? data.archetypes
    : voices.map(v => v.archetype);
  const voiceByArch = {};
  voices.forEach(v => { voiceByArch[v.archetype] = v; });

  if (!archetypes.length && !allCandidates.length) {
    box.innerHTML = '<div class="meta">No voice bank files found yet.</div>';
    return;
  }
  const ts = Date.now();
  const candidateLabel = (c) => {
    const f0 = c.f0_hz != null ? ` · ${c.f0_hz} Hz` : '';
    const tag = c.guessed_archetype ? ` [${c.guessed_archetype}]` : '';
    return `${c.label || c.name}${f0}${tag}`;
  };

  const archSet = new Set(archetypes);
  const actorCards = archetypes.map((arch, idx) => {
    const v = voiceByArch[arch] || {archetype: arch, active_file: '', active_url: '', active_candidate: '', candidates: []};
    const f0 = v.f0_hz != null ? ` · ${v.f0_hz} Hz` : '';
    const activeSrc = v.active_candidate ? ` · Using: ${v.active_candidate}` : '';
    const pickId = 'vbPick_' + idx;
    const makePickOpt = (c) => {
      const sel = c.name === v.active_candidate ? ' selected' : '';
      return `<option value="${esc(c.name)}"${sel}>${esc(candidateLabel(c))}</option>`;
    };
    const ownCands = allCandidates.filter(c => c.guessed_archetype === arch);
    let allOpts = ownCands.length
      ? `<optgroup label="Matched · ${esc(arch)} (${ownCands.length})">${ownCands.map(makePickOpt).join('')}</optgroup>`
      : '';
    for (const otherArch of archetypes) {
      if (otherArch === arch) continue;
      const grp = allCandidates.filter(c => c.guessed_archetype === otherArch);
      if (grp.length) {
        allOpts += `<optgroup label="${esc(otherArch)} (${grp.length})">${grp.map(makePickOpt).join('')}</optgroup>`;
      }
    }
    const uncat = allCandidates.filter(c => !c.guessed_archetype || !archSet.has(c.guessed_archetype));
    if (uncat.length) {
      allOpts += `<optgroup label="Other (${uncat.length})">${uncat.map(makePickOpt).join('')}</optgroup>`;
    }
    const pickerRow = allCandidates.length ? `
      <div style="display:flex; gap:8px; align-items:center; margin-top:8px; flex-wrap:wrap;">
        <span class="meta">Pick any candidate:</span>
        <select id="${pickId}" style="flex:1; min-width:220px;">${allOpts}</select>
        <button class="sec" type="button" onclick="previewPickedCandidate('${pickId}')">▶ Play</button>
        <button class="sec" type="button" data-arch="${esc(arch)}" data-sel="${pickId}" onclick="assignFromSelect(this)">Assign to ${esc(arch)}</button>
      </div>
    ` : '';
    const candRows = (v.candidates || []).map(c => `
      <div class="item" style="margin-top:6px;">
        <div style="min-width:140px;">
          <strong>${esc(c.label)}</strong>
          ${c.f0_hz != null ? `<span class="meta">(${c.f0_hz} Hz)</span>` : ''}
          ${c.pixeldrain_url ? `<div class="meta"><a target="_blank" href="${esc(c.pixeldrain_url)}">Pixeldrain</a></div>` : ''}
        </div>
        <audio controls preload="none" src="${esc(c.url)}?v=${ts}" style="height:32px; flex:1;"></audio>
        <button class="sec" onclick='selectVoice(${JSON.stringify(v.archetype)}, ${JSON.stringify(c.name)})'>Use This</button>
      </div>
    `).join('');
    return `
      <div class="job">
        <div class="job-top" style="gap:12px;">
          <div style="min-width:200px;">
            <strong>${esc(arch)}</strong><span class="meta">${esc(f0)}${esc(activeSrc)}</span>
          </div>
          ${v.active_url ? `<audio controls preload="none" src="${esc(v.active_url)}?v=${ts}" style="height:34px; flex:1;"></audio>` : '<span class="meta">Not generated yet — pick any candidate below</span>'}
        </div>
        ${pickerRow}
        ${candRows ? `<div style="margin-top:8px; padding-left:12px; border-left:2px solid var(--border);"><div class="meta">Matched candidates for ${esc(arch)}:</div>${candRows}</div>` : ''}
      </div>
    `;
  }).join('');

  const allCandRows = allCandidates.length ? `
    <div class="job">
      <div class="job-top" style="margin-bottom:8px;">
        <strong>All Harvested Candidates (${allCandidates.length}) → Assign to Actual Actor</strong>
        <span class="meta">Listen to any candidate and route it directly to any of the 14 actor voices.</span>
      </div>
      ${allCandidates.map((c, idx) => {
        const defArch = (c.assigned_to && c.assigned_to[0]) || c.guessed_archetype || archetypes[0] || 'male_adult';
        const actorOpts = archetypes.map(a => `<option value="${esc(a)}"${a === defArch ? ' selected' : ''}>${esc(a)}</option>`).join('');
        const assignedTxt = (c.assigned_to && c.assigned_to.length)
          ? `Active for: ${c.assigned_to.join(', ')}`
          : (c.guessed_archetype ? `Suggested: ${c.guessed_archetype}` : '');
        const actId = 'candActor_' + idx;
        return `
          <div class="item" style="margin-top:6px; gap:8px; flex-wrap:wrap;">
            <div style="min-width:190px;">
              <strong>${esc(c.label || c.name)}</strong>
              ${c.f0_hz != null ? `<span class="meta">(${c.f0_hz} Hz)</span>` : ''}
              ${assignedTxt ? `<div class="meta">${esc(assignedTxt)}</div>` : ''}
            </div>
            <audio controls preload="none" src="${esc(c.url)}?v=${ts}" style="height:32px; flex:1; min-width:200px;"></audio>
            <select id="${actId}" style="min-width:150px;">${actorOpts}</select>
            <button class="sec" type="button" data-cand="${esc(c.name)}" data-sel="${actId}" onclick="assignCandidateToActor(this)">Set Actor</button>
          </div>
        `;
      }).join('')}
    </div>
  ` : '';

  box.innerHTML = actorCards + allCandRows;
}

let candPreviewAudio = null;
function previewPickedCandidate(selId) {
  const sel = document.getElementById(selId);
  if (!sel || !sel.value) return;
  if (candPreviewAudio) { candPreviewAudio.pause(); candPreviewAudio = null; }
  candPreviewAudio = new Audio('/api/voice-bank/file/' + encodeURIComponent(sel.value) + '?v=' + Date.now());
  candPreviewAudio.play().catch(() => {});
}

function assignFromSelect(btn) {
  const arch = btn.dataset.arch || '';
  const sel = document.getElementById(btn.dataset.sel || '');
  if (!arch || !sel || !sel.value) return;
  selectVoice(arch, sel.value);
}

function assignCandidateToActor(btn) {
  const cand = btn.dataset.cand || '';
  const sel = document.getElementById(btn.dataset.sel || '');
  if (!cand || !sel || !sel.value) return;
  selectVoice(sel.value, cand);
}

async function selectVoice(archetype, candidate) {
  const msg = document.getElementById('voiceBankMsg');
  const res = await fetch('/api/voice-bank/select', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({archetype, candidate})
  });
  const data = await res.json();
  msg.textContent = res.ok
    ? `Active voice for ${archetype} updated to ${candidate}.`
    : ('Error: ' + (data.error || res.status));
  loadVoiceBank();
}

loadAddons();
loadCatalog(true);
loadAutosub();
loadJobs();
loadVoiceBank();
loadColabPool(true);
setInterval(loadJobs, 5000);

async function loadColabPool(live = true) {
  const box = document.getElementById('colabPoolList');
  if (!box) return;
  try {
    const [poolRes, cfgRes] = await Promise.all([
      fetch('/api/colab-pool' + (live ? '?live=1' : '')),
      fetch('/api/colab-pool/settings')
    ]);
    const profiles = await poolRes.json();
    if (cfgRes.ok) {
      const cfg = await cfgRes.json();
      const chkDisc = document.getElementById('chkAutoDisconnect');
      const chkFb = document.getElementById('chkFallbackT4');
      if (chkDisc && cfg.auto_disconnect_paid_gpu !== undefined) chkDisc.checked = Boolean(cfg.auto_disconnect_paid_gpu);
      if (chkFb && cfg.fallback_to_free_t4 !== undefined) chkFb.checked = Boolean(cfg.fallback_to_free_t4);
    }
    if (!Array.isArray(profiles) || !profiles.length) {
      box.innerHTML = '<div class="meta">No Colab accounts registered yet.</div>';
      return;
    }
    box.innerHTML = profiles.map(p => {
      const isPaid = p.tier === 'paid';
      const nextTier = isPaid ? 'free' : 'paid';
      const tierPill = isPaid
        ? '<span class="pill ok">PAID (L4/A100/G4)</span>'
        : '<span class="pill">FREE (T4 Only)</span>';
      const authPill = p.authenticated
        ? '<span class="pill ok">Auth OK</span>'
        : '<span class="pill warn">Needs Login</span>';
      const dupTxt = p.duplicate_of ? `<span class="pill warn">Duplicate of ${esc(p.duplicate_of)}</span>` : '';
      const proxyLabel = (p.proxy_url || '').includes('7005') ? 'KH Proxy' : 'Proxy';
      const proxyPill = p.has_proxy ? `<span class="pill ok">${proxyLabel}</span>` : '';
      const nextProxy = p.has_proxy ? '' : 'http://127.0.0.1:7005';
      const activeSess = Array.isArray(p.active_sessions) ? p.active_sessions : [];
      const livePills = activeSess.map(
        s => `<span class="pill ok">LIVE: ${esc(s.accelerator)} (${esc(s.shape || 'GPU')})</span>`
      ).join(' ');
      const idlePaidPill = (isPaid && live && p.authenticated && !activeSess.length)
        ? '<span class="pill">No Active Browser GPU</span>'
        : '';
      const discEp = activeSess.length === 1 ? (activeSess[0].endpoint || '') : '';
      const discBtn = activeSess.length
        ? `<button type="button" class="danger" onclick='disconnectPaidGpu(${JSON.stringify(p.name)}, ${JSON.stringify(discEp)})'>Disconnect GPU</button>`
        : '';
      return `
        <div class="item" style="flex-wrap:wrap; gap:8px;">
          <div style="flex:1; min-width:210px;">
            <strong>${esc(p.name)}</strong>
            <span class="meta" style="margin-left:6px;">${esc(p.email || '(unknown email)')}</span>
            <div style="margin-top:4px; display:flex; gap:6px; flex-wrap:wrap;">${tierPill} ${authPill} ${livePills} ${idlePaidPill} ${proxyPill} ${dupTxt}</div>
          </div>
          <div style="display:flex; gap:6px; align-items:center; flex-wrap:wrap;">
            ${discBtn}
            <button type="button" class="sec" onclick='toggleAccountTier(${JSON.stringify(p.name)}, ${JSON.stringify(nextTier)})'>Set ${isPaid ? 'Free' : 'Paid'}</button>
            <button type="button" class="sec" onclick='setAccountProxy(${JSON.stringify(p.name)}, ${JSON.stringify(nextProxy)})'>${p.has_proxy ? 'Direct IP' : 'Use KH Proxy'}</button>
            ${p.name !== 'default' ? `<button type="button" class="danger" onclick='removeColabAccount(${JSON.stringify(p.name)})'>Remove</button>` : ''}
          </div>
        </div>
      `;
    }).join('');
  } catch (err) {
    box.innerHTML = '<div class="meta">Pool error: ' + esc(err && err.message ? err.message : err) + '</div>';
  }
}

async function savePoolSettings() {
  const msg = document.getElementById('oauthMsg');
  const chkDisc = document.getElementById('chkAutoDisconnect');
  const chkFb = document.getElementById('chkFallbackT4');
  const res = await fetch('/api/colab-pool/settings', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({
      auto_disconnect_paid_gpu: chkDisc ? chkDisc.checked : true,
      fallback_to_free_t4: chkFb ? chkFb.checked : true
    })
  });
  const data = await res.json();
  msg.textContent = res.ok
    ? `Saved GPU settings: auto-disconnect=${data.auto_disconnect_paid_gpu ? 'ON' : 'OFF'}, T4 fallback=${data.fallback_to_free_t4 ? 'ON' : 'OFF'}.`
    : ('Settings error: ' + (data.error || res.status));
}

async function disconnectPaidGpu(name, endpoint = '') {
  const msg = document.getElementById('oauthMsg');
  msg.textContent = `Disconnecting runtime on '${name}'...`;
  const res = await fetch('/api/colab-pool/disconnect', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({name, endpoint})
  });
  const data = await res.json();
  msg.textContent = res.ok
    ? `Disconnected ${Array.isArray(data.disconnected) ? data.disconnected.length : 0} runtime(s) on '${name}'.`
    : ('Disconnect error: ' + (data.error || res.status));
  loadColabPool(true);
}

async function toggleAccountTier(name, tier) {
  const msg = document.getElementById('oauthMsg');
  const res = await fetch('/api/colab-pool/tier', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({name, tier})
  });
  const data = await res.json();
  msg.textContent = res.ok
    ? `Updated '${name}' to ${String(data.tier || tier).toUpperCase()} tier.`
    : ('Tier update error: ' + (data.error || res.status));
  loadColabPool();
}

async function setAccountProxy(name, proxy_url) {
  const msg = document.getElementById('oauthMsg');
  const res = await fetch('/api/colab-pool/proxy', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({name, proxy_url})
  });
  const data = await res.json();
  msg.textContent = res.ok
    ? (data.has_proxy ? `Enabled allocation proxy (${data.proxy_url}) for '${name}'.` : `Switched '${name}' back to Direct IP.`)
    : ('Proxy update error: ' + (data.error || res.status));
  loadColabPool();
}

async function removeColabAccount(name) {
  if (!confirm(`Remove Colab account profile '${name}'?`)) return;
  const msg = document.getElementById('oauthMsg');
  const res = await fetch('/api/colab-pool/remove', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({name})
  });
  const data = await res.json();
  msg.textContent = res.ok ? `Removed '${name}'.` : ('Remove error: ' + (data.error || res.status));
  loadColabPool();
}

async function startColabOAuth() {
  const name = document.getElementById('oauthName').value.trim() || 'pro_chumlayan';
  const tier = document.getElementById('oauthTier').value;
  const proxy_url = document.getElementById('oauthProxy').value.trim();
  const msg = document.getElementById('oauthMsg');
  const step2 = document.getElementById('oauthStep2');
  const linkBox = document.getElementById('oauthLinkBox');
  msg.textContent = 'Generating Google sign-in link...';
  const res = await fetch('/api/colab-pool/auth/start', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({name, tier, proxy_url})
  });
  const data = await res.json();
  if (!res.ok) {
    msg.textContent = 'OAuth start failed: ' + (data.error || res.status);
    return;
  }
  linkBox.innerHTML = `<a class="pill ok" target="_blank" rel="noopener" href="${esc(data.auth_url)}">Open Google Sign-In (${esc(name)} · ${esc(tier.toUpperCase())}) ↗</a>`;
  step2.style.display = 'block';
  document.getElementById('oauthCode').value = '';
  msg.textContent = 'Sign in with your Google account in the new tab, copy the authorization code, and paste it above.';
}

async function finishColabOAuth() {
  const name = document.getElementById('oauthName').value.trim() || 'pro_chumlayan';
  const code = document.getElementById('oauthCode').value.trim();
  const msg = document.getElementById('oauthMsg');
  if (!code) {
    msg.textContent = 'Paste the Google authorization code first.';
    return;
  }
  msg.textContent = 'Completing sign-in and detecting account email...';
  const res = await fetch('/api/colab-pool/auth/finish', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({name, code})
  });
  const data = await res.json();
  if (!res.ok) {
    msg.textContent = 'Sign-in failed: ' + (data.error || res.status);
    return;
  }
  document.getElementById('oauthStep2').style.display = 'none';
  msg.textContent = `Connected ${data.email || data.name} as ${String(data.tier || '').toUpperCase()} (${data.name}).`;
  loadColabPool();
}
</script>
</body>
</html>
"""
