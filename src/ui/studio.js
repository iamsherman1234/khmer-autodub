const LANG_STORAGE_KEY = 'khmer_autodub_ui_lang';

const I18N = {
  en: {
    'view.studio.title': 'Production Desk',
    'view.studio.desc': 'Select media, map Khmer cast voices, match subtitles, and queue dubbing jobs',
    'view.queue.title': 'Dub Queue & Releases',
    'view.queue.desc': 'Track live dubbing pipelines, phase logs, and published Pixeldrain streams',
    'view.voices.title': 'Voice Bank Studio',
    'view.voices.desc': 'Audition the 14 Khmer actor archetypes and manage harvested voice candidates',
    'view.gpu.title': 'Colab GPU Pool',
    'view.gpu.desc': 'Manage Free T4 rotation, Paid on-demand runtimes, safeguards, and Google OAuth',
    'nav.workspaces': 'Workspaces',
    'nav.studio': 'Production Desk',
    'nav.queue': 'Dub Queue',
    'nav.voices': 'Voice Bank',
    'nav.gpu': 'Colab GPU Pool',
    'status.standby': 'WORKER STANDBY',
    'status.dubbing': 'DUBBING ({n} ACTIVE)',
    'status.queued': 'QUEUED ({n})',
    'common.copy': 'COPY',
    'common.refresh': 'Refresh',
    'common.refreshed': 'Refreshed',
    'common.search': 'Search',
    'p1.title': 'Media & Addon Stream',
    'p1.sub': 'Search Stremio addons, pick a title, and load HTTP video streams',
    'p1.addon_source': 'Addon Source',
    'p1.type': 'Type',
    'p1.type_movie': 'Movie',
    'p1.type_series': 'Series',
    'p1.season_ep': 'Season:Ep',
    'p1.custom_addon': 'Custom Stremio Addon URL (stremio:// or manifest.json)',
    'p1.search_ph': 'Search title or IMDb ID (e.g. Peabody, tt0864835)...',
    'p1.trending': 'Trending',
    'p1.streams': 'Video Streams',
    'p1.fetch_streams': 'Fetch Streams',
    'p1.streams_empty': 'Pick a movie or click "Fetch Streams" after entering an IMDb ID.',
    'p2.title': 'Khmer Subtitle & Job Composer',
    'p2.sub': 'Match cached AutoSub subtitles or transcribe audio on Colab',
    'p2.open_autosub': 'Open in AutoSub ↗',
    'p2.search_sub_ph': 'Search AutoSub cache (title or tt...)...',
    'p2.search_sub': 'Search Sub',
    'p2.field_title': 'Title',
    'p2.field_media_id': 'IMDb / Media ID',
    'p2.field_autosub_key': 'AutoSub Cache Key (optional)',
    'p2.autosub_key_ph': 'Auto-translate via AutoSub',
    'p2.field_video_url': 'Direct Video URL',
    'p2.cast_mode': 'Cast Mode',
    'mode.llm_cast': 'LLM Cast (Auto-Match Voice Bank)',
    'mode.clone_actors': 'Clone Original Actors (Character-Locked)',
    'mode.cast_diarize': 'Audio Diarization Cast',
    'mode.auto_clone': 'Per-Cue Voice Clone',
    'p2.output_format': 'Output Format',
    'fmt.mp4': 'MP4 (H.264 Browser + Stremio)',
    'fmt.mkv': 'MKV (Copy Video Stream)',
    'fmt.mka': 'MKA (Khmer Audio Only)',
    'p2.subtitle_source': 'Subtitle Source',
    'sub.video_auto': 'Video-Sync Auto (Embedded Sub → Force-Sync → Translate)',
    'sub.video_extract': 'Extract Embedded Sub from Video → Translate',
    'sub.autosub_sync': 'Force-Sync AutoSub / OpenSubtitles to Video',
    'sub.autosub': 'AutoSub / OpenSubtitles (Raw Timestamps)',
    'sub.transcribe': 'Transcribe Audio on Colab (Whisper + WavLM)',
    'p2.audio_lang': 'Source Audio Language',
    'lang.eng': 'English (eng)',
    'lang.auto': 'Auto-detect (Multilingual)',
    'lang.hin': 'Hindi (hin)',
    'lang.zho': 'Chinese (zho)',
    'lang.kor': 'Korean (kor)',
    'lang.jpn': 'Japanese (jpn)',
    'lang.tha': 'Thai (tha)',
    'p2.voice_profile': 'Voice Bank Profile',
    'vp.auto': 'Auto (Animation vs Live-Action)',
    'vp.animation': 'Animation Voices',
    'vp.human': 'Human Movie Voices',
    'p2.gpu': 'Colab GPU Runtime',
    'gpu.auto': 'Auto-Select — Best → T4 (H100 → G4 → A100 → L4 → T4)',
    'gpu.t4': 'Free Pool — T4 (0 Credits)',
    'gpu.l4': 'Paid Turbo — L4 (~2.5× Faster)',
    'gpu.a100': 'Paid Ultra — A100 (~3.5× Faster)',
    'gpu.g4': 'Paid Blackwell — G4 96GB (~4.5×)',
    'gpu.h100': 'Paid Extreme — H100 80GB (~5×)',
    'p2.colab_account': 'Colab Account Target',
    'p2.colab_auto': 'Auto Pool (Rotate by Tier)',
    'p2.audio_mix': 'Audio Mix & Test Slice',
    'p2.steps': 'Diffusion Steps (6 fast, 8 quality)',
    'p2.bed_volume': 'SFX Bed Gain',
    'p2.max_seconds': 'Test Slice (seconds, blank = full movie)',
    'p2.max_seconds_ph': 'e.g. 180 for 3-min test',
    'p2.preview_cast': 'Preview Cast',
    'p2.queue_job': 'Queue AutoDub Job',
    'q.kpi_active': 'Active Dubbing',
    'q.kpi_queued': 'Queued',
    'q.kpi_done': 'Completed Releases',
    'q.kpi_fail': 'Failed / Cancelled',
    'q.tab_all': 'All',
    'q.tab_active': 'Active',
    'q.tab_completed': 'Completed',
    'q.tab_failed': 'Failed',
    'vb.title': 'Studio Voice Bank Audition & Selector',
    'vb.sub': 'Audition active Khmer actor roles or assign harvested voice candidates.',
    'vb.refresh': 'Refresh Voices',
    'vb.tab_roles': '14 Actor Roles',
    'vb.tab_review': '1-by-1 Review',
    'vb.tab_candidates': 'All Harvested Candidates',
    'vb.search_ph': 'Filter roles or candidates…',
    'gpu.kpi_total': 'Total Accounts',
    'gpu.kpi_free': 'Free T4 Pool',
    'gpu.kpi_paid': 'Paid Accounts',
    'gpu.kpi_live': 'Live GPUs',
    'gpu.pool_title': 'Colab GPU Account Pool',
    'gpu.pool_sub': 'Free <strong>T4</strong> jobs rotate only across FREE accounts (0 credits). <strong>L4 / A100 / G4</strong> attach to connected PAID runtimes or fallback to T4 when enabled.',
    'gpu.open_colab': 'Open Colab ↗',
    'gpu.check_live': 'Check Live GPUs',
    'gpu.chk_disconnect': 'Auto-disconnect Paid GPU when queue finishes (saves Compute Units)',
    'gpu.chk_fallback': 'Auto-fallback Paid GPU (L4/A100/G4) → Free T4 Pool if unavailable',
    'gpu.oauth_title': 'Connect Google / Paid Colab Account',
    'gpu.oauth_sub': 'Guided 2-step OAuth onboarding with optional Cambodia Proxy routing',
    'gpu.oauth_name': 'Profile Name (No spaces)',
    'gpu.oauth_tier': 'Account Tier',
    'gpu.tier_paid': 'Paid (L4 / A100 / G4 On-Demand Only)',
    'gpu.tier_free': 'Free Pool (T4 Only)',
    'gpu.proxy_ph': 'Optional proxy URL (e.g. http://127.0.0.1:7005)',
    'gpu.btn_start_oauth': '1. Get Google Login Link',
    'gpu.code_ph': 'Paste Google authorization code here...',
    'gpu.btn_finish_oauth': '2. Complete Sign-In',
    'modal.peer_title': 'AutoSub Studio URL',
    'modal.peer_desc': 'Used by the sidebar switcher and the <strong>Open in AutoSub ↗</strong> button on the Production Desk.',
    'modal.peer_label': 'AutoSub Base URL',
    'modal.reset': 'Reset Default',
    'modal.save_url': 'Save URL',
    'modal.confirm_title': 'Confirm Action',
    'modal.cancel': 'Cancel',
    'modal.remove': 'Remove',
    'q.auto_poll': 'AUTO-POLL 5s',
    'q.empty_filter': 'No jobs match this filter.',
    'q.empty_all': 'No dubbing jobs yet.',
    'q.cast_prefix': 'Cast: ',
    'q.error_prefix': 'Error: ',
    'q.watch_pd': 'Watch on Pixeldrain ↗',
    'q.direct_url': 'Direct Stream URL ↗',
    'q.copy_direct': 'Copy Direct URL',
    'q.terminal_logs': 'Terminal Logs',
    'q.btn_cancel': 'Cancel',
    'q.btn_retry': 'Retry',
    'q.btn_delete': 'Delete',
    'q.btn_clear_failed': 'Clear Failed',
    'q.btn_clear_history': 'Clear History',
    'q.btn_reset_db': 'Reset DB',
    'q.confirm_del_title': 'Delete Job',
    'q.confirm_del_msg': 'Delete "{title}" from the queue database?',
    'q.confirm_del_active_msg': 'Stop and delete active job "{title}"?',
    'q.confirm_clear_failed_msg': 'Delete {n} failed/cancelled job(s) from history?',
    'q.confirm_clear_history_msg': 'Delete all {n} finished job(s) (completed + failed)? Active/queued jobs remain untouched.',
    'q.confirm_reset_db_msg': 'Reset the entire queue database ({n} job(s) + saved series cast mappings)? Any running jobs will be stopped.',
    'q.toast_deleted': 'Deleted job',
    'q.toast_cleared': 'Deleted {n} job(s)',
    'q.toast_nothing_to_clear': 'Nothing matching to delete',
    'state.QUEUED': 'QUEUED',
    'state.COMPLETED': 'COMPLETED',
    'state.FAILED': 'FAILED',
    'state.CANCELLED': 'CANCELLED',
    'state.PREPARING': 'PREPARING',
    'state.TRANSLATING': 'TRANSLATING',
    'state.DUBBING': 'DUBBING',
    'state.MUXING': 'MUXING',
    'state.UPLOADING': 'UPLOADING',
    'vb.ready': 'READY',
    'vb.empty': 'EMPTY',
    'vb.active_prefix': 'Active: ',
    'vb.play': '▶ Play',
    'vb.play_pause': '▶ Play / Pause',
    'vb.assign': 'Assign',
    'vb.not_generated': 'Not generated yet — assign a candidate below.',
    'vb.other_group': 'Other',
    'gpu.disconnect': 'Disconnect GPU',
    'gpu.remove': 'Remove',
    'cast.orig_modes': 'Original Audio Modes',
    'cast.auto_match': 'Auto-Match Khmer Voice (Age + Pitch)',
    'cast.clone_original': 'Clone Original Actor Voice',
    'cast.roles_group': '14 Actor Roles',
    'cast.cands_prefix': 'Candidates · ',
    'cast.cands_other': 'Candidates · Other',
    'role.male_commander': 'male_commander',
    'role.male_gruff': 'male_gruff',
    'role.male_deep': 'male_deep',
    'role.male_adult': 'male_adult',
    'role.male_brisk': 'male_brisk',
    'role.male_young': 'male_young',
    'role.male_elder': 'male_elder',
    'role.male_boy': 'male_boy',
    'role.female_warrior': 'female_warrior',
    'role.female_warm': 'female_warm',
    'role.female_soft': 'female_soft',
    'role.female_young': 'female_young',
    'role.female_mature': 'female_mature',
    'role.female_child': 'female_child',
    'lang.switched': 'Language switched to English'
  },
  km: {
    'view.studio.title': 'តុផលិតកម្ម',
    'view.studio.desc': 'ជ្រើសរើសភាពយន្ត ផ្គូផ្គងសំឡេងតួអង្គខ្មែរ រកអក្សររត់ និងដាក់ជួរបញ្ចូលសំឡេង',
    'view.queue.title': 'ជួរបញ្ចូលសំឡេង និងលទ្ធផល',
    'view.queue.desc': 'តាមដានដំណើរការបញ្ចូលសំឡេងផ្ទាល់ កំណត់ហេតុ និងតំណ Pixeldrain',
    'view.voices.title': 'ស្ទូឌីយោឃ្លាំងសំឡេង',
    'view.voices.desc': 'ស្តាប់សាកល្បងសំឡេងតួអង្គខ្មែរទាំង ១៤ និងគ្រប់គ្រងសំឡេងគំរូ',
    'view.gpu.title': 'ឃ្លាំង GPU Colab',
    'view.gpu.desc': 'គ្រប់គ្រងគណនី T4 ឥតគិតថ្លៃ GPU បង់ប្រាក់ ការការពារ និងការភ្ជាប់ Google OAuth',
    'nav.workspaces': 'កន្លែងធ្វើការ',
    'nav.studio': 'តុផលិតកម្ម',
    'nav.queue': 'ជួរបញ្ចូលសំឡេង',
    'nav.voices': 'ឃ្លាំងសំឡេង',
    'nav.gpu': 'ឃ្លាំង GPU Colab',
    'status.standby': 'ប្រព័ន្ធរង់ចាំការងារ',
    'status.dubbing': 'កំពុងបញ្ចូលសំឡេង ({n} សកម្ម)',
    'status.queued': 'ក្នុងជួររង់ចាំ ({n})',
    'common.copy': 'ចម្លង',
    'common.refresh': 'ផ្ទុកឡើងវិញ',
    'common.refreshed': 'បានផ្ទុកឡើងវិញ',
    'common.search': 'ស្វែងរក',
    'p1.title': 'ភាពយន្ត និងតំណវីដេអូ Addon',
    'p1.sub': 'ស្វែងរកក្នុង Stremio Addons ជ្រើសរើសរឿង និងទាញយកតំណវីដេអូ HTTP',
    'p1.addon_source': 'ប្រភព Addon',
    'p1.type': 'ប្រភេទ',
    'p1.type_movie': 'ភាពយន្ត (Movie)',
    'p1.type_series': 'រឿងភាគ (Series)',
    'p1.season_ep': 'រដូវកាល:ភាគ',
    'p1.custom_addon': 'តំណ Stremio Addon ផ្ទាល់ខ្លួន (stremio:// ឬ manifest.json)',
    'p1.search_ph': 'ស្វែងរកចំណងជើង ឬ IMDb ID (ឧ. Peabody, tt0864835)...',
    'p1.trending': 'ពេញនិយម',
    'p1.streams': 'តំណវីដេអូ',
    'p1.fetch_streams': 'ទាញយកតំណ',
    'p1.streams_empty': 'ជ្រើសរើសភាពយន្ត ឬចុច «ទាញយកតំណ» បន្ទាប់ពីបញ្ចូល IMDb ID។',
    'p2.title': 'អក្សររត់ខ្មែរ និងការកំណត់ការងារ',
    'p2.sub': 'ផ្គូផ្គងអក្សររត់ពី AutoSub ឬបម្លែងសំឡេងជាអក្សរលើ Colab',
    'p2.open_autosub': 'បើកក្នុង AutoSub ↗',
    'p2.search_sub_ph': 'ស្វែងរកក្នុង AutoSub (ចំណងជើង ឬ tt...)...',
    'p2.search_sub': 'រកអក្សររត់',
    'p2.field_title': 'ចំណងជើង',
    'p2.field_media_id': 'លេខសម្គាល់ IMDb / Media ID',
    'p2.field_autosub_key': 'AutoSub Cache Key (មិនបង្ខំ)',
    'p2.autosub_key_ph': 'បកប្រែស្វ័យប្រវត្តិតាម AutoSub',
    'p2.field_video_url': 'តំណវីដេអូផ្ទាល់ (Direct Video URL)',
    'p2.cast_mode': 'របៀបជ្រើសសំឡេងតួអង្គ (Cast Mode)',
    'mode.llm_cast': 'LLM Cast (ផ្គូផ្គងឃ្លាំងសំឡេងស្វ័យប្រវត្តិ)',
    'mode.clone_actors': 'ចម្លងសំឡេងតួអង្គដើម (ចាក់សោតាមតួអង្គ)',
    'mode.cast_diarize': 'បែងចែកអ្នកនិយាយតាមសំឡេង (Diarization)',
    'mode.auto_clone': 'ចម្លងសំឡេងតាមឃ្លានីមួយៗ (Per-Cue Clone)',
    'p2.output_format': 'ទម្រង់ឯកសារលទ្ធផល',
    'fmt.mp4': 'MP4 (H.264 កម្មវិធីរុករក + Stremio)',
    'fmt.mkv': 'MKV (រក្សាគុណភាពវីដេអូដើម)',
    'fmt.mka': 'MKA (តែសំឡេងខ្មែរប៉ុណ្ណោះ)',
    'p2.subtitle_source': 'ប្រភពអក្សររត់',
    'sub.video_auto': 'ស្វ័យប្រវត្តិ (ទាញពីវីដេអូ → ផ្គូផ្គងម៉ោង → បកប្រែ)',
    'sub.video_extract': 'ទាញអក្សររត់បង្កប់ក្នុងវីដេអូ → បកប្រែ',
    'sub.autosub_sync': 'ផ្គូផ្គងម៉ោង AutoSub / OpenSubtitles នឹងវីដេអូ',
    'sub.autosub': 'AutoSub / OpenSubtitles (ម៉ោងដើម)',
    'sub.transcribe': 'បម្លែងសំឡេងជាអក្សរលើ Colab (Whisper + WavLM)',
    'p2.audio_lang': 'ភាសាសំឡេងដើម',
    'lang.eng': 'អង់គ្លេស (eng)',
    'lang.auto': 'ស្គាល់ភាសាស្វ័យប្រវត្តិ (ពហុភាសា)',
    'lang.hin': 'ហិណ្ឌូ (hin)',
    'lang.zho': 'ចិន (zho)',
    'lang.kor': 'កូរ៉េ (kor)',
    'lang.jpn': 'ជប៉ុន (jpn)',
    'lang.tha': 'ថៃ (tha)',
    'p2.voice_profile': 'ទម្រង់ឃ្លាំងសំឡេង',
    'vp.auto': 'ស្វ័យប្រវត្តិ (គំនូរជីវចល ឬ ភាពយន្តមនុស្ស)',
    'vp.animation': 'សំឡេងគំនូរជីវចល',
    'vp.human': 'សំឡេងភាពយន្តមនុស្ស',
    'p2.gpu': 'ម៉ាស៊ីន GPU Colab',
    'gpu.auto': 'ជ្រើសស្វ័យប្រវត្តិ — ល្អបំផុត → T4 (H100 → G4 → A100 → L4 → T4)',
    'gpu.t4': 'ឃ្លាំងឥតគិតថ្លៃ — T4 (0 ក្រេឌីត)',
    'gpu.l4': 'បង់ប្រាក់ Turbo — L4 (លឿន ~2.5×)',
    'gpu.a100': 'បង់ប្រាក់ Ultra — A100 (លឿន ~3.5×)',
    'gpu.g4': 'បង់ប្រាក់ Blackwell — G4 96GB (~4.5×)',
    'gpu.h100': 'បង់ប្រាក់ Extreme — H100 80GB (~5×)',
    'p2.colab_account': 'គណនី Colab គោលដៅ',
    'p2.colab_auto': 'ឃ្លាំងស្វ័យប្រវត្តិ (ប្តូរតាមកម្រិត)',
    'p2.audio_mix': 'ការលាយសំឡេង និងកាត់សាកល្បង',
    'p2.steps': 'ជំហាន Diffusion (6 លឿន, 8 ច្បាស់ល្អ)',
    'p2.bed_volume': 'កម្រិតសំឡេងបរិយាកាស (SFX Bed)',
    'p2.max_seconds': 'កាត់សាកល្បង (វិនាទី, ទទេ = រឿងពេញ)',
    'p2.max_seconds_ph': 'ឧ. 180 សម្រាប់សាកល្បង ៣ នាទី',
    'p2.preview_cast': 'មើលតួអង្គសាកល្បង',
    'p2.queue_job': 'ដាក់ជួរបញ្ចូលសំឡេង',
    'q.kpi_active': 'កំពុងបញ្ចូលសំឡេង',
    'q.kpi_queued': 'ក្នុងជួររង់ចាំ',
    'q.kpi_done': 'បានបញ្ចប់',
    'q.kpi_fail': 'បរាជ័យ / បោះបង់',
    'q.tab_all': 'ទាំងអស់',
    'q.tab_active': 'សកម្ម',
    'q.tab_completed': 'បានបញ្ចប់',
    'q.tab_failed': 'បរាជ័យ',
    'vb.title': 'ស្តាប់សាកល្បង និងជ្រើសរើសឃ្លាំងសំឡេង',
    'vb.sub': 'ស្តាប់សំឡេងតួអង្គខ្មែរដែលកំពុងប្រើ ឬកំណត់សំឡេងគំរូថ្មី។',
    'vb.refresh': 'ផ្ទុកសំឡេងឡើងវិញ',
    'vb.tab_roles': 'តួអង្គទាំង ១៤',
    'vb.tab_review': 'ពិនិត្យម្តងមួយៗ',
    'vb.tab_candidates': 'សំឡេងគំរូទាំងអស់',
    'vb.search_ph': 'ស្វែងរកតួអង្គ ឬសំឡេងគំរូ…',
    'gpu.kpi_total': 'គណនីសរុប',
    'gpu.kpi_free': 'ឃ្លាំង T4 ឥតគិតថ្លៃ',
    'gpu.kpi_paid': 'គណនីបង់ប្រាក់',
    'gpu.kpi_live': 'GPU កំពុងដំណើរការ',
    'gpu.pool_title': 'ឃ្លាំងគណនី GPU Colab',
    'gpu.pool_sub': 'ការងារ <strong>T4</strong> ឥតគិតថ្លៃប្តូរតែក្នុងគណនី FREE (0 ក្រេឌីត)។ <strong>L4 / A100 / G4</strong> ភ្ជាប់ទៅគណនីបង់ប្រាក់ ឬត្រឡប់ទៅ T4 ពេលបើកការការពារ។',
    'gpu.open_colab': 'បើក Colab ↗',
    'gpu.check_live': 'ពិនិត្យ GPU ផ្ទាល់',
    'gpu.chk_disconnect': 'ផ្តាច់ GPU បង់ប្រាក់ស្វ័យប្រវត្តិពេលចប់ជួរ (សន្សំ Compute Units)',
    'gpu.chk_fallback': 'ប្តូរពី GPU បង់ប្រាក់ (L4/A100/G4) → T4 ឥតគិតថ្លៃស្វ័យប្រវត្តិពេលមិនទំនេរ',
    'gpu.oauth_title': 'ភ្ជាប់គណនី Google / Colab បង់ប្រាក់',
    'gpu.oauth_sub': 'ការភ្ជាប់ OAuth ២ ជំហាន ជាមួយជម្រើស Proxy កម្ពុជា',
    'gpu.oauth_name': 'ឈ្មោះគណនី (កុំដកឃ្លា)',
    'gpu.oauth_tier': 'កម្រិតគណនី',
    'gpu.tier_paid': 'បង់ប្រាក់ (L4 / A100 / G4 តាមតម្រូវការ)',
    'gpu.tier_free': 'ឃ្លាំងឥតគិតថ្លៃ (T4 ប៉ុណ្ណោះ)',
    'gpu.proxy_ph': 'តំណ Proxy ជម្រើស (ឧ. http://127.0.0.1:7005)',
    'gpu.btn_start_oauth': '១. ទទួលតំណចូលគណនី Google',
    'gpu.code_ph': 'បិទភ្ជាប់កូដអនុញ្ញាត Google ទីនេះ...',
    'gpu.btn_finish_oauth': '២. បញ្ចប់ការចូលគណនី',
    'modal.peer_title': 'តំណ AutoSub Studio',
    'modal.peer_desc': 'ប្រើសម្រាប់ប៊ូតុងប្តូរស្ទូឌីយោ និងប៊ូតុង <strong>បើកក្នុង AutoSub ↗</strong> លើតុផលិតកម្ម។',
    'modal.peer_label': 'តំណមូលដ្ឋាន AutoSub',
    'modal.reset': 'កំណត់លំនាំដើម',
    'modal.save_url': 'រក្សាទុកតំណ',
    'modal.confirm_title': 'បញ្ជាក់សកម្មភាព',
    'modal.cancel': 'បោះបង់',
    'modal.remove': 'លុបចេញ',
    'q.auto_poll': 'ធ្វើបច្ចុប្បន្នភាពរៀងរាល់ 5 វិនាទី',
    'q.empty_filter': 'គ្មានការងារត្រូវនឹងតម្រងនេះទេ។',
    'q.empty_all': 'មិនទាន់មានការងារបញ្ចូលសំឡេងទេ។',
    'q.cast_prefix': 'តួអង្គ: ',
    'q.error_prefix': 'កំហុស: ',
    'q.watch_pd': 'ទស្សនាលើ Pixeldrain ↗',
    'q.direct_url': 'តំណចាក់ផ្ទាល់ ↗',
    'q.copy_direct': 'ចម្លងតំណផ្ទាល់',
    'q.terminal_logs': 'កំណត់ហេតុ Terminal',
    'q.btn_cancel': 'បោះបង់',
    'q.btn_retry': 'សាកល្បងម្តងទៀត',
    'q.btn_delete': 'លុប',
    'q.btn_clear_failed': 'លុបការងារបរាជ័យ',
    'q.btn_clear_history': 'លុបប្រវត្តិ',
    'q.btn_reset_db': 'សម្អាតទិន្នន័យទាំងអស់',
    'q.confirm_del_title': 'លុបការងារ',
    'q.confirm_del_msg': 'លុប "{title}" ចេញពីទិន្នន័យជួរឬ?',
    'q.confirm_del_active_msg': 'បញ្ឈប់ និងលុបការងារកំពុងដំណើរការ "{title}" ឬ?',
    'q.confirm_clear_failed_msg': 'លុបការងារបរាជ័យ/បោះបង់ចំនួន {n} ចេញពីប្រវត្តិឬ?',
    'q.confirm_clear_history_msg': 'លុបប្រវត្តិការងារដែលចប់ទាំង {n} ឬ? ការងារកំពុងដំណើរការមិនប៉ះពាល់ទេ។',
    'q.confirm_reset_db_msg': 'សម្អាតមូលដ្ឋានទិន្នន័យទាំងអស់ ({n} ការងារ + តួអង្គរឿងភាគដែលបានរក្សាទុក) ឬ? ការងារកំពុងដំណើរការនឹងត្រូវបញ្ឈប់។',
    'q.toast_deleted': 'បានលុបការងារ',
    'q.toast_cleared': 'បានលុប {n} ការងារ',
    'q.toast_nothing_to_clear': 'គ្មានទិន្នន័យត្រូវលុបទេ',
    'state.QUEUED': 'ក្នុងជួររង់ចាំ',
    'state.COMPLETED': 'បានបញ្ចប់',
    'state.FAILED': 'បរាជ័យ',
    'state.CANCELLED': 'បានបោះបង់',
    'state.PREPARING': 'កំពុងរៀបចំ',
    'state.TRANSLATING': 'កំពុងបកប្រែ',
    'state.DUBBING': 'កំពុងបញ្ចូលសំឡេង',
    'state.MUXING': 'កំពុងបញ្ចូលគ្នា',
    'state.UPLOADING': 'កំពុងផ្ទុកឡើង',
    'vb.ready': 'រួចរាល់',
    'vb.empty': 'ទទេ',
    'vb.active_prefix': 'កំពុងប្រើ: ',
    'vb.play': '▶ ចាក់ស្តាប់',
    'vb.play_pause': '▶ ចាក់ / ផ្អាក',
    'vb.assign': 'កំណត់ប្រើ',
    'vb.not_generated': 'មិនទាន់មានសំឡេងទេ — សូមកំណត់សំឡេងគំរូខាងក្រោម។',
    'vb.other_group': 'ផ្សេងៗ',
    'gpu.disconnect': 'ផ្តាច់ GPU',
    'gpu.remove': 'លុបចេញ',
    'cast.orig_modes': 'របៀបសំឡេងដើម',
    'cast.auto_match': 'ផ្គូផ្គងសំឡេងខ្មែរស្វ័យប្រវត្តិ (អាយុ + កម្ពស់សំឡេង)',
    'cast.clone_original': 'ចម្លងសំឡេងតួអង្គដើម',
    'cast.roles_group': 'តួអង្គទាំង ១៤',
    'cast.cands_prefix': 'សំឡេងគំរូ · ',
    'cast.cands_other': 'សំឡេងគំរូ · ផ្សេងៗ',
    'role.male_commander': 'ប្រុស · មេបញ្ជាការ (រឹងមាំ)',
    'role.male_gruff': 'ប្រុស · គ្រើម / ធ្ងន់',
    'role.male_deep': 'ប្រុស · សំឡេងធំ / ជ្រៅ',
    'role.male_adult': 'ប្រុស · ពេញវ័យ',
    'role.male_brisk': 'ប្រុស · រហ័សរហួន',
    'role.male_young': 'ប្រុស · យុវជន',
    'role.male_elder': 'ប្រុស · វ័យចំណាស់',
    'role.male_boy': 'ប្រុស · ក្មេងប្រុស',
    'role.female_warrior': 'ស្រី · អ្នកចម្បាំង (មុតមាំ)',
    'role.female_warm': 'ស្រី · កក់ក្តៅ',
    'role.female_soft': 'ស្រី · ទន់ភ្លន់',
    'role.female_young': 'ស្រី · យុវនារី',
    'role.female_mature': 'ស្រី · វ័យកណ្តាល / ចាស់ទុំ',
    'role.female_child': 'ស្រី · ក្មេងស្រី',
    'lang.switched': 'បានប្តូរភាសាទៅជាភាសាខ្មែរ'
  }
};

let currentLang = (localStorage.getItem(LANG_STORAGE_KEY) === 'km') ? 'km' : 'en';

function t(key, vars = null) {
  const dict = I18N[currentLang] || I18N.en;
  let str = dict[key] ?? I18N.en[key] ?? key;
  if (vars) {
    for (const [k, v] of Object.entries(vars)) {
      str = str.replace(new RegExp('\\{' + k + '\\}', 'g'), String(v));
    }
  }
  return str;
}

function tState(st) {
  const key = 'state.' + String(st || '').toUpperCase();
  const val = t(key);
  return val === key ? String(st || '') : val;
}

function tRole(arch) {
  const key = 'role.' + String(arch || '');
  const val = t(key);
  return val === key ? String(arch || '') : val;
}

function refreshCastSelectLabels() {
  document.querySelectorAll('#metaCastBox select[data-role], #castPreviewBox select[data-speaker]').forEach(sel => {
    sel.querySelectorAll('optgroup').forEach(og => {
      if (og.dataset.ogKey === 'orig') og.label = t('cast.orig_modes');
      else if (og.dataset.ogKey === 'roles') og.label = t('cast.roles_group');
      else if (og.dataset.ogKey === 'other') og.label = `${t('cast.cands_other')} (${og.dataset.ogCount || 0})`;
      else if (og.dataset.ogArch) og.label = `${t('cast.cands_prefix')}${tRole(og.dataset.ogArch)} (${og.dataset.ogCount || 0})`;
    });
    sel.querySelectorAll('option').forEach(opt => {
      const v = opt.value;
      if (v === 'auto_match') opt.textContent = t('cast.auto_match');
      else if (v === 'clone_original') opt.textContent = t('cast.clone_original');
      else if (v && !v.startsWith('cand:')) opt.textContent = tRole(v);
    });
  });
}

function applyLanguage(lang, notify = false) {
  currentLang = lang === 'km' ? 'km' : 'en';
  localStorage.setItem(LANG_STORAGE_KEY, currentLang);
  document.documentElement.lang = currentLang;
  document.body.classList.toggle('lang-km', currentLang === 'km');

  document.querySelectorAll('[data-i18n]').forEach(el => {
    const key = el.getAttribute('data-i18n');
    if (key) el.textContent = t(key);
  });
  document.querySelectorAll('[data-i18n-html]').forEach(el => {
    const key = el.getAttribute('data-i18n-html');
    if (key) el.innerHTML = t(key);
  });
  document.querySelectorAll('[data-i18n-placeholder]').forEach(el => {
    const key = el.getAttribute('data-i18n-placeholder');
    if (key) el.setAttribute('placeholder', t(key));
  });
  document.querySelectorAll('#langToggle .lang-btn').forEach(btn => {
    const active = btn.dataset.lang === currentLang;
    btn.classList.toggle('is-active', active);
    btn.setAttribute('aria-pressed', active ? 'true' : 'false');
  });

  const viewTitle = document.getElementById('topbarTitle');
  const viewDesc = document.getElementById('topbarDesc');
  if (viewTitle) viewTitle.textContent = t(`view.${currentView}.title`);
  if (viewDesc) viewDesc.textContent = t(`view.${currentView}.desc`);

  if (notify) toast(t('lang.switched'), 'ok');
}

const VIEWS = {
  studio: {
    title: 'Production Desk',
    desc: 'Select media, map Khmer cast voices, match subtitles, and queue dubbing jobs'
  },
  queue: {
    title: 'Dub Queue & Releases',
    desc: 'Track live dubbing pipelines, phase logs, and published Pixeldrain streams'
  },
  voices: {
    title: 'Voice Bank Studio',
    desc: 'Audition the 14 Khmer actor archetypes and manage harvested voice candidates'
  },
  gpu: {
    title: 'Colab GPU Pool',
    desc: 'Manage Free T4 rotation, Paid on-demand runtimes, safeguards, and Google OAuth'
  }
};

const PEER_STORAGE_KEY = 'khmer_studio_autosub_url';
const manifestFullUrl = location.origin + '/manifest.json';

let currentView = 'studio';
let queueFilter = 'all';
let vbActiveTab = 'roles';
let vbCacheData = null;
let vrFilter = 'needs_check';
let vrCursor = 0;
let vrDraft = { arch: '', region: '', age: 'adult' };
let vrSaving = false;
let vrAutoPlay = true;
let vrAudio = null;
let vrCurrentList = [];
let lastJobsData = [];
let selectedMovieId = '';
let selectedStreamUrl = '';
let pendingConfirmFn = null;

let metaRolePicks = {};
let vbAllCandidates = [];
let castOverrides = {};
let castPollSeq = 0;
let castPreviewAudio = null;
let castPreviewBtn = null;
let candPreviewAudio = null;

const openLogs = new Set();
let lastJobsRaw = '';

function esc(s) {
  return String(s ?? '').replace(/[&<>"']/g, c => ({
    '&': '&amp;',
    '<': '&lt;',
    '>': '&gt;',
    '"': '&quot;',
    "'": '&#39;'
  }[c]));
}

function defaultPeerUrl() {
  const host = location.hostname;
  if (host === '127.0.0.1' || host === 'localhost') {
    return location.protocol + '//' + host + ':7205';
  }
  return 'https://khmersub.sudolocal.qzz.io';
}

function getPeerUrl() {
  const saved = (localStorage.getItem(PEER_STORAGE_KEY) || '').trim().replace(/\/+$/, '');
  return saved || defaultPeerUrl();
}

function syncPeerLinks() {
  const a = document.getElementById('sisterSubLink');
  if (a) a.href = getPeerUrl();
}

function toast(msg, kind = 'info', actionLabel = '', actionFn = null) {
  const host = document.getElementById('toastHost');
  if (!host || !msg) return;
  const el = document.createElement('div');
  el.className = 'toast' + (kind === 'ok' ? ' is-ok' : kind === 'warn' ? ' is-warn' : kind === 'err' ? ' is-err' : '');
  const span = document.createElement('span');
  span.textContent = String(msg);
  el.appendChild(span);
  if (actionLabel && typeof actionFn === 'function') {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'sm cyan';
    btn.textContent = actionLabel;
    btn.onclick = () => {
      actionFn();
      el.remove();
    };
    el.appendChild(btn);
  }
  host.appendChild(el);
  while (host.children.length > 4) host.firstElementChild.remove();
  setTimeout(() => { el.remove(); }, kind === 'err' ? 5500 : 3800);
}

function openModal(id) {
  const m = document.getElementById(id);
  if (m) m.classList.add('is-open');
}

function closeAllModals() {
  document.querySelectorAll('.modal-overlay').forEach(m => m.classList.remove('is-open'));
}

function askConfirm(title, message, onConfirm, okLabel = 'Remove') {
  document.getElementById('confirmModalTitle').textContent = title;
  document.getElementById('confirmModalMsg').textContent = message;
  document.getElementById('confirmOkBtn').textContent = okLabel;
  pendingConfirmFn = onConfirm;
  openModal('confirmModal');
}

function setDrawer(open) {
  document.getElementById('sidebar').classList.toggle('is-open', open);
  document.getElementById('drawerBackdrop').classList.toggle('is-open', open);
}

function switchView(name, updateHash = true) {
  const target = VIEWS[name] ? name : 'studio';
  currentView = target;
  document.querySelectorAll('.view').forEach(v => {
    v.classList.toggle('is-active', v.dataset.view === target);
  });
  document.querySelectorAll('.nav-item').forEach(b => {
    b.classList.toggle('is-active', b.dataset.nav === target);
  });
  document.getElementById('topbarTitle').textContent = t(`view.${target}.title`);
  document.getElementById('topbarDesc').textContent = t(`view.${target}.desc`);
  setDrawer(false);
  if (updateHash && location.hash !== '#' + target) {
    history.replaceState(null, '', '#' + target);
  }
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

async function copyText(text, label) {
  try {
    await navigator.clipboard.writeText(text);
    toast('Copied ' + label, 'ok');
  } catch (_e) {
    toast('Could not copy to clipboard', 'warn');
  }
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
  box.innerHTML = metas.map(m => {
    const activeCls = selectedMovieId && selectedMovieId === m.id ? ' is-selected' : '';
    return `
      <div class="item${activeCls}" data-movie-id="${esc(m.id)}">
        <div style="display:flex; gap:10px; align-items:center; min-width:0;">
          ${m.poster ? `<img class="poster" src="${esc(m.poster)}" loading="lazy" alt="" />` : ''}
          <div style="min-width:0;">
            <div><strong>${esc(m.name)}</strong> ${m.year ? `<span class="meta">(${esc(m.year)})</span>` : ''}</div>
            <div class="meta mono">${esc(m.id)} · ${esc(m.source || '')}</div>
          </div>
        </div>
        <button type="button" class="sec sm" onclick='pickMovie(${JSON.stringify(m.name || "")}, ${JSON.stringify(m.id || "")}, ${JSON.stringify(m.type || "movie")})'>Select</button>
      </div>
    `;
  }).join('');
}

function _buildCastOptions(archs, selectedVal) {
  const modeOpts = `
    <optgroup data-og-key="orig" label="${esc(t('cast.orig_modes'))}">
      <option value="auto_match" ${selectedVal === 'auto_match' ? 'selected' : ''}>${esc(t('cast.auto_match'))}</option>
      <option value="clone_original" ${selectedVal === 'clone_original' ? 'selected' : ''}>${esc(t('cast.clone_original'))}</option>
    </optgroup>`;
  const roleOpts = (archs || []).map(
    a => `<option value="${esc(a)}" ${a === selectedVal ? 'selected' : ''}>${esc(tRole(a))}</option>`
  ).join('');
  const cands = vbAllCandidates || [];
  if (!cands.length) return modeOpts + `<optgroup data-og-key="roles" label="${esc(t('cast.roles_group'))}">${roleOpts}</optgroup>`;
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
      candGroups += `<optgroup data-og-arch="${esc(a)}" data-og-count="${grp.length}" label="${esc(t('cast.cands_prefix') + tRole(a))} (${grp.length})">${grp.map(candOpt).join('')}</optgroup>`;
    }
  }
  const other = cands.filter(c => !c.guessed_archetype || !orderSet.has(c.guessed_archetype));
  if (other.length) {
    candGroups += `<optgroup data-og-key="other" data-og-count="${other.length}" label="${esc(t('cast.cands_other'))} (${other.length})">${other.map(candOpt).join('')}</optgroup>`;
  }
  return modeOpts + `<optgroup data-og-key="roles" label="${esc(t('cast.roles_group'))}">${roleOpts}</optgroup>${candGroups}`;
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
      saveSeriesCast({ [roleKey]: arch }, true);
    }
  }
  if (castPreviewBtn && castPreviewBtn.dataset.role === roleKey) stopCastAudio();
}

async function saveSeriesCast(mapToSave = null, quiet = false) {
  const mid = (document.getElementById('media_id').value || '').trim();
  if (!mid) return;
  const payload = { media_id: mid, cast_map: mapToSave || Object.assign({}, metaRolePicks, castOverrides), merge: true };
  const res = await fetch('/api/series-cast', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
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
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ media_id: mid, reset: true })
  });
  if (res.ok) {
    metaRolePicks = {};
    castOverrides = {};
    document.getElementById('formMsg').textContent = 'Reset saved series cast for ' + baseMediaId(mid);
    toast('Reset series cast lock', 'warn');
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
      ${savedCount ? `<button type="button" class="sec sm" onclick="resetSeriesCast()">Reset</button>` : ''}
    ` : '';
    const header = `
      <div style="display:flex; gap:10px; align-items:center; width:100%; padding-bottom:8px; border-bottom:1px solid var(--border-subtle); flex-wrap:wrap;">
        ${data.poster ? `<img class="poster" src="${esc(data.poster)}" loading="lazy" alt="" style="width:42px; height:60px;" />` : ''}
        <div style="min-width:0; flex:1;">
          <div><strong>${esc(data.title || baseId)}</strong> ${data.year ? `<span class="meta">(${esc(data.year)})</span>` : ''}</div>
          <div class="meta">${esc([data.runtime, genres, 'Suggested Bank: ' + suggested].filter(Boolean).join(' · '))}</div>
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
      const charName = (c.character || '').replace(/\([^)]*\)/g, '').trim() || c.actor || '';
      const roleKey = charName.replace(/\s+/g, '_');
      const savedHit = savedCast[roleKey] || savedCast[charName] || savedNorm[_normRole(charName)];
      const curArch = metaRolePicks[roleKey] || savedHit || defaultPick;
      if (savedHit && !metaRolePicks[roleKey]) metaRolePicks[roleKey] = savedHit;
      if (roleKey && (metaRolePicks[roleKey] || savedHit)) castOverrides[roleKey] = curArch;
      return `
        <div class="item" style="flex-wrap:wrap; gap:8px;">
          <div style="display:flex; gap:8px; align-items:center; min-width:170px; flex:1;">
            ${c.profile_url ? `<img src="${esc(c.profile_url)}" loading="lazy" alt="" style="width:30px; height:30px; border-radius:50%; object-fit:cover; border:1px solid var(--border-subtle);" />` : ''}
            <div style="min-width:0;">
              <div><strong>${esc(charName || c.actor)}</strong>${c.actor && charName && c.actor !== charName ? ` <span class="meta">· ${esc(c.actor)}</span>` : ''}</div>
              <div class="meta">${esc(c.gender || 'unknown')}${c.age ? ' · age ' + esc(c.age) : ''} · hint: ${esc(c.suggested_archetype || '')}</div>
            </div>
          </div>
          <div style="display:flex; gap:6px; align-items:center; flex-shrink:0;">
            <select data-role="${esc(roleKey)}" data-hint="${esc(c.suggested_archetype || 'female_warm')}" style="width:auto; min-width:180px; max-width:250px;" onchange="onMetaRoleSelect(this)">
              ${_buildCastOptions(archs, curArch)}
            </select>
            <button type="button" class="sec sm" data-role="${esc(roleKey)}" data-hint="${esc(c.suggested_archetype || 'female_warm')}" style="min-width:34px; height:34px;" title="Play selected voice" onclick="toggleCastVoice(this)">▶</button>
          </div>
        </div>
      `;
    }).join('');
  } catch (err) {
    box.innerHTML = '<div class="meta">Metadata error: ' + esc(err && err.message ? err.message : err) + '</div>';
  }
}

async function pickMovie(title, mediaId, mediaType) {
  selectedMovieId = mediaId || '';
  document.querySelectorAll('#movieList .item').forEach(el => {
    el.classList.toggle('is-selected', el.dataset.movieId === selectedMovieId);
  });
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
    loadStreams(mediaId, mediaType)
  ]);
}

async function loadStreamsForCurrent() {
  const mediaId = document.getElementById('media_id').value.trim() || document.getElementById('movieQ').value.trim();
  const mediaType = document.getElementById('mediaType').value;
  await Promise.all([
    loadMediaMeta(mediaId, mediaType),
    loadStreams(mediaId, mediaType)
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
      s.is_mp4 ? 'MP4' : (s.is_hls ? 'HLS' : 'MKV')
    ].filter(Boolean).join(' · ');
    const badgeCls = s.oversized ? 'warn' : (s.is_mp4 && !s.is_hls ? 'ok' : 'cyan');
    const note = s.oversized
      ? 'Over 9.8GB cap (will transcode)'
      : (s.is_hevc ? 'HEVC (use MKV to skip CPU encode)' : (s.is_mp4 && !s.is_hls ? 'Fast MP4' : ''));
    const activeCls = selectedStreamUrl && selectedStreamUrl === s.url ? ' is-selected' : '';
    return `
      <div class="item${activeCls}" data-stream-url="${esc(s.url)}">
        <div style="min-width:0; flex:1;">
          <div>
            <span class="pill ${badgeCls}">${esc(tags)}</span>
            ${note ? `<span class="meta" style="margin-left:6px;">${esc(note)}</span>` : ''}
          </div>
          <div class="meta" style="margin-top:4px;">${esc((s.title || s.name || s.url).replace(/\n+/g, ' · '))}</div>
        </div>
        <button type="button" class="sec sm" onclick='useStream(${JSON.stringify(s.url)})'>Use</button>
      </div>
    `;
  }).join('');
}

function useStream(url) {
  selectedStreamUrl = url;
  document.querySelectorAll('#streamList .item').forEach(el => {
    el.classList.toggle('is-selected', el.dataset.streamUrl === url);
  });
  document.getElementById('video_url').value = url;
  document.getElementById('formMsg').textContent = 'Stream URL loaded into queue form.';
  toast('Stream URL loaded', 'ok');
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
      <div style="min-width:0;">
        <div><strong>${esc(r.media_title || r.media_id)}</strong> <span class="meta mono">(${esc(r.media_id)})</span></div>
        <div class="meta mono">${r.cue_count} cues · ${esc(r.style)} · ${esc(r.cache_key.slice(0, 10))}...</div>
      </div>
      <button type="button" class="sec sm" onclick='pickTrack(${JSON.stringify(r.media_title || "")}, ${JSON.stringify(r.media_id || "")}, ${JSON.stringify(r.cache_key)})'>Use</button>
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
  toast('Loaded AutoSub track: ' + (title || mediaId), 'ok');
  if (mediaId) {
    const mType = document.getElementById('mediaType').value;
    loadMediaMeta(mediaId, mType);
    loadStreams(mediaId, mType);
  }
}

function stopCastAudio() {
  if (castPreviewAudio) {
    castPreviewAudio.pause();
    castPreviewAudio = null;
  }
  if (castPreviewBtn) {
    castPreviewBtn.textContent = '▶';
    castPreviewBtn.classList.remove('is-playing');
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
  btn.classList.add('is-playing');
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
        headers: { 'Content-Type': 'application/json' },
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
        box.style.display = 'flex';
        box.innerHTML = `<div class="meta">Tagging cast preview... ${done}/${tot} (${pct}%)${spks ? ' — ' + esc(spks) : ''}</div><div class="bar"><div style="width:${pct}%"></div></div>`;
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
          <div style="flex:1; min-width:140px;"><strong>${esc(spk)}</strong> <span class="meta">(${counts[spk] || 0} cues · hint: ${esc(hintArch)})</span></div>
          <div style="display:flex; gap:6px; align-items:center; flex-shrink:0;">
            <select data-speaker="${esc(spk)}" data-hint="${esc(hintArch)}" style="width:auto; min-width:180px; max-width:250px;" onchange="onCastSelect(this)">
              ${_buildCastOptions(archs, displayMap[spk])}
            </select>
            <button type="button" class="sec sm" data-speaker="${esc(spk)}" data-hint="${esc(hintArch)}" style="min-width:34px; height:34px;" title="Play selected voice" onclick="toggleCastVoice(this)">▶</button>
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
    colab_account: (document.getElementById('colab_account')?.value || '').trim(),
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
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload)
  });
  const data = await res.json();
  if (res.ok) {
    msg.textContent = 'Queued job #' + data.id;
    toast('Queued dubbing job: ' + payload.title, 'ok', 'View Queue →', () => switchView('queue'));
  } else {
    msg.textContent = 'Error: ' + (data.error || res.status);
    toast('Queue error: ' + (data.error || res.status), 'err');
  }
  loadJobs();
}

async function jobAction(id, action) {
  await fetch('/api/jobs/' + encodeURIComponent(id) + '/' + action, { method: 'POST' });
  toast('Job ' + action + ' requested', action === 'cancel' ? 'warn' : 'ok');
  loadJobs();
}

function confirmDeleteJob(id) {
  const job = (lastJobsData || []).find(j => j.id === id);
  const title = job ? job.title : id;
  const isActive = job ? ACTIVE_STATES.includes(job.state) : false;
  const msgKey = isActive ? 'q.confirm_del_active_msg' : 'q.confirm_del_msg';
  askConfirm(t('q.confirm_del_title'), t(msgKey, { title }), async () => {
    const res = await fetch('/api/jobs/' + encodeURIComponent(id) + '/delete', { method: 'POST' });
    if (res.ok) {
      openLogs.delete(id);
      toast(t('q.toast_deleted'), 'ok');
    } else {
      const data = await res.json().catch(() => ({}));
      toast('Error: ' + (data.error || res.status), 'err');
    }
    loadJobs(true);
  }, t('q.btn_delete'));
}

function confirmClearJobs(scope) {
  const jobs = lastJobsData || [];
  const failCount = jobs.filter(j => ['FAILED', 'CANCELLED'].includes(j.state)).length;
  const finishedCount = jobs.filter(j => ['COMPLETED', 'FAILED', 'CANCELLED'].includes(j.state)).length;
  if (scope === 'failed' && failCount === 0) {
    toast(t('q.toast_nothing_to_clear'), 'warn');
    return;
  }
  if (scope === 'history' && finishedCount === 0) {
    toast(t('q.toast_nothing_to_clear'), 'warn');
    return;
  }
  let title = t('q.btn_clear_history');
  let msg = t('q.confirm_clear_history_msg', { n: finishedCount });
  let okLabel = t('q.btn_clear_history');
  if (scope === 'failed') {
    title = t('q.btn_clear_failed');
    msg = t('q.confirm_clear_failed_msg', { n: failCount });
    okLabel = t('q.btn_clear_failed');
  } else if (scope === 'all') {
    title = t('q.btn_reset_db');
    msg = t('q.confirm_reset_db_msg', { n: jobs.length });
    okLabel = t('q.btn_reset_db');
  }
  askConfirm(title, msg, async () => {
    const res = await fetch('/api/jobs/clear', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ scope })
    });
    const data = await res.json().catch(() => ({}));
    if (res.ok) {
      if (Array.isArray(data.deleted_ids)) {
        data.deleted_ids.forEach(id => openLogs.delete(id));
      } else if (scope === 'all') {
        openLogs.clear();
      }
      toast(t('q.toast_cleared', { n: data.deleted_jobs || 0 }), 'ok');
    } else {
      toast('Error: ' + (data.error || res.status), 'err');
    }
    loadJobs(true);
  }, okLabel);
}

const ACTIVE_STATES = ['QUEUED', 'TRANSCRIBING', 'TRANSLATING_SUB', 'TAGGING', 'DUBBING', 'MUXING', 'UPLOADING'];

function renderJobsList() {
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

  const jobs = lastJobsData || [];
  const activeCount = jobs.filter(j => ACTIVE_STATES.includes(j.state) && j.state !== 'QUEUED').length;
  const queuedCount = jobs.filter(j => j.state === 'QUEUED').length;
  const doneCount = jobs.filter(j => j.state === 'COMPLETED').length;
  const failCount = jobs.filter(j => ['FAILED', 'CANCELLED'].includes(j.state)).length;

  document.getElementById('qKpiActive').textContent = String(activeCount);
  document.getElementById('qKpiQueued').textContent = String(queuedCount);
  document.getElementById('qKpiDone').textContent = String(doneCount);
  document.getElementById('qKpiFail').textContent = String(failCount);
  const btnCF = document.getElementById('btnClearFailed');
  const btnCH = document.getElementById('btnClearHistory');
  if (btnCF) btnCF.disabled = failCount === 0;
  if (btnCH) btnCH.disabled = (doneCount + failCount) === 0;

  const badge = document.getElementById('navQueueBadge');
  const pendingTotal = activeCount + queuedCount;
  if (badge) {
    badge.style.display = pendingTotal > 0 ? 'inline-block' : 'none';
    badge.textContent = String(pendingTotal);
    badge.className = 'nav-badge ' + (activeCount > 0 ? 'is-amber' : 'is-emerald');
  }
  const led = document.getElementById('workerLed');
  const wtxt = document.getElementById('workerStatusText');
  if (led && wtxt) {
    led.className = 'led' + (activeCount > 0 ? ' is-busy' : '');
    wtxt.textContent = activeCount > 0 ? t('status.dubbing', { n: activeCount }) : (queuedCount > 0 ? t('status.queued', { n: queuedCount }) : t('status.standby'));
  }

  const filtered = jobs.filter(j => {
    if (queueFilter === 'active') return ACTIVE_STATES.includes(j.state);
    if (queueFilter === 'completed') return j.state === 'COMPLETED';
    if (queueFilter === 'failed') return ['FAILED', 'CANCELLED'].includes(j.state);
    return true;
  });

  if (!filtered.length) {
    box.innerHTML = `<div class="meta">${jobs.length ? t('q.empty_filter') : t('q.empty_all')}</div>`;
    return;
  }

  box.innerHTML = filtered.map(j => {
    const pct = j.total_cues ? Math.round((j.progress_cues / j.total_cues) * 100) : 0;
    const cast = Object.entries(j.cast_map || {}).map(([k, v]) => `${k}: ${v}`).join(' · ');
    const isOpen = openLogs.has(j.id);
    const gpuTier = j.gpu || 'T4';
    const gpuPillCls = gpuTier === 'T4' ? 'cyan' : 'violet';
    const acctChip = j.colab_account ? `<span class="pill">${esc(j.colab_account)}</span>` : '';
    return `
      <div class="job">
        <div class="job-top">
          <div style="min-width:0;">
            <strong>${esc(j.title)}</strong>
            <div class="meta mono" style="margin-top:3px;">${esc(j.media_id || j.id)} · ${esc(j.mode)} · ${esc(j.subtitle_source || 'autosub')} · ${esc(j.output_format)}</div>
          </div>
          <div class="toolbar">
            ${acctChip}
            <span class="pill ${gpuPillCls}">${esc(gpuTier)}</span>
            <span class="badge ${esc(j.state)}">${esc(tState(j.state))}${j.total_cues ? ` ${j.progress_cues}/${j.total_cues} (${pct}%)` : ''}</span>
          </div>
        </div>
        ${j.total_cues ? `<div class="bar"><div style="width:${pct}%"></div></div>` : ''}
        ${cast ? `<div class="meta" style="margin-top:6px;">${esc(t('q.cast_prefix'))}${esc(cast)}</div>` : ''}
        ${j.error ? `<div class="meta mono" style="color:#fda4af; margin-top:6px;">${esc(t('q.error_prefix'))}${esc(j.error)}</div>` : ''}
        <div class="actions">
          ${j.pixeldrain_url ? `<a class="pill ok" target="_blank" rel="noopener" href="${esc(j.pixeldrain_url)}">${esc(t('q.watch_pd'))}</a>` : ''}
          ${j.pixeldrain_direct ? `<a class="pill cyan" target="_blank" rel="noopener" href="${esc(j.pixeldrain_direct)}">${esc(t('q.direct_url'))}</a>` : ''}
          ${j.pixeldrain_direct ? `<button type="button" class="ghost sm" onclick='copyText(${JSON.stringify(j.pixeldrain_direct)}, ${JSON.stringify(t('q.direct_url'))})'>${esc(t('q.copy_direct'))}</button>` : ''}
          ${ACTIVE_STATES.includes(j.state) ? `<button type="button" class="danger sm" onclick="jobAction('${esc(j.id)}','cancel')">${esc(t('q.btn_cancel'))}</button>` : ''}
          ${['FAILED', 'CANCELLED'].includes(j.state) ? `<button type="button" class="sec sm" onclick="jobAction('${esc(j.id)}','retry')">${esc(t('q.btn_retry'))}</button>` : ''}
          <button type="button" class="ghost sm" style="color:#fda4af;" onclick="confirmDeleteJob('${esc(j.id)}')">${esc(t('q.btn_delete'))}</button>
        </div>
        ${j.log_tail ? `<details data-job-id="${esc(j.id)}" ${isOpen ? 'open' : ''} ontoggle="if(this.open)openLogs.add('${esc(j.id)}');else openLogs.delete('${esc(j.id)}');" style="margin-top:10px;"><summary class="meta" style="cursor:pointer;">${esc(t('q.terminal_logs'))}</summary><pre>${esc(j.log_tail)}</pre></details>` : ''}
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

async function loadJobs(forceRender = false) {
  const res = await fetch('/api/jobs');
  const raw = await res.text();
  if (!forceRender && raw === lastJobsRaw) return;
  lastJobsRaw = raw;
  lastJobsData = JSON.parse(raw);
  renderJobsList();
}

function renderVoiceBank() {
  const box = document.getElementById('voiceBankList');
  const data = vbCacheData;
  if (!data) return;
  const search = (document.getElementById('vbSearch')?.value || '').trim().toLowerCase();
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

  if (vbActiveTab === 'review') {
    renderVoiceReview(box, allCandidates, data.review_stats || {});
    return;
  }

  if (vbActiveTab === 'roles') {
    const shownArchs = archetypes.filter(arch => {
      if (!search) return true;
      const v = voiceByArch[arch] || {};
      return arch.toLowerCase().includes(search) || String(v.active_candidate || '').toLowerCase().includes(search);
    });
    if (!shownArchs.length) {
      box.innerHTML = '<div class="meta">No actor roles match your search.</div>';
      return;
    }
    const actorCards = shownArchs.map((arch, idx) => {
      const v = voiceByArch[arch] || { archetype: arch, active_file: '', active_url: '', active_candidate: '', candidates: [] };
      const f0 = v.f0_hz != null ? `${v.f0_hz} Hz` : '';
      const pickId = 'vbPick_' + idx;
      const makePickOpt = (c) => {
        const sel = c.name === v.active_candidate ? ' selected' : '';
        return `<option value="${esc(c.name)}"${sel}>${esc(candidateLabel(c))}</option>`;
      };
      const ownCands = allCandidates.filter(c => c.guessed_archetype === arch);
      let allOpts = ownCands.length
        ? `<optgroup label="${esc(tRole(arch))} (${ownCands.length})">${ownCands.map(makePickOpt).join('')}</optgroup>`
        : '';
      for (const otherArch of archetypes) {
        if (otherArch === arch) continue;
        const grp = allCandidates.filter(c => c.guessed_archetype === otherArch);
        if (grp.length) allOpts += `<optgroup label="${esc(tRole(otherArch))} (${grp.length})">${grp.map(makePickOpt).join('')}</optgroup>`;
      }
      const uncat = allCandidates.filter(c => !c.guessed_archetype || !archSet.has(c.guessed_archetype));
      if (uncat.length) allOpts += `<optgroup label="${esc(t('vb.other_group'))} (${uncat.length})">${uncat.map(makePickOpt).join('')}</optgroup>`;

      const pickerRow = allCandidates.length ? `
        <div class="toolbar" style="margin-top:10px;">
          <select id="${pickId}" style="flex:1; min-width:160px;">${allOpts}</select>
          <button class="sec sm" type="button" onclick="previewPickedCandidate('${pickId}')">${esc(t('vb.play'))}</button>
          <button class="primary sm" type="button" data-arch="${esc(arch)}" data-sel="${pickId}" onclick="assignFromSelect(this)">${esc(t('vb.assign'))}</button>
        </div>
      ` : '';

      return `
        <div class="job">
          <div class="job-top" style="margin-bottom:8px;">
            <div>
              <strong>${esc(tRole(arch))}${currentLang === 'km' ? ` <span class="meta mono" style="font-weight:400;">(${esc(arch)})</span>` : ''}</strong>
              <div class="meta mono">${esc([f0, v.active_candidate ? (t('vb.active_prefix') + v.active_candidate) : ''].filter(Boolean).join(' · '))}</div>
            </div>
            ${v.active_url ? `<span class="pill ok">${esc(t('vb.ready'))}</span>` : `<span class="pill warn">${esc(t('vb.empty'))}</span>`}
          </div>
          ${v.active_url ? `<audio controls preload="none" src="${esc(v.active_url)}?v=${ts}" style="width:100%;"></audio>` : `<div class="meta">${esc(t('vb.not_generated'))}</div>`}
          ${pickerRow}
        </div>
      `;
    }).join('');
    box.innerHTML = `<div class="vb-grid">${actorCards}</div>`;
    return;
  }

  const shownCands = allCandidates.filter(c => {
    if (!search) return true;
    return [c.name, c.label, c.guessed_archetype, ...(c.assigned_to || [])].join(' ').toLowerCase().includes(search);
  });
  if (!shownCands.length) {
    box.innerHTML = '<div class="meta">No harvested candidates match your search.</div>';
    return;
  }
  const candRows = shownCands.map((c, idx) => {
    const defArch = (c.assigned_to && c.assigned_to[0]) || c.guessed_archetype || archetypes[0] || 'male_adult';
    const actorOpts = archetypes.map(a => `<option value="${esc(a)}"${a === defArch ? ' selected' : ''}>${esc(a)}</option>`).join('');
    const assignedTxt = (c.assigned_to && c.assigned_to.length)
      ? `Active for: ${c.assigned_to.join(', ')}`
      : (c.guessed_archetype ? `Suggested: ${c.guessed_archetype}` : '');
    const actId = 'candActor_' + idx;
    return `
      <div class="item" style="flex-wrap:wrap; gap:10px;">
        <div style="min-width:190px; flex:1;">
          <div><strong>${esc(c.label || c.name)}</strong> ${c.f0_hz != null ? `<span class="meta mono">(${c.f0_hz} Hz)</span>` : ''}</div>
          ${assignedTxt ? `<div class="meta">${esc(assignedTxt)}</div>` : ''}
        </div>
        <audio controls preload="none" src="${esc(c.url)}?v=${ts}" style="height:34px; flex:1.2; min-width:200px;"></audio>
        <div class="toolbar">
          <select id="${actId}" style="width:auto; min-width:145px;">${actorOpts}</select>
          <button class="sec sm" type="button" data-cand="${esc(c.name)}" data-sel="${actId}" onclick="assignCandidateToActor(this)">Set Actor</button>
        </div>
      </div>
    `;
  }).join('');
  box.innerHTML = `<div class="jobs">${candRows}</div>`;
}

const VR_ROLE_GROUPS = [
  { title: 'Men', items: [
    ['male_adult', 'Man — Normal'],
    ['male_deep', 'Man — Deep'],
    ['male_commander', 'Man — Hero / Leader'],
    ['male_gruff', 'Man — Rough / Villain'],
    ['male_brisk', 'Man — Fast / Energetic'],
    ['male_young', 'Young Man'],
  ]},
  { title: 'Women', items: [
    ['female_warm', 'Woman — Warm / Normal'],
    ['female_soft', 'Woman — Soft / Gentle'],
    ['female_warrior', 'Woman — Strong'],
    ['female_young', 'Young Woman'],
  ]},
  { title: 'Kids', items: [
    ['male_boy', 'Boy'],
    ['female_child', 'Girl'],
  ]},
  { title: 'Elders', items: [
    ['male_elder', 'Older Man'],
    ['female_mature', 'Older Woman'],
  ]},
];
const VR_REGIONS = [
  ['', 'Any / Unset'],
  ['western', 'Western'],
  ['korean', 'Korean'],
  ['chinese', 'Chinese'],
  ['asian', 'Asian'],
  ['indian', 'Indian'],
  ['animation', 'Animation'],
];
const VR_AGES = [
  ['child', 'Child'],
  ['young', 'Young'],
  ['adult', 'Adult'],
  ['elder', 'Elder'],
];

function getVrFilteredList(allCandidates) {
  let list = allCandidates.slice();
  if (vrFilter === 'needs_check') {
    list = list.filter(c => !c.verified && c.needs_check);
  } else if (vrFilter === 'unverified') {
    list = list.filter(c => !c.verified);
    list.sort((a, b) => (b.needs_check ? 1 : 0) - (a.needs_check ? 1 : 0) || a.name.localeCompare(b.name));
  } else if (vrFilter === 'verified') {
    list = list.filter(c => c.verified);
  }
  return list;
}

function updateVrTabBadge(stats) {
  const btn = document.getElementById('vbReviewTabBtn');
  if (!btn) return;
  const total = stats.total || 0;
  const verified = stats.verified || 0;
  btn.textContent = total ? `1-by-1 Review (${verified}/${total})` : '1-by-1 Review';
}

function stopVrAudio() {
  if (vrAudio) {
    vrAudio.pause();
    vrAudio = null;
  }
}

function vrPlayUrl(url) {
  stopVrAudio();
  const audioEl = document.getElementById('vrAudioEl');
  if (audioEl && !url.includes('/emotion/')) {
    audioEl.currentTime = 0;
    audioEl.play().catch(() => {});
    return;
  }
  vrAudio = new Audio(url);
  vrAudio.play().catch(() => {});
}

function vrToggleMainPlay() {
  const audioEl = document.getElementById('vrAudioEl');
  if (!audioEl) return;
  if (audioEl.paused) audioEl.play().catch(() => {});
  else audioEl.pause();
}

function vrSetFilter(next) {
  vrFilter = next;
  vrCursor = 0;
  vrDraft = { arch: '', region: '', age: 'adult' };
  renderVoiceBank();
}

function vrJump(delta) {
  if (!vrCurrentList.length) return;
  stopVrAudio();
  vrCursor = (vrCursor + delta + vrCurrentList.length) % vrCurrentList.length;
  vrDraft = { arch: '', region: '', age: 'adult' };
  renderVoiceBank();
}

function vrPickField(field, val) {
  vrDraft[field] = val;
  document.querySelectorAll(`[data-vr-${field}]`).forEach(el => {
    el.classList.toggle('is-selected', el.getAttribute(`data-vr-${field}`) === val);
  });
}

async function vrDeleteEmotion(candName, emoFile) {
  const res = await fetch('/api/voice-bank/review', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ action: 'delete_emotion', candidate: candName, emotion_file: emoFile })
  });
  if (res.ok) {
    toast('Removed noisy emotion clip', 'ok');
    await loadVoiceBank();
  } else {
    const d = await res.json().catch(() => ({}));
    toast(d.error || 'Could not remove clip', 'err');
  }
}

async function vrSubmit(action) {
  if (vrSaving) return;
  const cur = vrCurrentList[vrCursor];
  if (!cur) return;
  const hasDraft = vrDraft._for === cur.name;
  stopVrAudio();
  const payload = action === 'delete'
    ? { action: 'delete', candidate: cur.name }
    : {
        action: 'verify',
        candidate: cur.name,
        archetype: (hasDraft && vrDraft.arch) ? vrDraft.arch : (cur.guessed_archetype || 'male_adult'),
        style_region: hasDraft ? vrDraft.region : (cur.style_region || ''),
        age_group: (hasDraft && vrDraft.age) ? vrDraft.age : (cur.age_group || 'adult'),
      };
  const msg = document.getElementById('voiceBankMsg');
  vrSaving = true;
  document.querySelectorAll('.vr-save, .vr-danger').forEach(b => { b.disabled = true; });
  try {
    const res = await fetch('/api/voice-bank/review', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      toast(data.error || 'Save failed', 'err');
      if (msg) msg.textContent = 'Error: ' + (data.error || res.status);
      return;
    }
    if (action === 'delete') {
      toast(`Deleted ${cur.label} (moved to _deleted/)`, 'warn');
      if (msg) msg.textContent = `Deleted ${cur.name}.`;
    } else {
      const renamed = data.old_name !== data.candidate ? ` → ${data.candidate}` : '';
      toast(`Saved ${data.archetype}${renamed}`, 'ok');
      if (msg) msg.textContent = `Verified ${data.candidate}.`;
      if (vrFilter === 'all' || vrFilter === 'verified') vrCursor += 1;
    }
    vrDraft = { arch: '', region: '', age: 'adult' };
    await loadVoiceBank();
  } finally {
    vrSaving = false;
    document.querySelectorAll('.vr-save, .vr-danger').forEach(b => { b.disabled = false; });
  }
}

function renderVoiceReview(box, allCandidates, stats) {
  updateVrTabBadge(stats);
  const total = stats.total || allCandidates.length;
  const verified = stats.verified || allCandidates.filter(c => c.verified).length;
  const needsCheck = stats.needs_check || allCandidates.filter(c => !c.verified && c.needs_check).length;
  const pct = total ? Math.round((verified / total) * 100) : 0;

  vrCurrentList = getVrFilteredList(allCandidates);
  if (vrFilter === 'needs_check' && !vrCurrentList.length && allCandidates.some(c => !c.verified)) {
    vrFilter = 'unverified';
    vrCurrentList = getVrFilteredList(allCandidates);
  }
  if (vrCursor >= vrCurrentList.length) vrCursor = 0;

  const filterBar = `
    <div class="vr-top">
      <div class="seg-tabs">
        <button type="button" class="seg-btn ${vrFilter === 'needs_check' ? 'is-active' : ''}" onclick="vrSetFilter('needs_check')">Check First (${needsCheck})</button>
        <button type="button" class="seg-btn ${vrFilter === 'unverified' ? 'is-active' : ''}" onclick="vrSetFilter('unverified')">Unverified (${Math.max(0, total - verified)})</button>
        <button type="button" class="seg-btn ${vrFilter === 'verified' ? 'is-active' : ''}" onclick="vrSetFilter('verified')">Verified (${verified})</button>
        <button type="button" class="seg-btn ${vrFilter === 'all' ? 'is-active' : ''}" onclick="vrSetFilter('all')">All (${total})</button>
      </div>
      <div class="toolbar" style="gap:14px;">
        <label style="display:flex; align-items:center; gap:6px; font-size:12.5px; color:var(--text-secondary); cursor:pointer;">
          <input type="checkbox" id="vrAutoPlayChk" ${vrAutoPlay ? 'checked' : ''} onchange="vrAutoPlay = this.checked" />
          Auto-play next
        </label>
        <div class="vr-progress"><strong>${verified}</strong> / ${total} verified (${pct}%)</div>
      </div>
    </div>
    <div class="vr-bar"><div style="width:${pct}%;"></div></div>
  `;

  if (!vrCurrentList.length) {
    box.innerHTML = `<div class="vr-wrap">${filterBar}<div class="vr-card"><div class="vr-title">All caught up in this filter!</div><div class="vr-sub">Switch to <strong>Unverified</strong> or <strong>All</strong> to review more voices.</div></div></div>`;
    return;
  }

  const cur = vrCurrentList[vrCursor];
  if (!vrDraft.arch || vrDraft._for !== cur.name) {
    vrDraft = {
      _for: cur.name,
      arch: cur.guessed_archetype || 'male_adult',
      region: cur.style_region || '',
      age: cur.age_group || 'adult',
    };
  }
  const ts = Date.now();
  const metaParts = [
    cur.source_movie ? `Movie: ${cur.source_movie}` : '',
    cur.dur_s != null ? `${cur.dur_s}s clip` : '',
    cur.verified ? 'Already verified' : 'Not verified yet',
  ].filter(Boolean).join(' · ');

  const roleGroupsHtml = VR_ROLE_GROUPS.map(g => `
    <div class="vr-group-box">
      <div class="vr-section-label">${esc(g.title)}</div>
      <div class="vr-chip-row">
        ${g.items.map(([id, lbl]) => `
          <button type="button" class="vr-chip ${vrDraft.arch === id ? 'is-selected' : ''}" data-vr-arch="${esc(id)}" onclick="vrPickField('arch', '${esc(id)}')">${esc(lbl)}</button>
        `).join('')}
      </div>
    </div>
  `).join('');

  const regionHtml = VR_REGIONS.map(([id, lbl]) => `
    <button type="button" class="vr-chip ${vrDraft.region === id ? 'is-selected' : ''}" data-vr-region="${esc(id)}" onclick="vrPickField('region', '${esc(id)}')">${esc(lbl)}</button>
  `).join('');

  const ageHtml = VR_AGES.map(([id, lbl]) => `
    <button type="button" class="vr-chip ${vrDraft.age === id ? 'is-selected' : ''}" data-vr-age="${esc(id)}" onclick="vrPickField('age', '${esc(id)}')">${esc(lbl)}</button>
  `).join('');

  const emos = cur.emotions || [];
  const emoHtml = emos.length ? `
    <div>
      <div class="vr-section-label">Emotion Clips Attached (${emos.length}) — delete any noisy or mixed one</div>
      <div class="vr-emos">
        ${emos.map(em => `
          <div class="vr-emo-pill">
            <span>${esc(em.name)}</span>
            <button type="button" class="sec sm" onclick="vrPlayUrl('${esc(em.url)}?v=${ts}')">▶</button>
            <button type="button" class="sec sm vr-danger" title="Remove this emotion clip" onclick="vrDeleteEmotion('${esc(cur.name)}', '${esc(em.file)}')">✕</button>
          </div>
        `).join('')}
      </div>
    </div>
  ` : '';

  box.innerHTML = `
    <div class="vr-wrap">
      ${filterBar}
      <div class="vr-card">
        <div class="vr-head">
          <div>
            <div class="vr-title">${esc(cur.label || cur.name)}</div>
            <div class="vr-sub">${esc(metaParts)}</div>
          </div>
          <span class="pill ${cur.verified ? 'ok' : (cur.needs_check ? 'warn' : '')}">${vrCursor + 1} of ${vrCurrentList.length}</span>
        </div>
        ${cur.hint ? `<div class="vr-hint">⚠ ${esc(cur.hint)}</div>` : ''}
        <div class="vr-player-row">
          <button type="button" class="vr-play-btn" onclick="vrToggleMainPlay()">${esc(t('vb.play_pause'))}</button>
          <audio id="vrAudioEl" controls preload="auto" src="${esc(cur.url)}?v=${ts}" style="flex:1; min-width:220px;"></audio>
        </div>
        ${emoHtml}
        <div>
          <div class="vr-section-label">Who does this voice sound like? (Pick 1 clean single person)</div>
          <div class="vr-group-grid">${roleGroupsHtml}</div>
        </div>
        <div class="row" style="gap:16px;">
          <div>
            <div class="vr-section-label">Movie Style</div>
            <div class="vr-chip-row">${regionHtml}</div>
          </div>
          <div>
            <div class="vr-section-label">Age Sound</div>
            <div class="vr-chip-row">${ageHtml}</div>
          </div>
        </div>
        <div class="vr-actions">
          <div class="toolbar">
            <button type="button" class="sec sm" onclick="vrJump(-1)">← Prev</button>
            <button type="button" class="sec sm" onclick="vrJump(1)">Skip →</button>
          </div>
          <div class="vr-kbd">Keys: Space play · Enter save · ←/→ move</div>
          <div class="toolbar">
            <button type="button" class="sm vr-danger" onclick="vrSubmit('delete')">🗑 Delete (Mixed / Bad)</button>
            <button type="button" class="sm vr-save" onclick="vrSubmit('verify')">✓ Save &amp; Next</button>
          </div>
        </div>
      </div>
    </div>
  `;

  if (vrAutoPlay) {
    const audioEl = document.getElementById('vrAudioEl');
    if (audioEl) audioEl.play().catch(() => {});
  }
}

async function loadVoiceBank() {
  const res = await fetch('/api/voice-bank');
  vbCacheData = await res.json();
  updateVrTabBadge((vbCacheData && vbCacheData.review_stats) || {});
  renderVoiceBank();
}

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
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ archetype, candidate })
  });
  const data = await res.json();
  if (res.ok) {
    msg.textContent = `Active voice for ${archetype} updated to ${candidate}.`;
    toast(`Assigned ${candidate} → ${archetype}`, 'ok');
  } else {
    msg.textContent = 'Error: ' + (data.error || res.status);
    toast('Voice update failed', 'err');
  }
  loadVoiceBank();
}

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

    const total = Array.isArray(profiles) ? profiles.length : 0;
    const paid = (profiles || []).filter(p => p.tier === 'paid').length;
    const free = total - paid;
    const liveCount = (profiles || []).reduce((acc, p) => acc + (Array.isArray(p.active_sessions) ? p.active_sessions.length : 0), 0);

    document.getElementById('gKpiTotal').textContent = String(total);
    document.getElementById('gKpiFree').textContent = String(free);
    document.getElementById('gKpiPaid').textContent = String(paid);
    document.getElementById('gKpiLive').textContent = String(liveCount);
    const gpuBadge = document.getElementById('navGpuBadge');
    if (gpuBadge) {
      gpuBadge.style.display = liveCount > 0 ? 'inline-block' : 'none';
      gpuBadge.textContent = String(liveCount) + ' LIVE';
    }

    const acctSel = document.getElementById('colab_account');
    if (acctSel && Array.isArray(profiles)) {
      const prevVal = acctSel.value;
      const authProfs = profiles.filter(p => p.authenticated);
      acctSel.innerHTML = '<option value="">Auto Pool (Rotate by Tier)</option>' + authProfs.map(p => {
        const tierTxt = String(p.tier || 'free').toUpperCase();
        const emailTxt = p.email ? p.email + ' · ' : '';
        return `<option value="${esc(p.name)}">${esc(p.name)} (${esc(emailTxt)}${esc(tierTxt)})</option>`;
      }).join('');
      if (prevVal && [...acctSel.options].some(o => o.value === prevVal)) {
        acctSel.value = prevVal;
      }
    }

    if (!Array.isArray(profiles) || !profiles.length) {
      box.innerHTML = '<div class="meta">No Colab accounts registered yet.</div>';
      return;
    }
    box.innerHTML = profiles.map(p => {
      const isPaid = p.tier === 'paid';
      const nextTier = isPaid ? 'free' : 'paid';
      const tierPill = isPaid
        ? '<span class="pill violet">PAID (L4/A100/G4)</span>'
        : '<span class="pill cyan">FREE (T4 Only)</span>';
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
        ? `<button type="button" class="danger sm" onclick='disconnectPaidGpu(${JSON.stringify(p.name)}, ${JSON.stringify(discEp)})'>${esc(t('gpu.disconnect'))}</button>`
        : '';
      return `
        <div class="item" style="flex-wrap:wrap; gap:10px;">
          <div style="flex:1; min-width:210px;">
            <div><strong>${esc(p.name)}</strong> <span class="meta mono" style="margin-left:6px;">${esc(p.email || '(unknown email)')}</span></div>
            <div style="margin-top:6px; display:flex; gap:6px; flex-wrap:wrap;">${tierPill} ${authPill} ${livePills} ${idlePaidPill} ${proxyPill} ${dupTxt}</div>
          </div>
          <div class="toolbar">
            ${discBtn}
            <button type="button" class="sec sm" onclick='toggleAccountTier(${JSON.stringify(p.name)}, ${JSON.stringify(nextTier)})'>Set ${isPaid ? 'Free' : 'Paid'}</button>
            <button type="button" class="sec sm" onclick='setAccountProxy(${JSON.stringify(p.name)}, ${JSON.stringify(nextProxy)})'>${p.has_proxy ? 'Direct IP' : 'Use KH Proxy'}</button>
            ${p.name !== 'default' ? `<button type="button" class="danger sm" onclick='removeColabAccount(${JSON.stringify(p.name)})'>${esc(t('gpu.remove'))}</button>` : ''}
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
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      auto_disconnect_paid_gpu: chkDisc ? chkDisc.checked : true,
      fallback_to_free_t4: chkFb ? chkFb.checked : true
    })
  });
  const data = await res.json();
  if (res.ok) {
    msg.textContent = `Saved GPU settings: auto-disconnect=${data.auto_disconnect_paid_gpu ? 'ON' : 'OFF'}, T4 fallback=${data.fallback_to_free_t4 ? 'ON' : 'OFF'}.`;
    toast('Saved GPU pool safeguards', 'ok');
  } else {
    msg.textContent = 'Settings error: ' + (data.error || res.status);
  }
}

async function disconnectPaidGpu(name, endpoint = '') {
  const msg = document.getElementById('oauthMsg');
  msg.textContent = `Disconnecting runtime on '${name}'...`;
  const res = await fetch('/api/colab-pool/disconnect', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ name, endpoint })
  });
  const data = await res.json();
  if (res.ok) {
    const n = Array.isArray(data.disconnected) ? data.disconnected.length : 0;
    msg.textContent = `Disconnected ${n} runtime(s) on '${name}'.`;
    toast(`Disconnected ${n} runtime(s) on ${name}`, 'ok');
  } else {
    msg.textContent = 'Disconnect error: ' + (data.error || res.status);
  }
  loadColabPool(true);
}

async function toggleAccountTier(name, tier) {
  const msg = document.getElementById('oauthMsg');
  const res = await fetch('/api/colab-pool/tier', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ name, tier })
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
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ name, proxy_url })
  });
  const data = await res.json();
  msg.textContent = res.ok
    ? (data.has_proxy ? `Enabled allocation proxy (${data.proxy_url}) for '${name}'.` : `Switched '${name}' back to Direct IP.`)
    : ('Proxy update error: ' + (data.error || res.status));
  loadColabPool();
}

function removeColabAccount(name) {
  askConfirm(
    `Remove Account '${name}'`,
    `Delete saved Colab OAuth profile '${name}' from the GPU pool?`,
    async () => {
      const msg = document.getElementById('oauthMsg');
      const res = await fetch('/api/colab-pool/remove', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ name })
      });
      const data = await res.json();
      msg.textContent = res.ok ? `Removed '${name}'.` : ('Remove error: ' + (data.error || res.status));
      toast(res.ok ? `Removed '${name}'` : 'Remove failed', res.ok ? 'warn' : 'err');
      loadColabPool();
    },
    'Remove'
  );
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
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ name, tier, proxy_url })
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
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ name, code })
  });
  const data = await res.json();
  if (!res.ok) {
    msg.textContent = 'Sign-in failed: ' + (data.error || res.status);
    return;
  }
  document.getElementById('oauthStep2').style.display = 'none';
  msg.textContent = `Connected ${data.email || data.name} as ${String(data.tier || '').toUpperCase()} (${data.name}).`;
  toast(`Connected ${data.email || data.name}`, 'ok');
  loadColabPool();
}

function hydrateIncomingLink() {
  const params = new URLSearchParams(location.search);
  const title = (params.get('title') || '').trim();
  const mediaId = (params.get('media_id') || params.get('imdb') || '').trim();
  const autosubKey = (params.get('autosub_key') || '').trim();
  if (title || mediaId || autosubKey) {
    switchView('studio');
    if (title) document.getElementById('title').value = title;
    if (mediaId) {
      document.getElementById('media_id').value = mediaId;
      document.getElementById('movieQ').value = mediaId;
      document.getElementById('q').value = mediaId;
    } else if (title) {
      document.getElementById('q').value = title;
    }
    if (autosubKey) document.getElementById('autosub_key').value = autosubKey;
    const mType = mediaId && hasEpisodeSuffix(mediaId) ? 'series' : 'movie';
    document.getElementById('mediaType').value = mType;
    toggleEpisodeInput();
    toast('Loaded from AutoSub Studio: ' + (title || mediaId), 'ok');
    if (mediaId) {
      loadMediaMeta(mediaId, mType);
      loadStreams(mediaId, mType);
    }
    loadAutosub(false, title);
    return;
  }
  const hash = location.hash.replace(/^#/, '');
  if (VIEWS[hash]) switchView(hash, false);
}

function wireEvents() {
  document.querySelectorAll('.nav-item').forEach(btn => {
    btn.addEventListener('click', () => switchView(btn.dataset.nav));
  });
  document.querySelectorAll('#langToggle .lang-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      if (btn.dataset.lang && btn.dataset.lang !== currentLang) {
        applyLanguage(btn.dataset.lang, true);
        if (lastJobsData.length) renderJobsList();
        if (vbCacheData) renderVoiceBank();
        refreshCastSelectLabels();
      }
    });
  });
  document.getElementById('drawerToggle').onclick = () => setDrawer(!document.getElementById('sidebar').classList.contains('is-open'));
  document.getElementById('drawerBackdrop').onclick = () => setDrawer(false);

  const stremioBtn = document.getElementById('stremioUrl');
  stremioBtn.querySelector('.txt').textContent = manifestFullUrl.replace(/^https?:\/\//, '');
  stremioBtn.onclick = () => copyText(manifestFullUrl, 'Stremio Manifest URL');

  document.getElementById('topRefreshBtn').onclick = () => {
    if (currentView === 'queue') loadJobs(true);
    else if (currentView === 'voices') loadVoiceBank();
    else if (currentView === 'gpu') loadColabPool(true);
    else loadJobs(true);
    toast(t('common.refreshed'), 'ok');
  };

  document.getElementById('addonSource').onchange = onSourceChange;
  document.getElementById('mediaType').onchange = toggleEpisodeInput;
  document.getElementById('customAddonUrl').onchange = saveCustomAddon;
  document.getElementById('mode').onchange = onModeChange;
  document.getElementById('movieQ').onkeydown = e => {
    if (e.key === 'Enter') { e.preventDefault(); loadCatalog(); }
  };
  document.getElementById('btnCatalogSearch').onclick = () => loadCatalog();
  document.getElementById('btnCatalogTrending').onclick = () => loadCatalog(true);
  document.getElementById('btnFetchStreams').onclick = () => loadStreamsForCurrent();
  document.getElementById('q').onkeydown = e => {
    if (e.key === 'Enter') { e.preventDefault(); loadAutosub(); }
  };
  document.getElementById('btnAutosubSearch').onclick = () => loadAutosub();
  document.getElementById('btnPreviewCast').onclick = () => previewCast();
  document.getElementById('jobForm').onsubmit = submitJob;
  document.getElementById('btnClearFailed').onclick = () => confirmClearJobs('failed');
  document.getElementById('btnClearHistory').onclick = () => confirmClearJobs('history');
  document.getElementById('btnResetDb').onclick = () => confirmClearJobs('all');
  document.getElementById('btnRefreshJobs').onclick = () => loadJobs(true);
  document.getElementById('btnRefreshVoices').onclick = () => loadVoiceBank();
  document.getElementById('btnCheckLiveGpus').onclick = () => loadColabPool(true);
  document.getElementById('chkAutoDisconnect').onchange = savePoolSettings;
  document.getElementById('chkFallbackT4').onchange = savePoolSettings;
  document.getElementById('btnStartOAuth').onclick = startColabOAuth;
  document.getElementById('btnFinishOAuth').onclick = finishColabOAuth;

  document.getElementById('btnOpenInAutosub').onclick = () => {
    const mid = document.getElementById('media_id').value.trim();
    const url = getPeerUrl() + (mid ? '/?imdb=' + encodeURIComponent(mid) : '/');
    window.open(url, '_blank', 'noopener');
  };

  document.querySelectorAll('#queueFilterTabs .seg-btn').forEach(btn => {
    btn.onclick = () => {
      queueFilter = btn.dataset.qfilter || 'all';
      document.querySelectorAll('#queueFilterTabs .seg-btn').forEach(b => b.classList.toggle('is-active', b === btn));
      renderJobsList();
    };
  });

  document.querySelectorAll('#vbTabs .seg-btn').forEach(btn => {
    btn.onclick = () => {
      vbActiveTab = btn.dataset.vbtab || 'roles';
      document.querySelectorAll('#vbTabs .seg-btn').forEach(b => b.classList.toggle('is-active', b === btn));
      renderVoiceBank();
    };
  });
  document.getElementById('vbSearch').oninput = () => renderVoiceBank();

  document.addEventListener('keydown', (e) => {
    if (currentView !== 'voices' || vbActiveTab !== 'review') return;
    const tag = (e.target && e.target.tagName) ? e.target.tagName.toLowerCase() : '';
    if (tag === 'input' || tag === 'textarea' || tag === 'select') return;
    if (e.code === 'Space') { e.preventDefault(); vrToggleMainPlay(); }
    else if (e.key === 'Enter') { e.preventDefault(); vrSubmit('verify'); }
    else if (e.key === 'ArrowRight') { e.preventDefault(); vrJump(1); }
    else if (e.key === 'ArrowLeft') { e.preventDefault(); vrJump(-1); }
  });

  // Peer modal
  document.getElementById('peerCfgBtn').onclick = () => {
    document.getElementById('peerUrlInput').value = getPeerUrl();
    openModal('peerUrlModal');
    document.getElementById('peerUrlInput').focus();
  };
  document.getElementById('peerCloseBtn').onclick = closeAllModals;
  document.getElementById('peerResetBtn').onclick = () => {
    localStorage.removeItem(PEER_STORAGE_KEY);
    syncPeerLinks();
    closeAllModals();
    toast('Reset AutoSub URL to default', 'ok');
  };
  document.getElementById('peerSaveBtn').onclick = () => {
    const val = document.getElementById('peerUrlInput').value.trim().replace(/\/+$/, '');
    if (val && !/^https?:\/\//i.test(val)) {
      toast('Enter a valid http:// or https:// URL', 'err');
      return;
    }
    if (val) localStorage.setItem(PEER_STORAGE_KEY, val);
    else localStorage.removeItem(PEER_STORAGE_KEY);
    syncPeerLinks();
    closeAllModals();
    toast('Saved AutoSub Studio URL', 'ok');
  };

  // Confirm modal
  document.getElementById('confirmCloseBtn').onclick = () => { pendingConfirmFn = null; closeAllModals(); };
  document.getElementById('confirmCancelBtn').onclick = () => { pendingConfirmFn = null; closeAllModals(); };
  document.getElementById('confirmOkBtn').onclick = async () => {
    const fn = pendingConfirmFn;
    pendingConfirmFn = null;
    closeAllModals();
    if (fn) await fn();
  };

  document.querySelectorAll('.modal-overlay').forEach(ov => {
    ov.addEventListener('click', e => {
      if (e.target === ov) closeAllModals();
    });
  });

  document.addEventListener('keydown', e => {
    if (e.key === 'Escape') {
      closeAllModals();
      setDrawer(false);
      return;
    }
    const tag = (e.target?.tagName || '').toLowerCase();
    if (['input', 'textarea', 'select'].includes(tag) || e.ctrlKey || e.metaKey || e.altKey) return;
    const map = { '1': 'studio', '2': 'queue', '3': 'voices', '4': 'gpu' };
    if (map[e.key]) switchView(map[e.key]);
  });
}

const savedCustom = localStorage.getItem('khmer_autodub_custom_addon') || '';
if (savedCustom) document.getElementById('customAddonUrl').value = savedCustom;

syncPeerLinks();
wireEvents();
applyLanguage(currentLang, false);
hydrateIncomingLink();

loadAddons();
loadCatalog(true);
loadAutosub();
loadJobs();
loadVoiceBank();
loadColabPool(true);
setInterval(loadJobs, 5000);
