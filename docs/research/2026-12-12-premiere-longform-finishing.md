# Premiere long-form finishing and automation: research note (2026-12-12)

Scope: finishing a 12-14 minute talking/commentary YouTube video cut from a live-stream rough cut, in desktop Premiere, plus the automation surface.

Access date for every source: 2026-12-12.

Labels: OFFICIAL = Adobe or YouTube first-party page. SECONDARY = third-party article, vendor blog, forum summary. ANECDOTAL = single user or forum report. UNVERIFIED = recollection or a claim not confirmed by a source.

Fetch status: [F] fetched and read. [X] WebFetch returned HTTP 403, so the content is a search excerpt. [E] search excerpt only. [S] summary produced by a small fetch model; re-check exact wording before relying on it.

Version context: Adobe's 27.0 announcement (dated 2026-11-10) is the current desktop release. Earlier 26.x builds still exist (Intel Macs stay on 26.x). Adobe's pages use both "Premiere" and "Premiere Pro" for the same app.

## Source register

| ID | URL | Type | Status |
|---|---|---|---|
| S1 | https://developer.adobe.com/uxp/migration-center/ | OFFICIAL | [S] |
| S2 | https://developer.adobe.com/premiere-pro/uxp/changelog | OFFICIAL | [S] |
| S3 | https://community.adobe.com/announcements-727/welcome-to-adobe-premiere-27-0-1655028 | OFFICIAL (Adobe community announcement, dated 2026-11-10) | [S] |
| S4 | https://news.adobe.com/news/2026/11/adobe-transforms-creative-cloud-tools | OFFICIAL (Adobe newsroom) | [S] |
| S5 | https://news.adobe.com/news/downloads/pdfs/2026/11/creative-cloud-release-max-2026.pdf | OFFICIAL | [E] |
| S6 | https://developer.adobe.com/premiere-pro/uxp/ | OFFICIAL (landing page only) | [F] NOT FOUND items |
| S7 | https://developer.adobe.com/uxp/migration-center/uxp-for-cep-devs/technical-migration-guide/ | OFFICIAL | [E] |
| S8 | https://blog.developer.adobe.com/en/publish/2026/09/investing-in-the-future-of-creative-cloud-extensibility-uxp-comes-to-our-flagship-applications | OFFICIAL (Adobe developer blog) | [E] |
| S9 | https://blog.developer.adobe.com/scripting-changes-in-adobes-video-applications-1bee1fc0fe47 | OFFICIAL (Adobe developer blog) | [E] |
| S10 | https://forums.creativeclouddeveloper.com/t/uxp-api-parity-for-mogrt-parameter-control-current-extendscript-support-status/12131 | SECONDARY (Adobe staff forum replies, not policy) | [E] |
| S11 | https://helpx.adobe.com/premiere/desktop/add-audio-effects/adjust-volume-and-levels/enhance-audio-overview.html | OFFICIAL | [X] |
| S12 | https://helpx.adobe.com/ca/premiere/desktop/add-audio-effects/adjust-volume-and-levels/enhance-speech.html | OFFICIAL | [X] |
| S13 | https://helpx.adobe.com/premiere/desktop/add-audio-effects/adjust-volume-and-levels/audio-editing-with-essential-sound-panel.html | OFFICIAL | [E] |
| S14 | https://helpx.adobe.com/premiere/desktop/edit-projects/edit-video-using-text-based-editing/overview-of-text-based-editing.html | OFFICIAL | [E] |
| S15 | https://helpx.adobe.com/premiere/desktop/edit-projects/edit-video-using-text-based-editing/detect-and-delete-pauses-in-transcripts.html | OFFICIAL | [E] (title) |
| S16 | https://helpx.adobe.com/premiere/desktop/add-audio-effects/adjust-volume-and-levels/automatically-duck-audio.html | OFFICIAL | [E] |
| S17 | https://helpx.adobe.com/premiere/desktop/whats-new/release-notes.html | OFFICIAL | [X] |
| S18 | https://helpx.adobe.com/premiere/desktop/add-video-effects/commonly-used-effects/auto-reframe-overview.html | OFFICIAL | [E] |
| S19 | https://helpx.adobe.com/premiere/desktop/add-text-images/insert-captions/auto-transcribe-video-using-speech-to-text.html | OFFICIAL | [E] |
| S20 | https://helpx.adobe.com/premiere/desktop/render-and-export/export-files/export-directly-to-adobe-media-encoder.html | OFFICIAL | [E] |
| S21 | https://helpx.adobe.com/ie/media-encoder/using/add-items-encoding-queue.chromeless.html | OFFICIAL | [E] |
| S22 | https://helpx.adobe.com/premiere-pro/using/importing-xml-project-files-final.html | OFFICIAL | [E] |
| S23 | https://helpx.adobe.com/si/premiere-pro/how-to/migrate-from-final-cut-pro.html | OFFICIAL | [E] |
| S24 | https://community.adobe.com/t5/premiere-pro-beta-discussions/now-in-beta-otio-import-and-export/m-p/14985932 | ANECDOTAL (community) | [E] |
| S25 | https://helpx.adobe.com/au/premiere-pro/using/whats-new/2024-1.html | OFFICIAL | [E] (title only) |
| S26 | https://support.google.com/youtube/answer/9884579 | OFFICIAL (YouTube Help) | [E] |
| S27 | https://support.google.com/youtube/answer/6388789 | OFFICIAL (YouTube Help) | [E] |
| S28 | https://www.creativebloq.com/news/adobe-premiere-pro-is-getting-an-ai-agent-to-do-the-boring-editing-jobs | SECONDARY | [E] |
| S29 | https://nofilmschool.com/adobe-local-mcp-integrations | SECONDARY | [E] |
| S30 | https://nofilmschool.com/adobe-premiere-update-27-0 | SECONDARY | [E] |
| S31 | https://www.redsharknews.com/adobe-max-2026-premiere-color-mode-mcp | SECONDARY | [E] |
| S32 | https://digitalproduction.com/2026/09/09/digital-anarchy-for-the-adobe-uxp-rewrite.md | SECONDARY (speculation) | [E] |
| S33 | https://github.com/morim3/mcp_adobe_premiere | SECONDARY (third-party code, not Adobe) | [E] |
| S34 | https://github.com/ayushozha/AdobePremiereProMCP | SECONDARY (third-party code, not Adobe) | [E] |
| S35 | https://blog.adobe.com/en/publish/2026/12/10/adobe-expands-ai-assistant-connectors | OFFICIAL (title only; body not read) | [E] title |
| S36 | https://www.online-tech-tips.com/how-to-edit-youtube-videos-5-best-practices/ | SECONDARY | [E] |
| S37 | https://www.veed.io/learn/jump-cuts | SECONDARY (vendor) | [E] |
| S38 | https://air.io/en/youtube-hacks/advanced-retention-editing-cutting-patterns-that-keep-viewers-past-minute-8 | SECONDARY (title only) | [E] title |
| S39 | https://www.opus.pro/blog/video-editing-tips | SECONDARY (vendor; data claim not explained) | [E] |
| S40 | https://www.movavi.com/learning-portal/youtube-editing-tips/ | SECONDARY (vendor) | [E] |
| S41 | https://subscribr.ai/youtube-strategy/editing-talking-head-videos-engaging | SECONDARY | [E] |
| S42 | https://www.adobevideopartner.com/customer-stories/extensibility-update/ | SECONDARY (partner briefing, undated) | [E] |
| S43 | https://community.adobe.com/questions-729/extendscript-to-uxp-for-premiere-pro-1553924 | ANECDOTAL (community thread; the Sept 2026 claim was in a related post whose URL was not confirmed) | [E] |

Note on conflicts: summaries of Adobe pages were produced by a small model and sometimes disagree with each other. Where they disagree, both versions are given below.

---

## Official workflow order

No Adobe page prescribes a finishing order for long-form commentary. The order below is assembled from the individual feature docs. Each step carries its own label.

Version and naming:
- Premiere 27.0 was announced 2026-11-10. Its headline items are Color Mode, an AI Assistant panel, generative audio tools, Crosstalk stem separation, and "Enhance Audio" with updated dialogue controls. [OFFICIAL S3]
- The 27.0 announcement calls the audio feature "Enhance Audio", not "Enhance Speech". The older help pages (S11, S12) use "Enhance Speech" or "Enhance Audio". [OFFICIAL S3, S11, S12]
- Version in which Enhance Speech first appeared: NOT FOUND.

Recommended order (feature-level, not an Adobe-stated sequence):

1. Import with automatic transcription on. Import settings can enable automatic transcription, and transcription preferences can auto-transcribe all imported clips. The Text-Based Editing workspace opens from there. [OFFICIAL S14]
2. Rough cut in Text-Based Editing. Delete filler words, pauses and dead text from the Transcript panel. Deleting transcript text removes the matching clips from the timeline and closes gaps. Footage can only be deleted from a sequence, not from source transcripts. [OFFICIAL S14]
3. Pauses. The shortest gap that counts as a pause is set in the Transcript view options. No recommended value found. [OFFICIAL S14, S15]
4. Dialogue audio. Enhance Speech/Audio runs on a selected dialogue clip. Two models: V1 runs on-device and includes source separation; V2 runs in the cloud as part of Firefly and uses two generative credits per minute. Choose a default in Preferences or switch per clip in the Properties panel. Mono and stereo only; stereo is output as a mono downmix. Mix Amount blends processed and original audio. [OFFICIAL S11, S12] (See the panel conflict below.)
5. Music and ambience. Tag music and ambience clips, then enable Ducking in the Essential Sound panel. Keep Auto-update keyframes on so ducking follows edits. Manual edits switch that option off. [OFFICIAL S16]
6. Loudness. NOT FOUND in this research.
7. Colour. Color Mode is a grading workspace in 27.0. The Lumetri Color effect stays available. Adobe describes Color Mode in the 27.0 announcement. [OFFICIAL S3] The claim that the Lumetri Color panel is being retired comes from a secondary summary only. [SECONDARY S30, UNVERIFIED]
8. Captions. Generate captions from the final edited sequence. Text-Based Editing does not support the captions workflow. Speech to Text options include language, speaker labelling, in-to-out range, and merging with an existing transcript. Caption presets, length, duration and gap are set in the caption settings. Export as .txt or .SRT. [OFFICIAL S19]
9. Titles and graphics. Essential Graphics or titles: NOT FOUND in this research.
10. Export. Export mode, then pick a format and preset, then Send to Media Encoder. Media Encoder adds the job to its queue and encodes the most recently saved version of the sequence. [OFFICIAL S20, S21]
11. Export preset. Premiere has a built-in YouTube preset. Queued jobs default to H.264 "Match Source - Adaptive High Bitrate" unless the sequence was last exported with other settings. The bitrate and codec values of the YouTube preset: NOT FOUND. [OFFICIAL S20]
12. Upload. Media Encoder's Publish area lists YouTube as an upload destination. [OFFICIAL S20]

Panel conflict (both OFFICIAL, conflicting):
- The Enhance Audio overview says the controls sit in the Properties panel. [OFFICIAL S11]
- The Essential Sound panel guide still describes the Enhance step there. [OFFICIAL S13]
- Check which location the installed version uses.

---

## Pro-editor practice (talking/commentary long-form)

No official Adobe or YouTube source covered pacing, jump cuts or intro length. Everything below is SECONDARY unless noted. The sources disagree on numbers, so treat them as ranges rather than rules.

- J-cuts and L-cuts: bring the next clip's audio in early (J), or let the previous clip's audio run over new visuals (L). Used to keep sentences intact while B-roll or cutaways play. [SECONDARY S36, S37]
- Jump cuts: remove ums, pauses, breaths and dead air. Cuts landing mid-word or mid-gesture draw attention to the edit. [SECONDARY S37]
- Pacing numbers conflict:
  - Calm talking-head sections around 15-25 seconds per cut, with a burst of 5-10 cuts every 2-3 minutes. [SECONDARY S41, source unidentified]
  - A visual break about every 20-30 seconds of talking head. [SECONDARY S41, unidentified]
  - A jump cut every 5-10 seconds in fast sections, and B-roll every 30-60 seconds. [SECONDARY S39 table]
  - A static talking head past about 40 seconds flattens attention. [SECONDARY S39, unidentified]
  - The Opus Pro figure is based on "13.5M analyzed clips", but the method is not explained. [SECONDARY S39, UNVERIFIED]
- Hiding splices: B-roll or a cutaway is the usual way to cover a splice between takes. [SECONDARY S37]
- Over-editing: stacked zooms, whooshes and jump cuts tire viewers, older audiences especially. [SECONDARY S39]
- Retention graph: several sources advise checking your own audience-retention graph over copying fixed cut intervals. [SECONDARY S36, S38 (title only)]
- Retention editing past 8 minutes: a title-only lead from S38; content not read. [SECONDARY, UNVERIFIED]
- Intro length: NOT FOUND in any source read.
- Chapters: see YouTube rules in the checklist. [OFFICIAL S26]
- End screens: see YouTube rules in the checklist. [OFFICIAL S27]
- Viewers can dismiss end screens with a "Hide" option, according to a YouTube community post. [ANECDOTAL, URL not individually read]

---

## Automation surface and deprecation

### ExtendScript, CEP and UXP

Adobe's official roadmap (S1, fetched via summary):
- UXP plugins and hybrid plugins for Premiere reach general availability "by MAX 2026". [OFFICIAL S1]
- The Marketplace stops accepting new CEP panels in December 2027. [OFFICIAL S1]
- Users are notified and CEP panels are disabled by default in December 2028. [OFFICIAL S1]
- CEP panels are scheduled for removal in December 2029 across all products. The roadmap says older versions remain available in N-1 and N-2. [OFFICIAL S1]
- Adobe calls these dates approximate and does not map them to specific Premiere versions. [OFFICIAL S1, S8, as summarised]
- Whether UXP reached general availability by MAX 2026: UNVERIFIED. No source confirmed it.
- ExtendScript: no dated removal milestone found in Adobe's docs. NOT FOUND. [OFFICIAL S1]
- An Adobe developer-blog note says the CEP retirement does not affect ExtendScript itself, with no ExtendScript timeline given. [OFFICIAL S9, E]
- Adobe staff replies on the developer forum say no removal of CEP or ExtendScript from Premiere is scheduled, and that ExtendScript stays supported until UXP equivalents exist. [SECONDARY S10]
- A March 2026 community post assumes ExtendScript support ends September 2026. The Adobe staff replies and the official roadmap do not support that date. [ANECDOTAL S43, UNVERIFIED / superseded]
- Speculation that panels could break before CEP's removal in 2029: [SECONDARY S32, speculation]

Conflicts in UXP history (both OFFICIAL, unresolved):
- Changelog: UXP support first appeared as a public beta in Premiere 25.2.0, dated 2024-12-04. [OFFICIAL S2]
- Staff forum replies: UXP API support introduced in 25.4 (MAX 2025). [SECONDARY S10]

Premiere UXP changelog entries (S2, fetched via summary; no dates except 25.2.0):
- 25.2.0: initial public beta of UXP, dated 2024-12-04. [OFFICIAL S2]
- 25.6.0: the official UXP release. The changelog says the UXP APIs are approaching parity with CEP and ExtendScript. [OFFICIAL S2]
- 26.2.0: UXP Hybrid Plugins, which can include native C++ code. [OFFICIAL S2]
- 26.3.0: Sequence.setSelection becomes synchronous. create*Action calls must run inside lockedAccess. [OFFICIAL S2]
- 26.5.0: host properties for application path and background colour. [OFFICIAL S2]
- 27.0.0: adds UXP 9.4 support and removes the Application class from the premierepro module. Any plugin using that class will break. [OFFICIAL S2, breaking change]
- Premiere 26.2+ supports hybrid plugins. [OFFICIAL S1]

Developer migration guidance:
- Replace ExtendScript/evalScript calls with direct UXP DOM calls. [OFFICIAL S7, S9, E]
- UXP method calls are asynchronous. Property reads and writes are synchronous. [SECONDARY, developer forum summary]
- A community thread says UXP in Premiere still lacks drag-and-drop initiation for third parties, with no release date given. [ANECDOTAL, community]

### Headless and command-line operation

- No documentation found showing Premiere running headless or from the command line. [NOT FOUND, S6 landing page only; S2 and S8 do not mention it]
- Adobe Media Encoder: no command-line or headless documentation found. [NOT FOUND]
- Media Encoder has watch folders and an option to start the queue automatically after an idle period. That is the closest documented route to unattended encoding. [OFFICIAL S21, E]
- Premiere can send sequences to the Media Encoder queue, so renders can run in the background. [OFFICIAL S20, E]
- Media Encoder's File menu includes "Add Premiere Sequence" for queuing sequences. [OFFICIAL S21, E]
- A community report says batched sequences did nothing when Start was pressed. [ANECDOTAL, unresolved]
- A scripting route via `app.encoder` in ExtendScript: from background recollection only, not in any source read. [UNVERIFIED]

### Adobe MCP and AI-agent integration

Announced at Adobe MAX, 2026-11-10:
- Local MCP integrations for Photoshop, Illustrator, Premiere and After Effects. Third-party agents work on native project files on the user's machine. Layers, bins and sequences stay editable, and the user can take over at any point. [OFFICIAL S4, fetched]
- Status: previewed, not shipping. Private beta is set for early 2027. [OFFICIAL S4, S5 (via summary)]
- Adobe's 2026-12-10 release still calls the integrations upcoming. [OFFICIAL S35, title only; body not read] [UNVERIFIED body]
- Named third-party agents such as ChatGPT or Claude: NOT FOUND in Adobe's MAX release. [OFFICIAL S4, NOT FOUND]
- Secondary coverage mentions ChatGPT and Claude as example agents. [SECONDARY S29, S28]
- The Adobe newsroom article names Google Drive and Slack as examples of other MCP-capable tools that can join the same workflow. [OFFICIAL S4, fetched]

Shipping now:
- Creative Agent in Premiere, with an AI Assistant panel that takes plain-language requests. Adobe says the AI assistant features are in beta. [OFFICIAL S4, S3]
- Shipped features the Assistant can do: apply effects to every clip in a sequence, track masked subjects through a frame, and adjust colour or exposure across a sequence. Adobe does not label these beta or GA separately. [OFFICIAL S4]

Third-party:
- Several community MCP servers for Premiere exist on GitHub. They are not Adobe products, and at least one is described as not endorsed or supported by Adobe. [SECONDARY S33, S34]

### FCP7 XML, EDL and OTIO import

FCP7 XML:
- Premiere imports FCP7 .xml files directly. It does not import FCPXML (.fcpxml). A third-party tool can convert .fcpxml to .xml. [OFFICIAL S22, S23 for the XML route; the .fcpxml limit: SECONDARY, community]
- The migration guide says many effects carry over, including motion, titles, some keyframes, dissolves, wipes, blend modes, speed changes, audio keyframes and levels. [OFFICIAL S23, E]
- The full list of what does not carry over: NOT FOUND.
- Common failure reports: a generic import error, and a file path with special characters that imports nothing. [ANECDOTAL, community]
- Old Final Cut XML v1 files can fail or import silently. [ANECDOTAL, community]

OTIO:
- OTIO export sits under the File menu's Export submenu. [SECONDARY S24, community]
- Carries clip markers (name, colour, comment, start, duration) and sequence frame size and sample rate. [ANECDOTAL S24]
- Sequence settings may need manual correction when an OTIO file made outside Premiere is imported. [ANECDOTAL S24]
- OTIO import was introduced as a beta. Its current status: UNVERIFIED.
- OTIO's Premiere path runs through FCP7 XML. [SECONDARY S24]

EDL:
- Whether Premiere imports EDLs: NOT FOUND.

---

## Auto features (scriptable?)

Scriptable = UNVERIFIED for every feature below, unless a source explicitly says so. None of the sources read said any of these can be driven by script.

| Feature | Exists? | Version | Key facts | Scriptable |
|---|---|---|---|---|
| Text-Based Editing | Yes [OFFICIAL S14] | NOT FOUND in excerpt. A Dec 2023 "What's new" page exists [OFFICIAL S25, title only]; mapping to a version UNVERIFIED | Transcript panel filter for text, filler words ("uh", "umm"), pauses, speakers. Bulk delete. Works in 18 languages per Speech to Text. Deleting transcript text cuts the timeline and closes gaps. [OFFICIAL S14, S15] | UNVERIFIED |
| Pause detection | Yes [OFFICIAL S15, title] | NOT FOUND | Minimum pause length set in Transcript View Options. [OFFICIAL S14] | UNVERIFIED |
| Remove filler words | Yes [OFFICIAL S14] | NOT FOUND | Via the Text-Based Editing filter. Separate from silence removal. Bulk mute or bleep is a different tool. [OFFICIAL S14] | UNVERIFIED |
| Enhance Speech / Enhance Audio | Yes [OFFICIAL S11, S12] | Introduction NOT FOUND. Named "Enhance Audio" with updated dialogue-clarity controls in 27.0 [OFFICIAL S3] | V1 on-device with source separation. V2 in cloud via Firefly, 2 generative credits per minute. Mono/stereo only; stereo downmixed. Mix Amount slider. Crosstalk is a separate 27.0 tool. [OFFICIAL S11, S12, S3] | UNVERIFIED |
| Auto Ducking | Yes [OFFICIAL S16] | Manual-keyframe workflow in older guides; 27.0 regenerates keyframes automatically when clips change [OFFICIAL S3] | Tag Music or Ambience, enable Ducking in Essential Sound panel, keep Auto-update keyframes on. A bug where deleted ducking keyframes still affected audio was fixed in 26.5 [OFFICIAL S17, E]. Sensitivity results changed in 26.5 [OFFICIAL S17, E]. | UNVERIFIED |
| Auto Reframe | Yes [OFFICIAL S18] | Introduction NOT FOUND. No 27.0 change found. Release notes say it runs faster on Windows with NVIDIA RTX GPUs; not tied to a version [OFFICIAL S17, E] | Reframes sequences for square, vertical and 16:9. Target resolution set in the Auto Reframe Sequence dialog. A 9:16 result from a vertical target size is an inference, not stated. [OFFICIAL S18] | UNVERIFIED |
| Speech to Text / captions | Yes [OFFICIAL S19] | No 27.0 change found. One user reports unreliable transcription, unresolved [ANECDOTAL] | Options listed above in Official workflow step 8. Captions cannot use Text-Based Editing; generate from the final sequence. [OFFICIAL S19] | UNVERIFIED |
| Color Mode | Yes [OFFICIAL S3] | 27.0 [OFFICIAL S3]; out of beta [SECONDARY S31] | Grading workspace behind a Color tab. [OFFICIAL S3] | UNVERIFIED |
| Crosstalk | Yes [OFFICIAL S3] | 27.0 [OFFICIAL S3] | Splits overlapping speakers into separate stems. [OFFICIAL S3] | UNVERIFIED |

Other 27.0 items with no detail in the sources read: Generative Media Tool, Generative Extend for transitions, Speed/Duration dialog redesign, live waveforms while recording. [OFFICIAL S3]

---

## Not found / unverified

NOT FOUND (no source located):
- Official finishing order for long-form commentary.
- Loudness target or normalisation guidance (for YouTube or otherwise).
- Titles and Essential Graphics / MOGRT workflow in current versions.
- Intro length guidance for talking-head long-form.
- Recommended YouTube export bitrate, codec and frame rate in Premiere's preset.
- Introduction version for Enhance Speech, Auto Reframe and Text-Based Editing.
- Any Auto Reframe change in 27.0.
- Any Speech to Text or caption change in 27.0.
- Named third-party agents in Adobe's MCP announcement.
- Any headless, batch or command-line Premiere or Media Encoder mode.
- Full list of what is lost in FCP7 XML import.
- EDL import support in Premiere.
- Scripting support for any auto feature.
- An official Premiere UXP plugin FAQ or capabilities list. The landing page (S6) had none.

UNVERIFIED (claimed, not confirmed):
- That UXP reached general availability by MAX 2026. (S1 gives it as a target only.)
- The September 2026 ExtendScript end date. (S43, superseded by staff replies and the roadmap.)
- The `app.encoder` ExtendScript object. (Recollection only.)
- The Lumetri Color panel being retired. (S30, secondary.)
- Premiere's OTIO import status beyond beta. (S24.)
- The Adobe Dec 10, 2026 blog's content. (S35: title only, mentions Claude connectors. Body not read.)
- The pacing numbers in the pro-editor section, which conflict. (See that section.)
- The Opus Pro "13.5M clips" claim. (S39.)

Access limits: helpx pages S11, S12 and S17 returned HTTP 403 to WebFetch. Their content comes from search excerpts. Re-check them in a browser before relying on exact wording.

---

## Finishing checklist a Premiere agent could follow

Each step is tagged with the label of its source. Steps tagged NOT FOUND or UNVERIFIED need a human check before use.

1. Enable automatic transcription on import, and set transcription to run for all imported clips. [OFFICIAL S14]
2. Open the Text-Based Editing workspace. Use the Transcript panel filter to find filler words and pauses. Review the list, then bulk delete. Confirm gaps close correctly on the timeline. [OFFICIAL S14, S15]
3. Set the minimum pause length in Transcript View Options. Recommended value: NOT FOUND. Choose by ear and review. [OFFICIAL S14, NOT FOUND for value]
4. Tag dialogue clips. Run Enhance Audio/Speech on them. Choose V1 (on-device) or V2 (cloud, costs credits per minute) per clip. Use Mix Amount to balance. Check mono/stereo input format. Panel location depends on version. [OFFICIAL S11, S12, S13]
5. Tag music and ambience clips. Enable Ducking in the Essential Sound panel. Keep Auto-update keyframes on. [OFFICIAL S16]
6. Set loudness to a target. Target value: NOT FOUND. Do not assume one. [NOT FOUND]
7. Apply colour in Color Mode or with the Lumetri Color effect. Workspace details: 27.0 announcement only. [OFFICIAL S3, SECONDARY S30 for panel status]
8. Generate captions from the final sequence, not an earlier cut. Export .SRT. Check transcript accuracy manually, since unreliable results were reported. [OFFICIAL S19, ANECDOTAL for reliability]
9. Titles and graphics: NOT FOUND in this research. Check Essential Graphics docs in the installed version. [NOT FOUND]
10. Chapters: write a timestamp list in the description. Start at 00:00. At least three entries, ascending, at least 10 seconds per chapter. Your list overrides YouTube's automatic chapters. [OFFICIAL S26]
11. End screen: add in YouTube Studio's Editor. Place in the last 5-20 seconds. Up to four elements for 16:9. Video must be at least 25 seconds. [OFFICIAL S27]
12. Export: open Export mode and pick the YouTube preset explicitly. The default queue preset is H.264 Match Source Adaptive High Bitrate unless the last export settings apply. Send to Media Encoder. Save the sequence first, since Media Encoder encodes the saved version. Start the queue. [OFFICIAL S20, S21]
13. Upload: choose YouTube in Media Encoder's Publish area, or upload the file separately. [OFFICIAL S20]
14. Pacing: avoid long static talking-head stretches. Break them with B-roll or cutaways. Use J/L cuts where a sentence crosses a cut. Check the retention graph after upload, not fixed cut intervals. [SECONDARY S36, S37, S39, S41]
15. Avoid stacking zooms, whooshes and jump cuts together. [SECONDARY S39]
16. Automation: there is no documented headless or CLI route for Premiere or Media Encoder. Unattended work is limited to the idle-start queue and watch folders in Media Encoder. [NOT FOUND for headless; OFFICIAL S21 for watch folder and idle-start]
17. Scripting: target UXP, not new CEP or ExtendScript work. CEP's marketplace cutoff is December 2027. Version 27.0 removes the Application class from the premierepro module. [OFFICIAL S1, S2]
18. MCP or agent control of Premiere: preview only, private beta early 2027. Do not plan on it for this pipeline yet. [OFFICIAL S4, S5]
19. Before any scripted or agent-driven step, verify the exact feature is scriptable on the installed version. Every auto feature above is UNVERIFIED for scripting. [UNVERIFIED]
