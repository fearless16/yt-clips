# AMD GPU parallelism for the yt-clips pipeline: verified facts and open questions

- Access date for every source: 2026-12-12
- Target hardware: AMD Radeon AI PRO R9700 (RDNA4, 32 GB GDDR6, Windows 11)
- Labels: OFFICIAL (project docs, readme, vendor), SECONDARY (third-party write-up, search snippet, mailing list, bug tracker), ANECDOTAL (single user report or forum post), UNVERIFIED (claimed by us or a source, not checked), NOT FOUND (no source located).

## How this was gathered (read first)

- About 24 WebSearch and WebFetch calls were used.
- WebFetch returns a small-model summary of the page text it read, not raw text. Long pages were read in chunks, and that coverage is stated per source. No claim below is a verbatim quote.
- Blocked or incomplete: trac.ffmpeg.org wiki pages (bot-protection page returned); a direct fetch of the AMD R9700 product page timed out, so its spec claims rest on a search snippet; the ffmpeg-filters page was read only for its first 100k of about 593k characters.
- Nothing was installed or downloaded. No file other than this one was written.
- Caveat about the test machine: the system AGENTS.md lists the GPU as "AMD Radeon(TM) Graphics (Vulkan, UMA)" with 64 GB RAM. That description matches the integrated Radeon of a Ryzen 7 9700X, not a discrete R9700. This is our inference from the name, not verified. Confirm which adapter each tool actually uses before any benchmark (see the last section).

## Sources

| ID | Label | URL | How it was read |
|---|---|---|---|
| S1 | OFFICIAL | https://ffmpeg.org/ffmpeg-codecs.html | WebFetch summary of three chunks (0-100k, 100k-200k, 200k-end). Chunk 1 summary reported truncation after the mjpeg entries; chunk 2 began at the wavpack entry, so a small gap is possible. |
| S2 | OFFICIAL | https://ffmpeg.org/ffmpeg-filters.html | WebFetch summary of the first 100k characters only (table of contents and early sections). |
| S3 | SECONDARY | https://www.amd.com/en/products/graphics/workstations/radeon-ai-pro/ai-9000-series/amd-radeon-ai-pro-r9700.html | Search snippet. Direct fetch timed out. |
| S4 | SECONDARY | https://www.gigabyte.com/se/Graphics-Card/GV-R9700AI-TOP-32GD-rev-11/sp | Search snippet (partner board listing). |
| S5 | OFFICIAL (AMD SDK project wiki) | https://github.com/GPUOpen-LibrariesAndSDKs/AMF/wiki/Recommended-FFmpeg-Encoder-Settings | WebFetch summary, full page. |
| S6 | SECONDARY | https://ffmpeg.org/doxygen/8.0/amfenc__h264_8c_source.html | Search result listing; help-output details came from the search summary, not from a fetch. |
| S7 | OFFICIAL | https://trac.ffmpeg.org/wiki/Hardware/AMF | Blocked (bot-protection page). Not read. |
| S8 | OFFICIAL | https://trac.ffmpeg.org/wiki/HWAccelIntro | Blocked (bot-protection page). Not read. |
| S9 | OFFICIAL | https://github.com/ggml-org/whisper.cpp | WebFetch summary, README. |
| S10 | SECONDARY | https://phoronix.com/news/whisper-cpp-1.8.3-12x-perf | Search snippet. |
| S11 | SECONDARY | https://www.mintlify.com/peteonrails/voxtype/features/gpu-acceleration | Search snippet (third-party tool docs). |
| S12 | ANECDOTAL | https://forum.shotcut.org/t/support-gpu-accelerated-whisper-on-more-platforms/51218 | Search snippet. |
| S13 | not read (lead) | https://github.com/DomoticX/whisper.cpp-windows-vulkan | Listed in search results only. |
| S14 | OFFICIAL | https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md | WebFetch summary, server README. |
| S15 | OFFICIAL | https://github.com/mostlygeek/llama-swap | WebFetch summary, README. The README points to the example config as the field reference. |
| S16 | OFFICIAL | https://raw.githubusercontent.com/mostlygeek/llama-swap/main/docs/config.example.yaml | WebFetch summary of the example config. (The root-path raw file returned only a relocation notice.) |
| S17 | SECONDARY | https://docs.vulkan.org/tutorial/latest/AI_Assisted_Vulkan/03_model_selection_specialization/03_hardware_vram.html | Search summary. |
| S18 | SECONDARY | https://github.com/ggml-org/llama.cpp/discussions/10879 and https://github.com/ggml-org/llama.cpp/discussions/12629 | Search results. Which discussion holds the RADV tip was not confirmed. |
| S19 | ANECDOTAL | https://lilting.ch/en/articles/radeon-8060s-vulkan-regression | Search snippet (APU regression report). |
| S20 | SECONDARY | https://emby.media/compared/subtitle-burn-in-results.html | Search snippet. Figures were not extracted. |
| S21 | ANECDOTAL | https://lists.ffmpeg.org/pipermail/ffmpeg-user/2018-December/042528.html | Search snippet. |
| S22 | SECONDARY | https://ffmpeg.org/pipermail/ffmpeg-devel/2023-June/311048.html | Search snippet (mailing-list patch). Merge status not checked. |
| S23 | SECONDARY | https://trac.ffmpeg.org/ticket/8512 ; https://trac.ffmpeg.org/ticket/11143 ; https://ffmpeg.org/pipermail/ffmpeg-trac/2024-October/071191.html | Search snippets (bug-tracker titles and summaries). |
| S24 | OFFICIAL | https://playwright.dev/docs/api/class-page | WebFetch summary, chunk 100k-200k (contains page.screenshot). |
| S25 | OFFICIAL | https://playwright.dev/docs/api/class-browser | WebFetch summary (newContext and newPage options). |
| S26 | OFFICIAL | https://developer.chrome.com/docs/automation-and-testing/headless-cli?hl=ja | Search summary only. Not fetched. |
| S27 | SECONDARY | https://codereview.chromium.org/2814043002 ; https://groups.google.com/a/chromium.org/g/headless-dev/c/0raEy5mDfkM | Search snippets. |
| S28 | SECONDARY | https://developers.cloudflare.com/browser-run/features/custom-fonts/index.md ; https://macmyths.com/how-to-fix-fonts-not-loading-in-website-screenshots/ | Search snippets. |
| S29 | ANECDOTAL | (source URL not identified in the search output) | Blog figures on 4K-to-1080p decode, quoted by the search summary. |

## 1. ffmpeg on Windows: AMF encoders, decode acceleration, Vulkan and OpenCL filters

### 1a. AMF encoders (h264_amf, hevc_amf, av1_amf)

- OFFICIAL [S5]: AMD's recommended FFmpeg settings page covers h264_amf, hevc_amf and av1_amf. Presets are speed, balanced and quality for H.264 and HEVC; AV1 also accepts high_quality. Sample settings assume 1920x1080 at 60 fps.
- OFFICIAL [S5]: Profiles (archive, VoD, broadcast, recording, streaming, casting, conferencing) set -rc (vbr_peak, cbr), -maxrate, -bufsize, -g, -max_b_frames or -bf, and optional pre-analysis flags (-preanalysis, -pa_lookahead_buffer_depth 40, -pa_taq_mode 2, -pa_adaptive_mini_gop). Other recurring flags: -vbaq true for H.264 and HEVC, -aq_mode caq for AV1, -preencode true, -high_motion_quality_boost_enable true.
- OFFICIAL [S5] (internal inconsistencies noted by our reader): an HEVC broadcast sample has what looks like a typo in -rc; the conferencing table's GOP and VBV buffer values do not match the samples.
- OFFICIAL [S5]: The page does not list -qp_i, -qp_p, -qp_b, -usage, -pix_fmt, -header_insertion_mode or -async_depth. Constant-QP is described only conceptually.
- SECONDARY [S6, search summary of FFmpeg help output and source]: h264_amf -usage accepts 0 to 5 (default "transcoding"); av1_amf -usage accepts -1 to 1 (default -1). -rc includes cqp and cbr in help output; the source also has qvbr, hqvbr and hqcbr. A QVBR quality level of 1 to 51 is mentioned in the AMD wiki summary. Verify with `ffmpeg -h encoder=h264_amf` on the actual build.
- NOT FOUND: an AMF section in the official ffmpeg-codecs page as read [S1]. AMF is documented in the AMD wiki [S5] and in ffmpeg help output, not in the chunks we read.
- AV1 on R9700: SECONDARY [S3, S4]. The product listing (seen in a search snippet) lists H.264, H.265/HEVC and AV1 encode and decode. The AMD page itself was not fetched.
- UNVERIFIED: whether av1_amf initialises and encodes on this card under the installed driver. Test it (section 6, item 1).
- NOT FOUND: AMD or ffmpeg guidance on the best -quality, -rc or -qp setting for this card specifically. The S5 profiles are the only AMD starting point found.

### 1b. Decode acceleration (-hwaccel d3d11va, dxva2)

- NOT FOUND in any official text read. The ffmpeg hardware-acceleration wiki [S8] was blocked, and the codecs page [S1] as read has no decoder section.
- The flags are common in ffmpeg usage, but their behaviour, speed and AMD status on Windows were not checked here. Check what the local build supports with `ffmpeg -hide_banner -hwaccels`, then measure (section 6, item 3).

### 1c. GPU filters (Vulkan and OpenCL)

- OFFICIAL, partial [S2, table of contents as summarized]: the filters page lists a Vulkan video-filter group that includes overlay_vulkan (and others such as blend_vulkan, nlmeans_vulkan, v360_vulkan). It lists an OpenCL group that includes overlay_opencl and xfade_opencl. libplacebo appears under the general video filters.
- In that summary, scale_vulkan, xfade_vulkan and scale_opencl did not appear. The Vulkan and OpenCL body text was not read, so whether these filters exist in the current build is UNVERIFIED. Confirm locally with `ffmpeg -hide_banner -filters` and a grep for vulkan and opencl.
- SECONDARY [S22]: a 2023 ffmpeg-devel patch proposed removing scale_vulkan, saying it did not work for yuv420p at that time. Whether it was merged is UNVERIFIED.
- SECONDARY [S23]: three bug reports involve Vulkan filters, all on NVIDIA: #8512 (scale_vulkan failed when the Vulkan context came from derive_device; closed as invalid), #11143 (Vulkan filter chains break when NVDEC/NVENC is used; 2024), #11229 (libplacebo Vulkan initialisation failure; 2024). None concerns AMD on Windows.
- SECONDARY [S23, a ticket]: the usage pattern seen is hwupload, then the Vulkan filter, then hwdownload, with the device set by -init_hw_device vulkan and -filter_hw_device. Syntax not checked against the official docs.
- NOT FOUND: AMD-on-Windows Vulkan filter reliability or performance.
- NOT FOUND: whether libplacebo, overlay_vulkan or any Vulkan filter runs on the R9700 under Windows.

### 1d. GPU filtering versus CPU for 1080p to 1080x1920 portrait compositing

- NOT FOUND for this exact case (1920x1080 source, 1080x1920 output, overlay or crop/scale on the GPU).
- SECONDARY [S20]: a vendor comparison of subtitle burn-in says that when decode runs on the GPU but the overlay runs on the CPU, frames are copied to system memory and back. The extra copies add cost. Figures were not extracted.
- ANECDOTAL [S21]: a 2018 ffmpeg-user report says a CUDA decode with CPU-side scale and overlay loaded the CPU heavily and barely used the GPU.
- ANECDOTAL [S29]: a blog test on 4K to 1080p reported roughly 4.1x real-time on the software path and roughly 4.8x with CUDA decode. The encode was software mpeg4, so this does not measure AMF.
- Our inference (not sourced): GPU filtering helps when frames stay on the GPU from decode through encode. Each hwupload or hwdownload costs time. For a 1080p to portrait crop and overlay, the CPU path may be fast enough, and encode is the more likely bottleneck. This must be measured.

## 2. whisper.cpp with the Vulkan backend on AMD

- OFFICIAL [S9]: Vulkan is a documented backend. It is built with the CMake flag GGML_VULKAN set to 1. The README describes Vulkan as cross-vendor and says the graphics driver must support the Vulkan API. A Docker image (main-vulkan) exists for linux/amd64 only; it is not relevant to a native Windows build.
- OFFICIAL [S9]: The same README documents a HIP/ROCm path for AMD (build flag GGML_HIP=1 with AMDGPU_TARGETS set to the GPU architecture). Whether ROCm/HIP works on Windows for an RDNA4 card was not verified here (UNVERIFIED).
- SECONDARY [S10]: a Phoronix article reports whisper.cpp 1.8.3 giving up to about 12x over CPU-only mode on integrated AMD and Intel GPUs. The baseline model and audio were not given. This is an integrated-GPU figure, not a discrete RDNA4 figure.
- NOT FOUND: a whisper.cpp Vulkan speedup figure for a discrete RDNA4 card such as the R9700.
- SECONDARY [S11]: if the GPU backend fails to initialise, whisper.cpp can fall back to CPU without an obvious error. The advice is to check the log for the Vulkan device line and time both builds on the same input.
- ANECDOTAL [S12]: on Windows, a forum user reported that whisper.cpp picked the Dozen (D3D12-on-Vulkan) driver instead of the vendor driver. Device selection needs checking when more than one adapter is present (an integrated Radeon and the R9700 would both show up).
- ANECDOTAL [S11, S12]: ROCm hang reports on some Radeon APUs. These concern ROCm, not Vulkan, and are not confirmed for the R9700.
- Leads not read: https://github.com/DomoticX/whisper.cpp-windows-vulkan (a Windows Vulkan build guide).

## 3. llama.cpp server concurrency and llama-swap queueing

### 3a. llama.cpp server (OFFICIAL [S14], read via summary)

- `-np, --parallel N`: default -1 (auto). Described as the number of server slots.
- `-c, --ctx-size N`: default 0 (take the context size from the model). The README does not say how the context is divided among slots or parallel requests. The only related text is under `--kv-unified-per-slot`: when `-c` is omitted, the shared KV pool is sized as slot count times the per-slot limit.
- Our inference (UNVERIFIED): when `-c` is set, the context is probably one shared KV pool rather than N separate slices of size ctx/N. Confirm this from the server startup log (slots and context per slot) before sizing a model for parallel use.
- `--kv-unified` (also -kvu): default enabled when the slot count is automatic; one KV buffer shared across sequences.
- `-cb, --cont-batching`: default enabled. The features list names "parallel decoding with multi-user support".
- NOT FOUND: any throughput figure for several concurrent requests on one GPU. The README gives none.
- UNVERIFIED (general expectation, not from these sources): aggregate tokens per second usually rises with more concurrent requests until the GPU is saturated, while per-request latency rises. Measure it (section 6, item 7).
- Other documented flags found: `--threads-http N` (default -1); `-sps` slot prompt similarity (default 0.10).

### 3b. llama-swap (README [S15], example config [S16], read via summary)

- OFFICIAL [S15]: the README says that in its most basic configuration llama-swap handles one model at a time. The README does not say how concurrent requests to the same model are handled (NOT FOUND in the README).
- OFFICIAL [S16], per-model `concurrencyLimit`: caps the number of parallel requests to one model. Values above 0 replace an internal default described as 10. Requests above the limit receive HTTP 429. They are rejected, not queued.
- OFFICIAL [S16], top-level `globalConcurrencyLimit`: caps in-flight inference requests across all models. Default 0 (no limit). Excess requests are rejected with 429 rather than queued.
- OFFICIAL [S16], `ttl` per model: unload after N seconds. 0 means never unload; -1 uses the global value. The README also names `unloadTimeout`.
- OFFICIAL [S16], `groups` under the router settings, each with `exclusive` (default true) and `swap` (default true). `matrix` is an alternative swap engine; a request waits if the model chosen for eviction is still busy.
- OFFICIAL [S16], `scheduler.settings.fifo.priority`: orders queued requests. This is the only queueing setting found.
- OFFICIAL [S16], `healthCheckTimeout`: default 120 seconds, minimum 15 seconds. Also `unlisted`, `useModelName`, `cmdStop`.
- Implication (our reading): in front of llama-server, same-model requests pass through up to concurrencyLimit, and llama.cpp `--parallel` then decides real parallelism. Requests above the limit get 429, so the caller must retry or queue. The exact default and behaviour must be confirmed on the installed llama-swap version.
- NOT FOUND: the exact schema of the user's yt-clips config.yaml versus this example. Check it against the installed llama-swap version.

## 4. Several GPU workloads at once (LLM, AMF encode, Vulkan whisper)

- SECONDARY [S17]: a Vulkan tutorial on hardware and VRAM says a local model and another heavy GPU workload compete for VRAM. It warns that token generation can fall sharply when they share the GPU. The example figures in that tutorial are not verified here.
- SECONDARY [S17]: the same tutorial gives a VRAM budget formula: total VRAM minus desktop overhead, peak Vulkan usage, model size times quantisation, and KV cache, leaving a safety margin.
- SECONDARY [S17]: it notes that moving some layers to CPU frees VRAM at a cost in speed.
- ANECDOTAL [S18]: a llama.cpp Vulkan discussion reports that RADV_PERFTEST=nogttspill fixed several performance problems on RADV. This is Linux-driver-specific (RADV) and not verified for Windows or the AMD driver.
- ANECDOTAL [S19]: on an AMD APU with shared memory, a driver update roughly halved Vulkan speed with model data placed in system RAM. Shared-memory leaks reduce system RAM. Relevant if the integrated GPU is used; not a discrete-card finding.
- ANECDOTAL [S18, search summary]: a llama-cpp-python report says that loading llama.cpp at startup fragmented VRAM for later PyTorch allocations. Not Vulkan-specific.
- NOT FOUND: any measured contention data for AMF encode, Vulkan whisper and llama.cpp together on one GPU.
- NOT FOUND: AMD guidance on running AMF encode alongside LLM inference, or on per-process VRAM accounting on Windows.
- Our arithmetic (not sourced): the system AGENTS.md lists the Ornith-1.5-35B Q6_K file at 29.2 GB. On a 32 GB card that leaves roughly 2 to 3 GB for KV cache, a whisper model, encoder surfaces and the OS. The Q8_0_2 file (37.8 GB) cannot fit fully in 32 GB. Qwen3.8-27B Q6_K (22.9 GB) and Gemma 4 31B UD-Q4_K_XL (18.8 GB) leave more room. The model yt-clips serves (qwen4-35b-a3b) is not in that table, so its size is unknown here.

## 5. Headless Chrome and Playwright: transparent PNG, device scale factor, fonts

### 5a. Playwright (OFFICIAL [S24, S25], read via summary)

- page.screenshot `omitBackground`: default false. When true it hides the default white background, which allows transparency. It does not apply to JPEG. The docs as read do not say whether it applies to WebP.
- Transparent-PNG recipe (our inference from the option and standard CSS, not a quoted recipe): set html and body backgrounds to transparent, then call screenshot with omitBackground true and type png.
- `type`: png (default), jpeg or webp. The file format is inferred from the path extension.
- `scale`: "device" (default) gives one pixel per device pixel; "css" gives one pixel per CSS pixel.
- `fullPage` defaults to false. `clip` takes x, y, width, height. `animations` defaults to "allow"; "disabled" stops CSS animations. `caret` defaults to "hide". `mask` covers elements in pink by default; `maskColor` changes it. `style` (stylesheet applied during capture) was added in v1.41.
- Device scale factor: `deviceScaleFactor` is an option on both browser.newContext and browser.newPage, default 1 (OFFICIAL [S25]).
- Our inference for crisp text: render with deviceScaleFactor 2 and keep the default device scale, then downscale in ffmpeg or Pillow if the final overlay is 1080 wide. This is not from a source.
- NOT FOUND: a transparent-background option at context or browser level in the text read.
- NOT FOUND: a font-loading note in the screenshot section as read. The chunk read was 100k-200k characters, so other sections were not seen.

### 5b. Chrome command line (SECONDARY [S27], OFFICIAL headless CLI doc [S26] via search summary)

- SECONDARY [S27]: the Chromium code review that added --default-background-color says a value of 0 renders a transparent background. A 2017 headless-dev thread reports a transparent screenshot with --screenshot and --default-background-color=0.
- NOT FOUND: a source for the 00000000 (RRGGBBAA) form. Test it before relying on it.
- SECONDARY [S27]: page CSS that paints white overrides the flag.
- OFFICIAL [S26, search summary]: the headless CLI reference documents --screenshot and --window-size, and does not document a transparent-background flag.
- SECONDARY [search summary, developer.chrome.com headless page]: since Chrome 132, the old headless implementation ships separately as chrome-headless-shell, so flag behaviour can differ by binary.
- Recommendation (our reading of the secondary consensus): use Playwright with omitBackground rather than the CLI flag.

### 5c. Fonts with @font-face and a local .ttf

- SECONDARY [S28]: a common recipe is to await document.fonts.ready after the content is visible and before the screenshot. document.fonts.load() with the font shorthand and sample text forces a face to load. Check the face status is "loaded" rather than "pending" or "error".
- SECONDARY [S28, Cloudflare vendor doc]: one approach injects the @font-face rule with the font as a base64 data URI through addStyleTag.
- NOT FOUND: whether a file:// or relative-path .ttf in @font-face loads reliably in Playwright or headless Chromium on Windows.
- Our inference: embedding the font as a base64 data URI, or serving the page from a local http server, avoids the file:// question. Verify with document.fonts status before capture (section 6, item 11).

## Not found / unverified

- An AMF section in the official ffmpeg-codecs page as read (S1). The AMD wiki (S5) and ffmpeg help output cover AMF instead.
- -qp_i, -qp_p, -usage and -pix_fmt values on the user's ffmpeg build. Only search-summary values (S6) are available.
- Whether the R9700 encodes AV1 with av1_amf under the Windows driver. Only product listings (S3, S4) say so.
- -hwaccel d3d11va and dxva2 behaviour and speed on Windows with AMD. Wiki pages were blocked (S8).
- Whether scale_vulkan, xfade_vulkan and scale_opencl exist in the current ffmpeg build. The summary of S2 did not list them; the 2023 removal patch (S22) and the bug reports (S23) do not settle it.
- Whether libplacebo or any Vulkan filter runs on AMD under Windows.
- GPU versus CPU speed for 1080p to 1080x1920 compositing. No measurement found.
- whisper.cpp Vulkan speedup on a discrete RDNA4 card. Only an integrated-GPU figure (S10) found.
- Whisper device selection when an integrated and a discrete Radeon are both present on Windows (S12 suggests this is a real risk).
- llama.cpp: how -c is divided across slots when -np is greater than 1; the throughput gain from concurrency on this card.
- llama-swap: whether same-model requests queue or get 429 in the installed version (the example config says 429 for concurrencyLimit); the exact field names in the yt-clips config.yaml.
- Contention data for AMF encode, Vulkan whisper and llama.cpp together on one GPU. No AMD source found.
- Chrome's 00000000 colour argument; whether file:// fonts load in headless Chromium on Windows.
- Blocked: trac.ffmpeg.org AMF and HWAccelIntro wiki pages (S7, S8).
- Coverage gaps: S1 was read in three chunks; S2 only its first 100k characters; S24 only one chunk. Our claims on those pages are limited to what the chunks showed.

## Benchmarks we must run ourselves before trusting any of this

Run these on the actual machine, with the actual models and clips. Log the driver version and the ffmpeg, whisper.cpp and llama-swap versions alongside each result.

0. Device identity. List adapters (for example `Get-CimInstance Win32_VideoController` in PowerShell). Confirm which adapter each tool uses (ffmpeg device, whisper.cpp Vulkan device line, llama.cpp device line). Pin the R9700 explicitly where the tool allows it. Do not assume the iGPU or dGPU.
1. Encoder smoke test. `ffmpeg -hide_banner -h encoder=av1_amf`, the same for hevc_amf and h264_amf. Encode a 30 s 1080p clip to 1080x1920 with each. Record success or the init error, the `speed=` figure, and the output codec via ffprobe.
2. Encoder matrix. For h264_amf, hevc_amf and av1_amf: -quality speed, balanced and quality (AV1 also high_quality); -rc cqp, vbr_peak and cbr; the bitrate used by the pipeline. Compare with a CPU encoder (libx264 or the current default) at the same bitrate. Record fps, file size and a quality metric. First confirm libvmaf (or another metric filter) is available in the build.
3. Decode test. The same source files (H.264 and HEVC) with no hwaccel, -hwaccel d3d11va and -hwaccel dxva2. Record speed and CPU use.
4. Filter topology on a 60 s clip. (a) All-CPU scale, crop and overlay, then encode. (b) hwupload, then a Vulkan filter if the filter exists, then hwdownload, then encode. (c) A fully GPU chain if the filters allow it. Record fps and whether frames cross to system memory. Confirm each filter exists with `ffmpeg -hide_banner -filters` first.
5. Encode-only contention. Run the chosen encoder with and without a CPU-heavy job alongside it. Record the per-job fps drop.
6. Whisper. The same model and the same 10 minutes of stream audio on the CPU build and the Vulkan build. Record real-time factor, the Vulkan device line in the log, and the word-level difference between the two transcripts.
7. llama.cpp concurrency sweep. `llama-server` with -np 1, 2, 4 and 8 on the actual model and quantisation, driven by N simultaneous requests of fixed length. Record aggregate tokens per second, p50 and p95 latency, time to first token, the per-slot context shown in the log, and VRAM.
8. llama-swap behaviour. Same-model concurrent requests with concurrencyLimit set to 1 and then unset. Confirm whether the excess requests get 429 or wait. Then a model swap under concurrent requests for two different models.
9. Contention matrix. LLM decode alone, encode alone, whisper alone, each pair, and all three together. Record each job's throughput, VRAM use (from AMD's driver metrics or a monitoring tool), and any sign of system-memory spill.
10. VRAM headroom. Load the real model with the target context, then add the whisper model and an encode session. Check the margin against the formula in section 4, and confirm that nothing spills to system memory.
11. Screenshot checks. Render the overlay HTML at deviceScaleFactor 1 and 2. Confirm the PNG has an alpha channel and that the corner pixels have alpha 0 (Pillow or ffprobe pix_fmt). Confirm the font is used by reading document.fonts status before capture. Zoom in to check text sharpness.
12. End-to-end timing. Time each pipeline stage (cut, transcribe, LLM, compose, encode) before and after each GPU change, on the same source. Keep the CPU path reachable by a config flag so the comparison is possible. Run the repo's mandatory tests (pytest and dry_run) before any commit.
