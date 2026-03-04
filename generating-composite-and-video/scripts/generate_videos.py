#!/usr/bin/env python3
"""
Generate composite images and video clips for each shot — fully parallelized.

Both phases use the same kie.ai Jobs API (taskId-based polling), so ALL shots
run concurrently in both phases:

  Phase 1 — ALL composite images IN PARALLEL (flux-2/pro-image-to-image)
    • Submits all shots simultaneously → each gets a unique taskId
    • Polls all tasks concurrently → total time ≈ slowest single composite
    • Downloads composites to ./composites/{shot_id}.png

  Phase 2 — ALL video clips IN PARALLEL (sora-2-image-to-video)
    • Submits all shots simultaneously → each gets a unique taskId
    • Polls all tasks concurrently → total time ≈ slowest single video
    • Downloads clips to ./clips/{shot_id}.mp4

NSFW false-positive handling:
  Both phases detect NSFW/content-policy rejections and auto-retry up to
  MAX_NSFW_RETRIES times with progressively safer prompt sanitization:
    Level 1 — add family-friendly prefix/suffix
    Level 2 — also replace common trigger words with safe alternatives
    Level 3 — ultra-minimal prompt (location + characters only)

Config — create a .env file in your project directory:
  KIE_API_TOKEN=your_kie_api_key_here
  IMGBB_API_KEY=your_imgbb_api_key_here

  On first run the script auto-creates a .env template if one is not found.

Usage:
  cd /path/to/your/project
  python ~/.claude/skills/generating-composite-and-video/scripts/generate_videos.py

Requirements:
  pip install requests
  characters.json and backgrounds.json must have image_url fields
  (populated by generate_images.py from Step 3 of the pipeline).
"""

import os
import re
import json
import time
import threading
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import requests


# ── Config loading (.env) ─────────────────────────────────────────────────────

_ENV_TEMPLATE = """\
# Story-to-Animation — API Keys
# Get your kie.ai key from: https://kie.ai -> Dashboard -> API Keys
# Get your imgbb key from:  https://api.imgbb.com (free account)

KIE_API_TOKEN=your_kie_api_key_here
IMGBB_API_KEY=your_imgbb_api_key_here
"""

def load_env() -> None:
    """Load .env from the project directory into os.environ.
    Auto-creates a template .env and exits cleanly if none is found.
    Real environment variables always take precedence.
    """
    env_path = Path(".env")
    if not env_path.exists():
        env_path.write_text(_ENV_TEMPLATE, encoding="utf-8")
        print("\n  .env file created in your project directory.")
        print("  -> Open .env, fill in your API keys, then re-run this script.\n")
        raise SystemExit(0)

    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key, val = key.strip(), val.strip()
        if key and key not in os.environ:
            os.environ[key] = val

    print("  Loaded API keys from .env")

def get_key(name: str) -> str:
    """Return a required key from os.environ (populated by load_env)."""
    val = os.environ.get(name, "").strip()
    placeholder = f"your_{name.lower()}_here"
    if not val or val == placeholder:
        print(f"\nERROR: '{name}' is not set in .env")
        print(f"  Open .env in your project directory and set:  {name}=your_actual_key")
        raise SystemExit(1)
    return val

load_env()
KIE_API_TOKEN = get_key("KIE_API_TOKEN")


# ── API endpoints (both phases use the same kie.ai Jobs API) ──────────────────

JOBS_CREATE_URL = "https://api.kie.ai/api/v1/jobs/createTask"
JOBS_STATUS_URL = "https://api.kie.ai/api/v1/jobs/recordInfo"

POST_HEADERS = {
    "Content-Type": "application/json",
    "Authorization": f"Bearer {KIE_API_TOKEN}",
}
GET_HEADERS = {"Authorization": f"Bearer {KIE_API_TOKEN}"}


# ── Tunable settings ──────────────────────────────────────────────────────────

COMPOSITE_MAX_WORKERS = 5    # parallel composite jobs (Phase 1)
VIDEO_MAX_WORKERS     = 5    # parallel video jobs (Phase 2)

POLL_INTERVAL         = 5    # seconds between polls
MAX_POLLS             = 120  # max wait: 120 × 5s = 10 minutes per task
MAX_NSFW_RETRIES      = 3    # max re-attempts when NSFW false-positive detected

# sora-2-image-to-video settings
VIDEO_ASPECT_RATIO     = "landscape"  # "landscape", "portrait", or "square"
VIDEO_N_FRAMES         = "10"         # number of frames (controls clip length)
VIDEO_REMOVE_WATERMARK = True         # remove kie.ai watermark from output


# ── NSFW false-positive prevention ───────────────────────────────────────────
# Words commonly triggering NSFW filters in cartoon/animation contexts.
# Maps trigger_word → safe_replacement (all lowercase keys).

_ACTION_REPLACEMENTS = {
    # combat / violence
    "fight":       "play",
    "fighting":    "playing",
    "attack":      "approach",
    "attacking":   "approaching",
    "battle":      "adventure",
    "battling":    "adventuring",
    "kick":        "leap toward",
    "kicking":     "leaping toward",
    "punch":       "reach toward",
    "punching":    "reaching toward",
    "hit":         "touch",
    "hitting":     "touching",
    "strike":      "reach",
    "striking":    "reaching",
    "smash":       "tap",
    "smashing":    "tapping",
    "crush":       "press",
    "crushing":    "pressing",
    "destroy":     "change",
    "destroying":  "changing",
    "destroyed":   "changed",
    "explode":     "burst open",
    "exploding":   "bursting open",
    "explosion":   "burst of light",
    "kill":        "stop",
    "killing":     "stopping",
    "killed":      "stopped",
    "die":         "rest",
    "dying":       "resting",
    "dead":        "still",
    "wound":       "touch",
    "wounded":     "touched",
    "stab":        "point toward",
    "stabbing":    "pointing toward",
    "bite":        "nuzzle",
    "biting":      "nuzzling",
    "claw":        "reach with paw",
    "clawing":     "reaching with paw",
    "shoot":       "point",
    "shooting":    "pointing",
    "shot":        "aimed",
    "throw":       "toss gently",
    "throwing":    "tossing gently",
    "crash":       "land",
    "crashing":    "landing",
    "crashed":     "landed",
    "grab":        "hold",
    "grabbing":    "holding",
    "shatter":     "scatter",
    "shattering":  "scattering",
    "shattered":   "scattered",
    "rip":         "open",
    "ripping":     "opening",
    "ripped":      "opened",
    "torn":        "open",
    "tear":        "open",
    "tearing":     "opening",
    # weapons
    "weapon":      "tool",
    "weapons":     "tools",
    "sword":       "wand",
    "swords":      "wands",
    "gun":         "magic wand",
    "guns":        "magic wands",
    "knife":       "stick",
    "knives":      "sticks",
    "blade":       "edge",
    "blades":      "edges",
    "arrow":       "beam",
    "arrows":      "beams",
    "bomb":        "glowing orb",
    "bombs":       "glowing orbs",
    # dark / scary themes
    "blood":       "sparkle",
    "bloody":      "glowing",
    "gore":        "color",
    "dark":        "mysterious",
    "darkness":    "mystery",
    "evil":        "mischievous",
    "villain":     "antagonist",
    "enemy":       "rival",
    "enemies":     "rivals",
    "threat":      "challenge",
    "threatening": "challenging",
    "danger":      "adventure",
    "dangerous":   "exciting",
    "scary":       "exciting",
    "horrifying":  "surprising",
    "horror":      "surprise",
    "terror":      "excitement",
    "terrifying":  "exciting",
    "scream":      "cheer",
    "screaming":   "cheering",
    "screamed":    "cheered",
    "pain":        "challenge",
    "painful":     "challenging",
    "suffer":      "struggle",
    "suffering":   "struggling",
    "hurt":        "challenge",
    "hurting":     "challenging",
    "corpse":      "figure",
    "body":        "character",
    "bleed":       "glow",
    "bleeding":    "glowing",
    # business / marketing words that can falsely trigger NSFW filters
    "negative":    "critical",
    "damage":      "affect",
    "damaged":     "affected",
    "damages":     "affects",
    "damaging":    "affecting",
    "unhappy":     "unsatisfied",
    "invisible":   "overlooked",
    "low":         "modest",
    "poor":        "modest",
    "bad":         "modest",
    "worst":       "least-preferred",
    "lose":        "miss out",
    "losing":      "missing out",
    "lost":        "missed",
    "competition": "marketplace",
    "competitors": "other businesses",
    "ranked":      "listed",
    "ranking":     "listing",
    "ranked low":  "listed lower",
}

# Error message keywords that indicate an NSFW content rejection
_NSFW_ERROR_KEYWORDS = {
    "nsfw", "content policy", "safety", "inappropriate",
    "violates", "policy", "content filter", "flagged",
    "offensive", "harmful", "adult content",
}

# Prefix/suffix appended to all prompts to signal family-friendly intent
_SAFE_PREFIX = (
    "Children's Pixar-style 3D animated movie scene, "
    "family-friendly, G-rated, safe for all ages, wholesome cartoon: "
)
_SAFE_SUFFIX = (
    " Bright, colorful, cheerful animation. No violence, no dark themes. "
    "Suitable for children."
)

# Regex pattern built once at import time from the replacements dict
_NSFW_PATTERN = re.compile(
    r'\b(' + '|'.join(re.escape(k) for k in _ACTION_REPLACEMENTS) + r')\b',
    flags=re.IGNORECASE,
)


def sanitize_prompt(text: str, level: int = 1) -> str:
    """Return a family-friendly version of *text* at the requested sanitization level.

    level 1 — add safe prefix/suffix only (minimal change, preserves detail)
    level 2 — also replace trigger words via _ACTION_REPLACEMENTS
    level 3 — ultra-minimal: prefix + first 12 words of text + suffix
    """
    if level >= 2:
        def _replace(m):
            key = m.group(0).lower()
            replacement = _ACTION_REPLACEMENTS.get(key, m.group(0))
            # Preserve original capitalisation of first letter
            if m.group(0)[0].isupper():
                return replacement.capitalize()
            return replacement
        text = _NSFW_PATTERN.sub(_replace, text)

    if level >= 3:
        text = " ".join(text.split()[:12])

    return _SAFE_PREFIX + text + _SAFE_SUFFIX


def is_nsfw_error(error_msg: str) -> bool:
    """Return True if the error string indicates an NSFW content rejection."""
    lower = (error_msg or "").lower()
    return any(kw in lower for kw in _NSFW_ERROR_KEYWORDS)


# ── Thread-safe print ─────────────────────────────────────────────────────────

_print_lock = threading.Lock()

def tprint(*args, **kwargs):
    with _print_lock:
        print(*args, **kwargs)

def fmt_elapsed(start: float) -> str:
    s = int(time.time() - start)
    return f"{s // 60}m{s % 60:02d}s" if s >= 60 else f"{s}s"


# ── Shared Jobs API helpers ───────────────────────────────────────────────────

def submit_job(model: str, input_payload: dict) -> tuple:
    """Submit any kie.ai job. Returns (task_id, None) or (None, error_str)."""
    payload = {"model": model, "input": input_payload}
    try:
        resp   = requests.post(JOBS_CREATE_URL, headers=POST_HEADERS, json=payload, timeout=30)
        result = resp.json()
        if result.get("code") != 200:
            return None, result.get("msg", "Unknown API error")
        return result["data"]["taskId"], None
    except Exception as e:
        return None, str(e)


def poll_job(task_id: str, label: str) -> tuple:
    """Poll a Jobs API task by taskId until done. Returns (result_url, None) or (None, error_str).

    Used for Phase 1 composite images (flux-2/pro-image-to-image).
    """
    params = {"taskId": task_id}
    for attempt in range(1, MAX_POLLS + 1):
        time.sleep(POLL_INTERVAL)
        try:
            resp  = requests.get(JOBS_STATUS_URL, headers=GET_HEADERS, params=params, timeout=30)
            data  = resp.json().get("data") or {}
            state = data.get("state", "").lower()

            if state == "success":
                result = data.get("resultJson", {})
                if isinstance(result, str):
                    result = json.loads(result)
                urls = result.get("resultUrls", [])
                if urls:
                    return urls[0], None
                return None, "state=success but no resultUrls in response"

            elif state == "fail":
                return None, data.get("failMsg", "Job failed (no reason given)")

            else:
                # Log progress every 30 seconds
                elapsed_s = attempt * POLL_INTERVAL
                if elapsed_s % 30 == 0:
                    tprint(f"    [{label}] {state or 'waiting'} — {elapsed_s}s elapsed...")

        except Exception as e:
            tprint(f"    [{label}] poll error: {e}")

    timeout_s = MAX_POLLS * POLL_INTERVAL
    return None, f"Timed out after {timeout_s // 60}m{timeout_s % 60:02d}s"


def download_file(url: str, output_path: Path) -> bool:
    try:
        resp = requests.get(url, timeout=120)
        output_path.write_bytes(resp.content)
        return output_path.stat().st_size > 0
    except Exception as e:
        tprint(f"    Download failed: {e}")
        return False


# ── Phase 1 worker: composite image ──────────────────────────────────────────

def run_composite(shot: dict, bg_map: dict, char_map: dict,
                  composite_path: Path) -> tuple:
    """Generate one composite image with NSFW auto-retry.
    Returns (shot_id, url, None) or (shot_id, None, error).
    """
    sid = shot["shot_id"]
    t0  = time.time()

    # Build input_urls: background first, then characters
    bg         = bg_map.get(shot.get("background", ""), {})
    input_urls = []
    if bg.get("image_url"):
        input_urls.append(bg["image_url"])
    for cid in shot.get("characters", []):
        c = char_map.get(cid, {})
        if c.get("image_url"):
            input_urls.append(c["image_url"])

    if not input_urls:
        return sid, None, "No image_urls found for this shot"

    base_action = shot.get("action", "characters in location")

    for attempt in range(1, MAX_NSFW_RETRIES + 1):
        prompt = sanitize_prompt(base_action, level=attempt)

        if attempt > 1:
            tprint(f"  [{sid}] composite retry {attempt}/{MAX_NSFW_RETRIES} "
                   f"(sanitization level {attempt})...")

        task_id, err = submit_job("flux-2/pro-image-to-image", {
            "input_urls":   input_urls,
            "prompt":       prompt,
            "aspect_ratio": "16:9",
            "resolution":   "1K",
        })

        if not task_id:
            if is_nsfw_error(err) and attempt < MAX_NSFW_RETRIES:
                tprint(f"  [{sid}] composite NSFW flag on submit — will retry with safer prompt")
                continue
            return sid, None, f"Submit failed: {err}"

        tprint(f"  [{sid}] composite submitted (attempt {attempt}) → taskId: {task_id[:16]}...")

        url, err = poll_job(task_id, f"{sid}/composite")

        if url:
            download_file(url, composite_path)
            tprint(f"  [{sid}] composite done ({fmt_elapsed(t0)}) → composites/{sid}.png")
            return sid, url, None

        if is_nsfw_error(err) and attempt < MAX_NSFW_RETRIES:
            tprint(f"  [{sid}] composite NSFW flag on poll — will retry with safer prompt")
            continue

        # Non-NSFW failure — don't retry
        return sid, None, err

    return sid, None, f"NSFW filter blocked after {MAX_NSFW_RETRIES} attempts"


# ── Phase 2 worker: sora-2-image-to-video (parallel — taskId-based) ───────────

def run_video(shot: dict, composite_url: str, clip_path: Path) -> tuple:
    """Generate one Sora 2 video clip with NSFW auto-retry.
    Returns (shot_id, True, None) or (shot_id, False, error).
    """
    sid = shot["shot_id"]
    t0  = time.time()

    base_prompt = shot.get("veo_prompt", shot.get("action", ""))

    for attempt in range(1, MAX_NSFW_RETRIES + 1):
        prompt = sanitize_prompt(base_prompt, level=attempt)

        if attempt > 1:
            tprint(f"  [{sid}] video retry {attempt}/{MAX_NSFW_RETRIES} "
                   f"(sanitization level {attempt})...")

        task_id, err = submit_job("sora-2-image-to-video", {
            "prompt":           prompt,
            "image_urls":       [composite_url],
            "aspect_ratio":     VIDEO_ASPECT_RATIO,
            "n_frames":         VIDEO_N_FRAMES,
            "remove_watermark": VIDEO_REMOVE_WATERMARK,
            "upload_method":    "s3",
        })

        if not task_id:
            if is_nsfw_error(err) and attempt < MAX_NSFW_RETRIES:
                tprint(f"  [{sid}] video NSFW flag on submit — will retry with safer prompt")
                continue
            return sid, False, f"Submit failed: {err}"

        tprint(f"  [{sid}] video submitted (attempt {attempt})   → taskId: {task_id[:16]}...")

        url, err = poll_job(task_id, f"{sid}/video")

        if url:
            if download_file(url, clip_path):
                tprint(f"  [{sid}] video done ({fmt_elapsed(t0)}) → clips/{sid}.mp4")
                return sid, True, None
            return sid, False, "Download failed"

        if is_nsfw_error(err) and attempt < MAX_NSFW_RETRIES:
            tprint(f"  [{sid}] video NSFW flag on poll — will retry with safer prompt")
            continue

        # Non-NSFW failure — don't retry
        return sid, False, err

    return sid, False, f"NSFW filter blocked after {MAX_NSFW_RETRIES} attempts"


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Generate composite images and video clips.")
    parser.add_argument(
        "--shot", metavar="SHOT_ID",
        help="Process a single shot only (e.g. --shot shot_001). "
             "Claude uses this for per-shot approval workflow. "
             "Omit to process all pending shots at once.",
    )
    args = parser.parse_args()

    run_start = time.time()
    print("\n=== Story-to-Animation: Step 5 — Composite + Video Generation ===\n")

    # ── Load data ─────────────────────────────────────────────────────────────
    for fname in ["shots.json", "characters.json", "backgrounds.json"]:
        if not Path(fname).exists():
            print(f"ERROR: {fname} not found in current directory")
            raise SystemExit(1)

    shots_data = json.loads(Path("shots.json").read_text(encoding="utf-8"))
    chars_data = json.loads(Path("characters.json").read_text(encoding="utf-8"))
    bgs_data   = json.loads(Path("backgrounds.json").read_text(encoding="utf-8"))

    char_map = {c["character_id"]: c for c in chars_data["characters"]}
    bg_map   = {b["bg_id"]:        b for b in bgs_data["backgrounds"]}

    # Verify image_url fields (set by generate_images.py, Step 3)
    missing = []
    for c in chars_data["characters"]:
        if not c.get("image_url"):
            missing.append(f"  characters/{c['character_id']} — missing image_url")
    for b in bgs_data["backgrounds"]:
        if not b.get("image_url"):
            missing.append(f"  backgrounds/{b['bg_id']} — missing image_url")
    if missing:
        print("ERROR: image_url fields missing. Run generate_images.py (Step 3) first.")
        for m in missing:
            print(m)
        raise SystemExit(1)

    all_shots = shots_data.get("shots", [])

    # ── Build pending list ─────────────────────────────────────────────────────
    if args.shot:
        # Single-shot mode — Claude calls this once per shot for approval workflow
        target = next((s for s in all_shots if s["shot_id"] == args.shot), None)
        if not target:
            print(f"ERROR: shot_id '{args.shot}' not found in shots.json")
            raise SystemExit(1)
        clip_path = Path("clips") / f"{args.shot}.mp4"
        if clip_path.exists():
            print(f"[{args.shot}] clip already exists — nothing to do.")
            return
        pending = [target]
        skipped = []
        print(f"  Mode    : single-shot  ({args.shot})")
    else:
        # Bulk mode — process all pending shots without pausing
        pending = [s for s in all_shots if not (Path("clips") / f"{s['shot_id']}.mp4").exists()]
        skipped = [s["shot_id"] for s in all_shots if s not in pending]
        print(f"  Mode    : bulk  ({len(pending)} pending, {len(skipped)} already done)")

    print(f"  Video   : sora-2-image-to-video  (n_frames: {VIDEO_N_FRAMES}, aspect: {VIDEO_ASPECT_RATIO})")
    print(f"  NSFW    : auto-retry up to {MAX_NSFW_RETRIES}x with progressively safer prompts\n")

    if skipped:
        print(f"Skipping {len(skipped)} shot(s) with existing clips: {', '.join(skipped)}")
    if not pending:
        print("All clips already exist. Nothing to do.")
        return

    Path("composites").mkdir(exist_ok=True)
    Path("clips").mkdir(exist_ok=True)

    results        = {"success": [], "failed": [], "skipped": skipped}
    composite_urls = {}   # shot_id → composite_url (filled in Phase 1)

    # ── Phase 1: Composites ────────────────────────────────────────────────────
    p1_start = time.time()

    if args.shot:
        # Single shot — run directly, no thread pool needed
        print(f"Phase 1 — Composite: generating {args.shot}...\n")
        sid, url, err = run_composite(
            pending[0], bg_map, char_map,
            Path("composites") / f"{args.shot}.png",
        )
        if url:
            composite_urls[sid] = url
        else:
            print(f"  [{sid}] composite FAILED: {err}")
            results["failed"].append(sid)
    else:
        # Bulk — all composites in parallel
        print(f"Phase 1 — Composites: submitting {len(pending)} jobs in parallel...\n")
        with ThreadPoolExecutor(max_workers=COMPOSITE_MAX_WORKERS) as ex:
            futures = {
                ex.submit(
                    run_composite,
                    shot, bg_map, char_map,
                    Path("composites") / f"{shot['shot_id']}.png"
                ): shot["shot_id"]
                for shot in pending
            }
            for future in as_completed(futures):
                sid, url, err = future.result()
                if url:
                    composite_urls[sid] = url
                else:
                    tprint(f"  [{sid}] composite FAILED: {err}")
                    results["failed"].append(sid)

    print(f"\nPhase 1 done in {fmt_elapsed(p1_start)}: "
          f"{len(composite_urls)}/{len(pending)} composites ready.\n")

    # ── Phase 2: All videos in parallel ───────────────────────────────────────
    # Only shots whose composite succeeded
    video_shots = [s for s in pending if s["shot_id"] in composite_urls]

    if not video_shots:
        print("No composites succeeded — cannot generate any videos.")
    else:
        p2_start = time.time()

        if args.shot:
            # Single shot — run directly
            print(f"Phase 2 — Video: generating {args.shot}...\n")
            sid, ok, err = run_video(
                video_shots[0],
                composite_urls[video_shots[0]["shot_id"]],
                Path("clips") / f"{video_shots[0]['shot_id']}.mp4",
            )
            if ok:
                results["success"].append(sid)
            else:
                print(f"  [{sid}] video FAILED: {err}")
                results["failed"].append(sid)
        else:
            # Bulk — all videos in parallel
            print(f"Phase 2 — Videos: submitting {len(video_shots)} jobs in parallel "
                  f"(sora-2-image-to-video)...\n")
            with ThreadPoolExecutor(max_workers=VIDEO_MAX_WORKERS) as ex:
                futures = {
                    ex.submit(
                        run_video,
                        shot,
                        composite_urls[shot["shot_id"]],
                        Path("clips") / f"{shot['shot_id']}.mp4"
                    ): shot["shot_id"]
                    for shot in video_shots
                }
                for future in as_completed(futures):
                    sid, ok, err = future.result()
                    if ok:
                        results["success"].append(sid)
                    else:
                        tprint(f"  [{sid}] video FAILED: {err}")
                        results["failed"].append(sid)

        print(f"\nPhase 2 done in {fmt_elapsed(p2_start)}: "
              f"{len(results['success'])}/{len(video_shots)} videos ready.")

    # ── Summary ───────────────────────────────────────────────────────────────
    total_run_time = fmt_elapsed(run_start)

    print(f"\n{'='*55}")
    print(f"  Total run time : {total_run_time}")
    print(f"  Generated      : {len(results['success'])} clips")
    print(f"  Skipped        : {len(results['skipped'])} (clips already existed)")
    print(f"  Failed         : {len(results['failed'])}")
    print(f"{'='*55}")
    print(f"  Composites → ./composites/")
    print(f"  Clips      → ./clips/")

    if results["failed"]:
        print("\nFailed shots (delete composite + clip file then re-run):")
        for sid in results["failed"]:
            print(f"  - {sid}")
        raise SystemExit(1)
    else:
        print("\nAll done! The Story-to-Animation pipeline is complete.")


if __name__ == "__main__":
    main()
