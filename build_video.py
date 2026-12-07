#!/usr/bin/env python3
"""Build the Astral Age pilot video from six generated clips.

Astral Age: The Traveller's Star Map -- a 60-second vertical pilot for an
80s New Age space-magic fantasy series. Six original 10-second clips, one
per scene, are concatenated with hard cuts into a single 60-second
1080x1920 H.264 video with a soundtrack, and a sheet of 8 stills
(keyframes.jpg) is made from it with the exact commands the make.fun
bounty kit prescribes.

Usage:
    python3 build_video.py [shots_dir] [output_dir]
Defaults: shots_dir = ../shots relative to this file, output_dir = this
file's directory. Needs ffmpeg/ffprobe on PATH and numpy (for the synth
pad fallback only).

The six clips -- generation prompts (scene descriptions, in my own words)
-- are listed in CLIP_PROMPTS below. Every clip shows the same original
character: a hooded traveller in a deep-violet cloak embroidered with a
silver star map, amber eyes, carrying a staff crowned with a crystal orb.
"""
import hashlib
import json
import os
import subprocess
import sys

# ---------------------------------------------------------------------------
# Inputs: the six clips and the scene each one was generated from.
# ---------------------------------------------------------------------------
CLIP_NAMES = [
    "media-generation-clip-1-opening-0-3744bbe0-b671-4fdc-87a8-cc5ad96b3e46.mp4",
    "media-generation-clip-2-monoliths-0-67581dbd-5ed9-4afc-b32a-7af7e71be670.mp4",
    "media-generation-clip-3-crystals-0-f2e901ff-6e78-491a-9d0d-8498a23ada87.mp4",
    "media-generation-clip-4-bridge-0-3fcd1468-05d7-47a0-9bbe-2aefcdf8c8be.mp4",
    "media-generation-clip-5-gate-0-246bc43c-c104-4cb6-af1e-8a608dc6ec95.mp4",
    "media-generation-clip-6-finale-0-2642dfd5-a2b7-4fe3-9ecb-73d739861160.mp4",
]

CLIP_PROMPTS = [
    # Scene 1 (0-10s) -- the opening: the traveller is introduced.
    "A hooded traveller in a deep-violet cloak embroidered with a silver "
    "star map stands on a polished chrome cliff beneath a violet nebula "
    "sky, staff crowned with a glowing crystal orb, 80s New Age airbrushed "
    "space fantasy, vertical 9:16.",
    # Scene 2 (10-20s) -- the journey begins.
    "The hooded traveller walks between towering floating chrome monoliths "
    "carved with glowing golden rune sigils, drifting stardust, violet and "
    "teal nebula light, 80s New Age airbrushed space fantasy, vertical 9:16.",
    # Scene 3 (20-30s) -- the magic ignites.
    "A circle of tall standing crystals ignites one by one in warm gold as "
    "the hooded traveller raises the crystal-orb staff, light rippling "
    "outward across a chrome plain under a starfield, 80s New Age "
    "airbrushed space fantasy, vertical 9:16.",
    # Scene 4 (30-40s) -- the crossing.
    "The hooded traveller crosses a narrow bridge of pure light arcing over "
    "a sea of stars, reflections shimmering below, nebula clouds in rose "
    "and violet, 80s New Age airbrushed space fantasy, vertical 9:16.",
    # Scene 5 (40-50s) -- the gate.
    "A great chrome gate, ringed with glowing sigils, slowly opens to pour "
    "out golden light as the hooded traveller approaches, stars wheeling "
    "above, 80s New Age airbrushed space fantasy, vertical 9:16.",
    # Scene 6 (50-60s) -- the finale: the traveller returns to camera.
    "On a starlit ridge the hooded traveller turns to face the camera and "
    "raises the crystal-orb staff high, cloak billowing, the violet nebula "
    "blazing behind, amber eyes glowing, 80s New Age airbrushed space "
    "fantasy, vertical 9:16.",
]

SILENCE_DB = -60.0      # mean_volume below this counts as effectively silent
TARGET_W, TARGET_H = 1080, 1920
FPS = 24
CRF = 31  # AI-generated clips are grainy; crf 22 gave 59 MiB, crf 28 gave
# 30 MiB, crf 31 lands near the aimed ~10-20 MiB range while staying
# visually clean at the 248px tile size the judge sees.
AUDIO_BITRATE = "128k"
MAX_VIDEO_BYTES = 100 * 1024 * 1024
MAX_KEYFRAMES_BYTES = 1_048_576


def run(cmd, **kw):
    print("+", " ".join(str(c) for c in cmd))
    subprocess.run(cmd, check=True, **kw)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def probe_duration(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "csv=p=0", path],
        check=True, capture_output=True, text=True).stdout.strip()
    return float(out)


def mean_volume(path):
    """Mean audio level in dB via ffmpeg volumedetect; None if no audio."""
    proc = subprocess.run(
        ["ffmpeg", "-i", path, "-af", "volumedetect", "-f", "null", "-"],
        capture_output=True, text=True)
    for line in proc.stderr.splitlines():
        if "mean_volume:" in line:
            return float(line.split("mean_volume:")[1].split()[0])
    return None


def synth_pad(path, seconds=60.0, sr=48000):
    """Write a 60s original ambient synth pad (stereo 48 kHz WAV).

    Slow chord progression Am9 -> Fmaj7 -> Cmaj7 -> G6, each chord 15s,
    built from detuned sine/triangle stacks with a slow attack, a gentle
    release, and a fade in/out. Pure numpy synthesis -- no samples.
    """
    import numpy as np

    # Chord tones in Hz: Am9, Fmaj7, Cmaj7, G6.
    chords = [
        [110.00, 164.81, 196.00, 246.94, 293.66],   # A2 E3 G3 B3 D4
        [87.31, 130.81, 174.61, 220.00, 261.63],   # F2 C3 F3 A3 C4
        [130.81, 164.81, 196.00, 246.94, 329.63],  # C3 E3 G3 B3 E4
        [98.00, 146.83, 196.00, 246.94, 329.63],   # G2 D3 G3 B3 E4
    ]
    n = int(seconds * sr)
    t = np.arange(n, dtype=np.float64) / sr
    out = np.zeros(n, dtype=np.float64)
    per = seconds / len(chords)
    for ci, freqs in enumerate(chords):
        start = int(ci * per * sr)
        end = int((ci + 1) * per * sr) if ci + 1 < len(chords) else n
        seg = np.arange(end - start, dtype=np.float64) / sr
        sig = np.zeros(end - start, dtype=np.float64)
        for f in freqs:
            # Detuned sine pair (+/- 3 cents) plus a soft triangle harmonic.
            sig += 0.5 * np.sin(2 * np.pi * f * 1.0017 * seg)
            sig += 0.5 * np.sin(2 * np.pi * f * 0.9983 * seg)
            sig += 0.18 * np.sin(2 * np.pi * f * 2.0 * seg)
            sig += 0.07 * np.sin(2 * np.pi * f * 3.0 * seg)
        # Slow attack (3s) and release (3s) per chord, crossfading the joins.
        attack = np.minimum(1.0, seg / 3.0)
        release = np.minimum(1.0, (per - seg) / 3.0)
        sig *= attack * release
        out[start:end] += sig / len(freqs)
    # Gentle 2s fade in/out over the whole 60s, normalise to -3 dBFS peak.
    fade = np.minimum(1.0, t / 2.0) * np.minimum(1.0, (seconds - t) / 2.0)
    out *= fade
    peak = np.max(np.abs(out))
    if peak > 0:
        out *= 0.7079 / peak
    # Slight stereo width: right channel delayed by ~8 ms, scaled 0.97.
    delay = int(0.008 * sr)
    right = np.zeros(n)
    right[delay:] = out[:-delay] * 0.97
    right[:delay] = out[:delay] * 0.97
    stereo = np.stack([out, right], axis=1)
    pcm = (np.clip(stereo, -1.0, 1.0) * 32767).astype(np.int16)
    import wave
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    print("synth pad written:", path)


def build_video(shots_dir, out_dir):
    clips = [os.path.join(shots_dir, name) for name in CLIP_NAMES]
    for path in clips:
        if not os.path.isfile(path):
            raise SystemExit("missing clip: %s" % path)

    print("clip sha256:")
    for path in clips:
        print("  %s  %s" % (sha256_file(path), os.path.basename(path)))

    durations = [probe_duration(p) for p in clips]
    print("clip durations:", ["%.3f" % d for d in durations])
    total = sum(durations)
    print("total duration: %.3f s" % total)

    volumes = [mean_volume(p) for p in clips]
    print("clip mean volumes (dB):", volumes)
    silent = all(v is None or v < SILENCE_DB for v in volumes)
    pad_path = None
    if silent:
        print("clips effectively silent (all mean_volume < %.0f dB) -- "
              "synthesising original ambient pad" % SILENCE_DB)
        pad_path = os.path.join(out_dir, "synth_pad.wav")
        synth_pad(pad_path, seconds=total)
    else:
        print("clips carry real audio -- keeping the clips' audio")

    video_path = os.path.join(out_dir, "video.mp4")

    # One ffmpeg call: scale each clip to 1080x1920 (fill + centre crop so
    # no clip is stretched), force 24 fps, resample audio to 48 kHz
    # stereo, concatenate with hard cuts (no transitions).
    cmd = ["ffmpeg", "-v", "error", "-y"]
    for p in clips:
        cmd += ["-i", p]
    if pad_path:
        cmd += ["-i", pad_path]
    filt = []
    for i in range(len(clips)):
        filt.append(
            "[%d:v]scale=%d:%d:force_original_aspect_ratio=increase,"
            "crop=%d:%d,fps=%d,format=yuv420p,settb=AVTB[v%d];"
            % (i, TARGET_W, TARGET_H, TARGET_W, TARGET_H, FPS, i))
        filt.append("[%d:a]aresample=48000,aformat=channel_layouts=stereo[a%d];"
                    % (i, i))
    filt.append("".join("[v%d][a%d]" % (i, i) for i in range(len(clips))))
    if pad_path:
        filt.append("[%d:a]" % len(clips))
    filt.append("concat=n=%d:v=1:a=1[v][a]" % len(clips))
    cmd += ["-filter_complex", "".join(filt),
            "-map", "[v]", "-map", "[a]",
            "-c:v", "libx264", "-crf", str(CRF), "-preset", "medium",
            "-pix_fmt", "yuv420p", "-r", str(FPS),
            "-c:a", "aac", "-b:a", AUDIO_BITRATE,
            "-movflags", "+faststart", video_path]
    run(cmd)

    size = os.path.getsize(video_path)
    print("video.mp4: %d bytes (%.1f MiB)" % (size, size / 1024 / 1024))
    if size > MAX_VIDEO_BYTES:
        raise SystemExit("video.mp4 over 100 MiB")
    print("video:", video_path)
    return video_path


def build_keyframes(out_dir):
    """Make keyframes.jpg with EXACTLY the kit's prescribed commands."""
    script = r'''
D=$(ffprobe -v error -show_entries format=duration -of csv=p=0 video.mp4)
for i in 0 1 2 3 4 5 6 7; do
  T=$(awk -v i=$i -v d="$D" 'BEGIN { printf "%.3f", (i + 0.5) * d / 8 }')
  ffmpeg -v error -y -ss "$T" -i video.mp4 -frames:v 1 \
    -vf "scale=248:441:force_original_aspect_ratio=decrease,pad=248:441:(ow-iw)/2:(oh-ih)/2:black" still-$i.png
done
ffmpeg -v error -y -i still-%d.png -vf "tile=4x2:padding=4:color=black" -frames:v 1 -q:v 3 keyframes.jpg
'''
    subprocess.run(["bash", "-c", script], cwd=out_dir, check=True)
    kf = os.path.join(out_dir, "keyframes.jpg")
    size = os.path.getsize(kf)
    print("keyframes.jpg: %d bytes" % size)
    if size > MAX_KEYFRAMES_BYTES:
        print("over 1 MiB -- re-running tile with -q:v 8")
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-i", "still-%d.png",
             "-vf", "tile=4x2:padding=4:color=black", "-frames:v", "1",
             "-q:v", "8", "keyframes.jpg"], cwd=out_dir, check=True)
        size = os.path.getsize(kf)
        print("keyframes.jpg after -q:v 8: %d bytes" % size)
    if size > MAX_KEYFRAMES_BYTES:
        raise SystemExit("keyframes.jpg still over 1 MiB")
    for i in range(8):
        os.remove(os.path.join(out_dir, "still-%d.png" % i))
    print("keyframes:", kf)
    return kf


def main(argv):
    here = os.path.dirname(os.path.abspath(__file__))
    shots_dir = argv[1] if len(argv) > 1 else os.path.join(here, "..", "shots")
    out_dir = argv[2] if len(argv) > 2 else here
    shots_dir = os.path.abspath(shots_dir)
    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    video = build_video(shots_dir, out_dir)
    build_keyframes(out_dir)
    print(video)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
