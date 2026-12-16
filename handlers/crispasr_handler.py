# CrispTTS/handlers/crispasr_handler.py
"""Run the native CrispASR speech synthesis engines through the CLI.

Requires the crispasr binary on PATH, at CRISPASR_EXECUTABLE, or at
a common build location. Auto-downloads if not found.
"""

import functools
import hashlib
import json
import logging
import os
import platform
import re
import shutil
import subprocess
import tempfile
import threading
import time

from handlers import crispasr_library
from utils import play_audio

logger = logging.getLogger("CrispTTS.handlers.crispasr")

_CRISPASR_RELEASE = "v0.8.60"
# Asset -> (release tag, sha256). An asset may trail _CRISPASR_RELEASE when a
# platform build is missing from the newest release: v0.8.60 shipped without
# the Intel macOS archive (its build job was cancelled), so that platform keeps
# v0.8.59 until a later release carries it again.
_RELEASE_ASSETS = {
    "crispasr-linux-arm64.tar.gz": (
        _CRISPASR_RELEASE, "187aab59f04cffca9891bbe28a9daa585a9bc4b806ed19d13753cb333187e6b7"),
    "crispasr-linux-x86_64.tar.gz": (
        _CRISPASR_RELEASE, "f1b5c0d8908a40c2ac7671c1bd8cdae185edd303148fecbd167bd8cefdc874ef"),
    "crispasr-macos-arm64.tar.gz": (
        _CRISPASR_RELEASE, "025cdb693e4ddfde8e2fb8a43bf07320572039992a4e4071a5481a42afbffd19"),
    "crispasr-macos-x86_64.tar.gz": (
        "v0.8.59", "f3ff75a56541c6eb52e3d388eb2149d4f30bdc60cb8005d50beec6fe37e932fe"),
    "crispasr-windows-x86_64-cpu.zip": (
        _CRISPASR_RELEASE, "fb8627056e18729c10128e542eb64792ccf77083c2a4f66a14999b37f1d19cbb"),
}
_CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "crisptts", "crispasr")
_SYNTHESIS_SEMAPHORE = threading.Semaphore(4)  # Limit concurrent streaming synthesis threads


def _find_crispasr():
    """Locate the crispasr binary."""
    env = os.environ.get("CRISPASR_EXECUTABLE")
    if env and os.path.isfile(env):
        return env

    candidates = [
        "crispasr",
        os.path.expanduser("~/.local/bin/crispasr"),
        "/usr/local/bin/crispasr",
    ]
    for base in [
        os.path.expanduser("~/whisper.cpp"),
        os.path.expanduser("~/CrispASR"),
    ]:
        candidates.append(os.path.join(base, "build", "bin", "crispasr"))

    # Check sibling directories relative to this repo
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for sibling in ["whisper.cpp", "CrispASR"]:
        candidates.append(os.path.join(repo_root, "..", sibling, "build", "bin", "crispasr"))

    asset = _release_asset()
    if asset:
        cached = _cached_executable(os.path.join(_CACHE_DIR, _RELEASE_ASSETS[asset][0], asset))
        if cached:
            candidates.append(cached)

    for c in candidates:
        if c == "crispasr":
            found = shutil.which(c)
            if found:
                return found
        elif os.path.isfile(c) and os.access(c, os.X_OK):
            return c

    # Auto-download
    logger.info("CrispASR binary not found, attempting download...")
    return _download_crispasr()


def _release_asset():
    system = platform.system().lower()
    machine = platform.machine().lower()
    if system == "linux":
        if machine in ("aarch64", "arm64"):
            return "crispasr-linux-arm64.tar.gz"
        if machine in ("x86_64", "amd64"):
            return "crispasr-linux-x86_64.tar.gz"
    elif system == "darwin":
        if machine in ("arm64", "aarch64"):
            return "crispasr-macos-arm64.tar.gz"
        if machine == "x86_64":
            return "crispasr-macos-x86_64.tar.gz"
    elif system == "windows" and machine in ("amd64", "x86_64"):
        return "crispasr-windows-x86_64-cpu.zip"
    return None


def _cached_executable(directory):
    exe_name = "crispasr.exe" if os.name == "nt" else "crispasr"
    for root, _, files in os.walk(directory):
        if exe_name in files:
            candidate = os.path.join(root, exe_name)
            if os.access(candidate, os.X_OK):
                return candidate
    return None


def _download_crispasr():
    """Install the supported CrispASR release in a platform-specific cache."""
    import tarfile
    import urllib.request
    import zipfile

    asset = _release_asset()
    if not asset:
        logger.warning("No pre-built CrispASR binary for %s/%s", platform.system(), platform.machine())
        return None

    release, sha256 = _RELEASE_ASSETS[asset]
    cache = os.path.join(_CACHE_DIR, release, asset)
    if cached := _cached_executable(cache):
        return cached

    os.makedirs(os.path.dirname(cache), exist_ok=True)
    url = f"https://github.com/CrispStrobe/CrispASR/releases/download/{release}/{asset}"
    logger.info("Downloading CrispASR from %s", url)
    try:
        with tempfile.TemporaryDirectory(dir=os.path.dirname(cache)) as temporary:
            archive = os.path.join(temporary, asset)
            urllib.request.urlretrieve(url, archive)  # noqa: S310
            checksum = hashlib.sha256()
            with open(archive, "rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    checksum.update(block)
            if checksum.hexdigest() != sha256:
                raise ValueError(f"CrispASR release checksum mismatch for {asset}")
            unpacked = os.path.join(temporary, "unpacked")
            if asset.endswith(".tar.gz"):
                with tarfile.open(archive, "r:gz") as source:
                    if hasattr(tarfile, "data_filter"):
                        source.extractall(unpacked, filter="data")
                    else:
                        # The pinned archive was verified above.
                        source.extractall(unpacked)  # nosec B202  # noqa: S202
            else:
                with zipfile.ZipFile(archive) as source:
                    source.extractall(unpacked)  # noqa: S202
            if not _cached_executable(unpacked):
                raise ValueError("CrispASR executable missing from release archive")
            try:
                os.rename(unpacked, cache)
            except OSError:
                if not _cached_executable(cache):
                    raise
    except (OSError, ValueError, tarfile.TarError, zipfile.BadZipFile) as exc:
        logger.warning("Failed to install CrispASR: %s", exc)
        return None
    return _cached_executable(cache)


# --model-params keys -> crispasr options.
_PARAM_FLAGS = {
    "temperature": "-tp",
    "seed": "--seed",
    "tts_steps": "--tts-steps",
    "num_steps": "--tts-steps",
    "top_p": "--top-p",
    "top_k": "--top-k",
    "frequency_penalty": "--frequency-penalty",
    "cfg_scale": "--tts-cfg-scale",
    "max_speech_tokens": "-n",
    "max_new_tokens": "-n",
    "min_speech_tokens": "--tts-min-speech-tokens",
    "speech_speed": "--tts-speed",
    "tts_speed": "--tts-speed",
    "pitch_shift": "--tts-pitch-shift",
    "duration": "--tts-duration",
}


@functools.lru_cache(maxsize=8)
def _supported_options(exe):
    """Options listed by ``exe --help``, or None when the help can't be read."""
    try:
        result = subprocess.run([exe, "--help"], capture_output=True, text=True, timeout=30)  # noqa: S603
    except (OSError, subprocess.SubprocessError):
        return None
    options = frozenset(re.findall(r"(?<![\w-])(--?[A-Za-z][\w-]*)", result.stdout + result.stderr))
    return options or None


def _synthesis_command(exe, crisptts_model_config, text, voice_id_or_path_override,
                       model_params_override, output_path, stream=False):
    backend = crisptts_model_config.get("crispasr_backend")
    model_path = crisptts_model_config.get("crispasr_model_path", "auto")
    cmd = [
        exe,
        "-m", model_path,
        "--tts", text,
        *(["--tts-stream"] if stream else ["--tts-output", output_path]),
        "-t", str(min(os.cpu_count() or 4, 8)),
        "--auto-download",
    ]

    if backend:
        cmd.extend(["--backend", backend])

    # Voice
    voice = voice_id_or_path_override or crisptts_model_config.get("default_voice_id")
    # Kokoro's CLI takes a voice pack path. Omitting the named presets below
    # lets CrispASR select its bundled default or language-specific fallback.
    if backend == "kokoro" and voice in ("af_heart", "df_victoria") and not os.path.isfile(voice):
        voice = None
    if voice:
        cmd.extend(["--voice", voice])

    # Codec / companion model
    codec_model = crisptts_model_config.get("crispasr_codec_model")
    if codec_model:
        cmd.extend(["--codec-model", codec_model])

    # Reference text for voice cloning (qwen3-tts)
    ref_text = crisptts_model_config.get("reference_text")
    if ref_text:
        cmd.extend(["--ref-text", ref_text])

    # Instruct (qwen3-tts VoiceDesign)
    instruct = crisptts_model_config.get("instruct")
    if instruct:
        cmd.extend(["--instruct", instruct])

    # Language
    language = crisptts_model_config.get("language")
    if language and language != "multilingual":
        cmd.extend(["-l", language])

    if crisptts_model_config.get("_cli_i_have_rights") is True:
        cmd.append("--i-have-rights")
    if license_tag := crisptts_model_config.get("crispasr_accept_license"):
        cmd.extend(["--accept-license", license_tag])

    # --- CLI-injected synthesis flags (from main.py) ---
    if crisptts_model_config.get("_cli_trim_silence"):
        cmd.append("--tts-trim-silence")

    if crisptts_model_config.get("_cli_no_spoken_disclaimer"):
        cmd.append("--no-spoken-disclaimer")

    # Tuning options, filtered against what this binary accepts: crispasr exits
    # on any unknown argument, so one unsupported flag would fail the whole
    # synthesis. --tts-pitch-shift, for one, is newer than v0.8.60.
    options = []
    cli_speed = crisptts_model_config.get("_cli_speech_speed")
    if cli_speed and cli_speed != 1.0:
        options.append(("--tts-speed", cli_speed))
    cli_steps = crisptts_model_config.get("_cli_tts_steps")
    if cli_steps is not None:
        options.append(("--tts-steps", cli_steps))
    cli_pitch = crisptts_model_config.get("_cli_pitch_shift")
    if cli_pitch and cli_pitch != 0.0:
        options.append(("--tts-pitch-shift", cli_pitch))
    cli_lexicon = crisptts_model_config.get("_cli_lexicon")
    if cli_lexicon:
        options.append(("--g2p-dict", cli_lexicon))
    for field, flag in (
        ("crispasr_phonemes", "--tts-phonemes"),
        ("crispasr_pad_silence_ms", "--tts-pad-silence-ms"),
        ("crispasr_duration", "--tts-duration"),
        ("crispasr_reference_language", "-sl"),
        ("crispasr_ref_asr", "--ref-asr"),
        ("crispasr_hf_repo", "--hf-repo"),
        ("crispasr_cache_dir", "--cache-dir"),
    ):
        value = crisptts_model_config.get(field)
        if value is not None and value != "":
            options.append((flag, value))

    if model_params_override:
        try:
            params = json.loads(model_params_override)
        except json.JSONDecodeError:
            logger.warning("Could not parse --model-params JSON: %s", model_params_override)
            params = {}
        for key, value in params.items():
            if flag := _PARAM_FLAGS.get(key):
                options.append((flag, value))
            else:
                logger.warning("CrispASR has no option for model parameter '%s'; ignoring it", key)

    supported = _supported_options(exe)
    emitted = set()
    for flag, value in options:
        if flag in emitted:
            continue  # the explicit CLI flag, listed first, wins over --model-params
        if supported is not None and flag not in supported:
            logger.warning("This crispasr binary has no %s option; ignoring it", flag)
            continue
        cmd.extend([flag, str(value)])
        emitted.add(flag)

    return cmd



def _prepared_voice(exe, crisptts_model_config, voice_override, workdir):
    """The voice to synthesize with: a reference WAV cleaned with CrispASR's
    voice isolator when --clean-reference asked for it, otherwise unchanged.

    The cleaned copy lives in ``workdir`` and goes away with it. CrispTTS
    keeps no second copy of anyone's voice beyond the synthesis call.
    """
    voice = voice_override or crisptts_model_config.get("default_voice_id")
    if (crisptts_model_config.get("_cli_clean_reference") and voice
            and voice.lower().endswith(".wav") and os.path.isfile(voice)):
        return _clean_reference(exe, voice, workdir) or voice
    return voice_override


def _clean_reference(exe, reference_wav, workdir):
    """Isolate the voice in ``reference_wav`` (crispasr --separate with the
    voice-isolator backend). Returns the cleaned WAV, or None on failure."""
    source = os.path.join(workdir, "reference.wav")
    shutil.copyfile(reference_wav, source)
    cmd = [
        exe, "--separate", "--backend", "voice-isolator", "--auto-download",
        "-f", source, "--stems", "voice", "--sep-output-dir", workdir,
        "-t", str(min(os.cpu_count() or 4, 8)),
    ]
    logger.info("CrispASR: isolating the voice in the reference clip: %s", " ".join(cmd))
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)  # noqa: S603
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning("Reference cleaning failed (%s); using the original clip.", exc)
        return None
    cleaned = os.path.join(workdir, "reference_voice.wav")
    if result.returncode != 0 or not os.path.isfile(cleaned):
        logger.warning("Reference cleaning failed (code %d): %s; using the original clip.",
                       result.returncode, (result.stderr or "")[-300:])
        return None
    return cleaned


def make_voice_pack(reference_wav, transcript, output_path, language=None, accept_license=None):
    """Build a reusable TADA voice pack (GGUF) from a reference recording.

    Wraps ``crispasr --make-ref``. Fetches only TADA's encoder and aligner
    (~700 MB, Llama 3.2 licence, so crispasr wants ``accept_license``), not
    the synthesis model. The caller is responsible for the consent
    attestation, and crispasr itself refuses without --i-have-rights.
    Returns True when the pack was written.
    """
    exe = _find_crispasr()
    if not exe:
        logger.error("CrispASR binary not found.")
        return False
    cmd = [
        exe, "--backend", "tada", "--auto-download", "--make-ref", "--i-have-rights",
        "--voice", reference_wav, "--ref-text", transcript, "--make-ref-output", output_path,
        "-t", str(min(os.cpu_count() or 4, 8)),
    ]
    if language:
        cmd.extend(["-l", language])
    if accept_license:
        cmd.extend(["--accept-license", accept_license])
    logger.info("CrispASR: building a voice pack: %s", " ".join(cmd))
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)  # noqa: S603
    except (OSError, subprocess.SubprocessError) as exc:
        logger.error("Voice pack creation failed: %s", exc)
        return False
    if result.returncode != 0 or not os.path.isfile(output_path):
        logger.error("Voice pack creation failed (code %d): %s",
                     result.returncode, (result.stderr or "")[-500:])
        return False
    logger.info("Voice pack written to %s. Use it with --model-id crispasr_tada --german-voice-id %s",
                output_path, output_path)
    return True


def _synthesize_in_process(config, text, voice, model_params, output_path):
    """Try the crispasr Python package. True when it wrote ``output_path``;
    False when the CLI should run instead (or, for engine=library, when
    synthesis failed and nothing more should be tried)."""
    choice = crispasr_library.engine_choice(config)
    if choice == "cli":
        return False
    if not crispasr_library.available():
        if choice == "library":
            logger.error("CrispASR engine 'library' needs the crispasr package: pip install 'crisptts[crispasr]'")
        return False
    t0 = time.time()
    try:
        crispasr_library.synthesize(config, text, voice, model_params, output_path)
    except crispasr_library.Unsupported as why:
        if choice == "library":
            logger.error("CrispASR library engine cannot do this request: %s", why)
        else:
            logger.info("CrispASR library engine: %s; using the crispasr CLI.", why)
        return False
    except (RuntimeError, OSError, ValueError) as exc:
        if choice == "library":
            logger.error("CrispASR library synthesis failed: %s", exc)
        else:
            logger.warning("CrispASR library synthesis failed (%s); using the crispasr CLI.", exc)
        return False
    logger.info("CrispASR TTS (library): Synthesis completed in %.1fs, saved to %s", time.time() - t0, output_path)
    return True

def synthesize_with_crispasr(
    crisptts_model_config: dict,
    text: str,
    voice_id_or_path_override: str | None,
    model_params_override: str | None,
    output_file_str: str | None,
    play_direct: bool,
):
    """Synthesize audio using CrispASR's native TTS engines."""
    model_id = crisptts_model_config.get("crisptts_model_id", "crispasr_unknown")
    backend = crisptts_model_config.get("crispasr_backend")
    logger.info("CrispASR TTS: Starting synthesis for '%s' (backend: %s)", model_id, backend)

    output_path = output_file_str or "crispasr_tts_output.wav"
    if not output_path.endswith(".wav"):
        output_path += ".wav"

    if _synthesize_in_process(crisptts_model_config, text, voice_id_or_path_override,
                              model_params_override, output_path):
        if play_direct:
            play_audio(output_path, is_path=True)
        return
    if crispasr_library.engine_choice(crisptts_model_config) == "library":
        return

    exe = _find_crispasr()
    if not exe:
        logger.error(
            "CrispASR binary not found. Set CRISPASR_EXECUTABLE, install from "
            "https://github.com/CrispStrobe/CrispASR, or place on PATH."
        )
        return
    with tempfile.TemporaryDirectory(prefix="crisptts-") as workdir:
        voice = _prepared_voice(exe, crisptts_model_config, voice_id_or_path_override, workdir)
        cmd = _synthesis_command(exe, crisptts_model_config, text, voice, model_params_override, output_path)

        logger.info("CrispASR TTS: Running: %s", " ".join(cmd))

        t0 = time.time()
        try:
            result = subprocess.run(  # noqa: S603
                cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                text=True, timeout=300,
            )

            if result.stderr:
                for line in result.stderr.strip().splitlines():
                    logger.info("crispasr: %s", line)

            if result.returncode != 0:
                logger.error(
                    "CrispASR TTS failed (code %d): %s",
                    result.returncode, result.stderr[-500:] if result.stderr else "no output",
                )
                return

            elapsed = time.time() - t0
            logger.info("CrispASR TTS: Synthesis completed in %.1fs", elapsed)

            if os.path.isfile(output_path):
                logger.info("CrispASR TTS: Output saved to %s", output_path)
                if play_direct:
                    play_audio(output_path, is_path=True)
            else:
                logger.error("CrispASR TTS: Output file not created at %s", output_path)

        except subprocess.TimeoutExpired:
            logger.error("CrispASR TTS: Synthesis timed out after 300s")
        except FileNotFoundError:
            logger.error("CrispASR TTS: Executable not found at '%s'", exe)
        except Exception as e:
            logger.error("CrispASR TTS: Unexpected error: %s", e, exc_info=True)


def synthesize_with_crispasr_streaming(
    crisptts_model_config: dict,
    text: str,
    voice_id_or_path_override: str | None,
    model_params_override: str | None,
    output_file_str: str | None,
    play_direct: bool,
):
    """Streaming TTS: plays each sentence as crispasr finishes it.

    Uses ``crispasr --tts-stream``, which writes s16le mono PCM to stdout
    sentence by sentence and announces the sample rate on stderr. The PCM is
    also collected and written to ``output_file_str``, which run_synthesis()
    then marks like any other output. Falls back to non-streaming synthesis
    when sounddevice is missing or the binary has no --tts-stream.
    """
    def _fallback(reason):
        logger.warning("%s — falling back to non-streaming synthesis.", reason)
        return synthesize_with_crispasr(
            crisptts_model_config, text, voice_id_or_path_override,
            model_params_override, output_file_str, play_direct,
        )

    try:
        import sounddevice as sd
    except ImportError:
        return _fallback("sounddevice not installed")

    exe = _find_crispasr()
    if not exe:
        logger.error("CrispASR binary not found.")
        return
    supported = _supported_options(exe)
    if supported is not None and "--tts-stream" not in supported:
        return _fallback("This crispasr binary has no --tts-stream")

    model_id = crisptts_model_config.get("crisptts_model_id", "crispasr_unknown")
    logger.info("CrispASR TTS (streaming): Starting for '%s' (backend: %s)",
                model_id, crisptts_model_config.get("crispasr_backend"))

    if not _SYNTHESIS_SEMAPHORE.acquire(timeout=30):
        logger.error("CrispASR TTS (streaming): Too many concurrent synthesis requests.")
        return
    try:
        with tempfile.TemporaryDirectory(prefix="crisptts-") as workdir:
            voice = _prepared_voice(exe, crisptts_model_config, voice_id_or_path_override, workdir)
            cmd = _synthesis_command(exe, crisptts_model_config, text, voice,
                                     model_params_override, None, stream=True)
            logger.info("CrispASR TTS (streaming): Running: %s", " ".join(cmd))
            pcm = _stream_and_play(cmd, sd)
    finally:
        _SYNTHESIS_SEMAPHORE.release()

    if pcm is None:
        return
    sample_rate, data = pcm
    if output_file_str and data:
        import wave
        with wave.open(output_file_str, "wb") as out:
            out.setnchannels(1)
            out.setsampwidth(2)
            out.setframerate(sample_rate)
            out.writeframes(data)
        logger.info("CrispASR TTS (streaming): Output saved to %s", output_file_str)


_STREAM_RATE = re.compile(r"@\s*(\d+)\s*Hz")


def _stream_and_play(cmd, sd):
    """Run a --tts-stream command, play its PCM as it arrives, and return
    ``(sample_rate, pcm_bytes)``, or None when synthesis failed."""
    import numpy as np

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)  # noqa: S603
    rate_known = threading.Event()
    state = {"rate": None, "stderr": []}

    def _read_stderr():
        for raw in proc.stderr:
            line = raw.decode("utf-8", errors="replace").rstrip()
            state["stderr"] = (state["stderr"] + [line])[-20:]
            if state["rate"] is None and (m := _STREAM_RATE.search(line)):
                state["rate"] = int(m.group(1))
                rate_known.set()
        rate_known.set()  # stderr closed: stop waiting either way

    reader = threading.Thread(target=_read_stderr, daemon=True)
    reader.start()

    collected = bytearray()
    played = 0
    stream = None
    try:
        while chunk := proc.stdout.read1(8192):
            collected += chunk
            if stream is None:
                rate_known.wait(timeout=30)
                stream = sd.OutputStream(samplerate=state["rate"] or 24000, channels=1, dtype="int16")
                stream.start()
            playable = (len(collected) - played) // 2 * 2
            if playable:
                stream.write(np.frombuffer(bytes(collected[played:played + playable]), dtype=np.int16))
                played += playable
    except Exception as exc:  # playback trouble must not lose the audio
        logger.warning("Streaming playback error: %s", exc)
        collected += proc.stdout.read()
    finally:
        if stream is not None:
            stream.stop()
            stream.close()

    proc.wait()
    reader.join(timeout=5)
    if proc.returncode != 0:
        logger.error("CrispASR TTS (streaming): crispasr exited %d: %s",
                     proc.returncode, " | ".join(state["stderr"][-5:]))
        return None
    return state["rate"] or 24000, bytes(collected[: len(collected) // 2 * 2])


def verify_tts_with_asr(
    audio_path: str,
    original_text: str,
    asr_backend: str = "parakeet",
    asr_model: str = "auto",
) -> dict:
    """Run ASR on TTS output for roundtrip quality verification.

    Returns a dict with: asr_text, similarity, word_count, duration_s.
    """
    exe = _find_crispasr()
    if not exe:
        return {"error": "CrispASR binary not found"}

    cmd = [
        exe,
        "-m", asr_model,
        "--backend", asr_backend,
        "-f", audio_path,
        "-t", str(min(os.cpu_count() or 4, 8)),
        "-np",
        "--auto-download",
    ]

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)  # noqa: S603
        if result.returncode != 0:
            return {"error": f"ASR failed (code {result.returncode})"}

        # Parse output lines — extract text (skip timestamp prefixes)
        import re
        lines = []
        for line in result.stdout.strip().splitlines():
            m = re.match(r"\[\d+:\d+:\d+\.\d+\s*-->\s*\d+:\d+:\d+\.\d+\]\s*(.*)", line)
            if m:
                lines.append(m.group(1).strip())
            elif line.strip():
                lines.append(line.strip())

        asr_text = " ".join(lines)

        # Simple word-overlap similarity
        orig_words = set(original_text.lower().split())
        asr_words = set(asr_text.lower().split())
        if orig_words:
            overlap = len(orig_words & asr_words)
            similarity = overlap / max(len(orig_words), len(asr_words))
        else:
            similarity = 0.0

        return {
            "asr_text": asr_text,
            "similarity": round(similarity, 3),
            "word_count": len(asr_text.split()),
            "original_text": original_text,
        }

    except Exception as e:
        return {"error": str(e)}


def translate_text_with_crispasr(
    text: str,
    source_lang: str = "en",
    target_lang: str = "de",
    model: str = "auto",
    backend: str = "m2m100",
) -> str:
    """Translate text using CrispASR's translation backends.

    Returns translated text, or the original text on failure.
    """
    exe = _find_crispasr()
    if not exe:
        logger.warning("CrispASR binary not found — cannot translate")
        return text

    cmd = [
        exe,
        "-m", model,
        "--backend", backend,
        "--text", text,
        "--tr-sl", source_lang,
        "--tr-tl", target_lang,
        "-t", str(min(os.cpu_count() or 4, 8)),
        "--auto-download",
    ]

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)  # noqa: S603
        if result.returncode == 0 and result.stdout.strip():
            translated = result.stdout.strip()
            logger.info("Translation (%s→%s): '%s' → '%s'", source_lang, target_lang, text[:50], translated[:50])
            return translated
        else:
            logger.warning("Translation failed (code %d)", result.returncode)
            return text
    except Exception as e:
        logger.warning("Translation error: %s", e)
        return text
