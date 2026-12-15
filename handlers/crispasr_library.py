# CrispTTS/handlers/crispasr_library.py
"""In-process CrispASR synthesis through the ``crispasr`` Python package.

``pip install crisptts[crispasr]`` brings the crispasr wheel, which bundles
libcrispasr. A Session keeps its model loaded, so repeated synthesis with the
same settings (the server, --batch) skips the model load the CLI pays on every
call. The library also has setters the CLI lacks: cfg_weight, exaggeration,
min_p, repetition_penalty, length_scale, speaker_id, do_sample,
num_candidates, noise_temp.

Anything this module cannot reproduce exactly raises Unsupported, and the
handler runs the crispasr CLI instead. Consent and marking are unchanged:
run_synthesis() and the server gate cloning and mark every output whichever
engine produced it.
"""

import json
import logging
import os
import threading
from collections import OrderedDict

logger = logging.getLogger("CrispTTS.handlers.crispasr_library")

ENGINE_ENV = "CRISPTTS_CRISPASR_ENGINE"
ENGINES = ("auto", "library", "cli")

# Backends whose registry "companion" artifact is a codec (set_codec_path);
# for kokoro it is a voice pack. Any other backend with companions goes to
# the CLI, which knows each one's contract.
_CODEC_BACKENDS = ("qwen3-tts", "moss-tts", "orpheus", "kartoffel-orpheus", "lex-au-orpheus")
_KOKORO_PRESETS = ("af_heart", "df_victoria")

# --model-params keys -> Session setters.
_PARAM_SETTERS = {
    "temperature": "set_temperature",
    "seed": "set_tts_seed",
    "tts_steps": "set_tts_steps",
    "num_steps": "set_tts_steps",
    "top_p": "set_top_p",
    "top_k": "set_top_k",
    "min_p": "set_min_p",
    "repetition_penalty": "set_repetition_penalty",
    "frequency_penalty": "set_frequency_penalty",
    "cfg_weight": "set_cfg_weight",
    "cfg_scale": "set_tts_cfg_scale",
    "exaggeration": "set_exaggeration",
    "length_scale": "set_length_scale",
    "speaker_id": "set_speaker_id",
    "speaker_name": "set_speaker_name",
    "do_sample": "set_do_sample",
    "num_candidates": "set_tts_num_candidates",
    "noise_temp": "set_tts_noise_temp",
    "max_speech_tokens": "set_max_speech_tokens",
    "min_speech_tokens": "set_min_speech_tokens",
    "max_new_tokens": "set_max_new_tokens",
}
# Keys the CLI handles but the library has no setter for. Speed is handled
# separately: kokoro has one (length scale), other engines do not.
_CLI_ONLY_PARAMS = {"pitch_shift", "duration"}
_SPEED_PARAMS = ("speech_speed", "tts_speed")

# Config fields only the CLI can honour, with the reason shown in the log.
_CLI_ONLY_FIELDS = {
    "_cli_pitch_shift": "pitch shift",
    "crispasr_duration": "--tts-duration",
    "crispasr_hf_repo": "--crispasr-hf-repo",
    "crispasr_ref_asr": "--ref-asr",
    "_cli_trim_silence": "--trim-silence",
    "_cli_clean_reference": "--clean-reference",
}


class Unsupported(Exception):
    """This request needs the crispasr CLI; the caller falls back to it."""


def engine_choice(config):
    choice = (config.get("crispasr_engine") or os.environ.get(ENGINE_ENV) or "auto").lower()
    if choice not in ENGINES:
        logger.warning("Unknown CrispASR engine %r (expected one of %s); using auto.", choice, ", ".join(ENGINES))
        return "auto"
    return choice


def _crispasr():
    try:
        import crispasr
    except (ImportError, OSError):  # OSError: the bundled native library failed to load
        return None
    return crispasr


def available():
    return _crispasr() is not None


# --- Session cache -------------------------------------------------------
#
# A Session's settings are sticky, so a cached one is reused only for an
# identical configuration; anything else loads a new one. One at a time: TTS
# models run to gigabytes.

class _Entry:
    def __init__(self, session):
        self.session = session
        self.lock = threading.Lock()


_SESSIONS = OrderedDict()
_CACHE_LOCK = threading.Lock()
_MAX_SESSIONS = 1


def _cached_session(key, factory):
    with _CACHE_LOCK:
        if (entry := _SESSIONS.get(key)) is not None:
            _SESSIONS.move_to_end(key)
            return entry, False
        while len(_SESSIONS) >= _MAX_SESSIONS:
            _, old = _SESSIONS.popitem(last=False)
            with old.lock:  # let an in-flight synthesis finish first
                old.session.close()
        entry = _Entry(factory())
        _SESSIONS[key] = entry
        return entry, True


def clear_sessions():
    with _CACHE_LOCK:
        while _SESSIONS:
            _, old = _SESSIONS.popitem()
            with old.lock:
                old.session.close()


# --- Resolution ----------------------------------------------------------

def _license_accepted(license_text, config):
    tag = (license_text or "").split()[0].lower() if license_text else ""
    for accepted in (config.get("crispasr_accept_license"), os.environ.get("CRISPASR_ACCEPT_LICENSE")):
        if accepted and (accepted in ("all", "*") or accepted.split()[0].lower() == tag):
            return True
    return False


def _resolve_model(cr, config, backend):
    """Return (model_path, codec_path, default_voice_path)."""
    model = config.get("crispasr_model_path") or "auto"
    codec = config.get("crispasr_codec_model")
    if model != "auto":
        if not os.path.isfile(model):
            raise Unsupported(f"model {model!r} is not a local file")
        if codec and not os.path.isfile(codec):
            raise Unsupported(f"codec {codec!r} is not a local file")
        return model, codec, None

    bundle = cr.registry_default_bundle(backend)
    if bundle is None:
        raise Unsupported(f"no registry default model for {backend}")
    if bundle.requires_acceptance and not _license_accepted(bundle.license, config):
        raise Unsupported(f"{backend}'s licence ({bundle.license}) has not been accepted")
    is_kokoro = backend == "kokoro"
    is_codec = backend.startswith(_CODEC_BACKENDS)
    others = [a for a in bundle.artifacts if a.kind != "primary"]
    if others and not (is_kokoro or (is_codec and all(a.kind == "companion" for a in others))):
        raise Unsupported(f"{backend}'s companion files")

    paths = {}
    for artifact in bundle.artifacts:
        path = cr.cache_ensure_file(artifact.filename, artifact.url, quiet=True,
                                    cache_dir_override=config.get("crispasr_cache_dir"))
        if not path:
            raise Unsupported(f"downloading {artifact.filename} failed")
        paths[artifact.kind] = paths.get(artifact.kind) or path
    model = paths["primary"]
    if is_codec and codec in (None, "auto"):
        codec = paths.get("companion")
    elif codec == "auto":
        codec = None
    if codec and not os.path.isfile(codec):
        raise Unsupported(f"codec {codec!r} is not a local file")

    default_voice = None
    if is_kokoro:
        language = config.get("language") or "en"
        resolved = cr.kokoro_resolve_for_lang(model, language)
        model, default_voice = resolved.model_path, resolved.voice_path or paths.get("companion")
    return model, codec, default_voice


def _settings(config, voice_override, model_params_override):
    """Everything that configures the Session, as plain data. Raises
    Unsupported for anything only the CLI can do."""
    backend = config.get("crispasr_backend")
    for field, what in _CLI_ONLY_FIELDS.items():
        if config.get(field):
            raise Unsupported(f"{what} needs the crispasr CLI")

    params = {}
    if model_params_override:
        try:
            params = json.loads(model_params_override)
        except json.JSONDecodeError:
            logger.warning("Could not parse --model-params JSON: %s", model_params_override)

    settings = {}
    speed = config.get("_cli_speech_speed") or next((params[k] for k in _SPEED_PARAMS if k in params), None)
    if speed and speed != 1.0:
        if backend != "kokoro":
            raise Unsupported(f"speech speed for {backend} needs the crispasr CLI")
        settings["set_length_scale"] = 1.0 / speed  # what the CLI does for kokoro
    for field, setter in (
        ("language", "set_target_language"),
        ("instruct", "set_instruct"),
        ("crispasr_reference_language", "set_tts_reference_language"),
        ("crispasr_phonemes", "set_tts_phonemes"),
        ("crispasr_pad_silence_ms", "set_tts_pad_silence_ms"),
        ("_cli_lexicon", "set_g2p_dict"),
        ("_cli_tts_steps", "set_tts_steps"),
    ):
        value = config.get(field)
        if value is not None and value != "" and value != "multilingual":
            settings[setter] = value

    for key, value in params.items():
        if key in _SPEED_PARAMS:
            continue
        if key in _CLI_ONLY_PARAMS:
            raise Unsupported(f"model parameter '{key}' needs the crispasr CLI")
        if setter := _PARAM_SETTERS.get(key):
            settings.setdefault(setter, value)  # explicit CLI flags win
        else:
            logger.warning("CrispASR has no option for model parameter '%s'; ignoring it", key)

    voice = voice_override or config.get("default_voice_id")
    if backend == "kokoro" and voice in _KOKORO_PRESETS and not os.path.isfile(voice):
        voice = None  # the language-matched default, as with the CLI
    return settings, voice, config.get("reference_text")


def _open_session(cr, model, codec, voice, default_voice, ref_text, settings):
    session = cr.Session(model, n_threads=min(os.cpu_count() or 4, 8))
    try:
        if codec:
            session.set_codec_path(codec)
        if voice and os.path.isfile(voice):
            session.set_voice(voice, ref_text) if ref_text else session.set_voice(voice)
        elif voice:
            if voice in session.speakers():
                session.set_speaker_name(voice)
            elif voice.isdigit():
                session.set_speaker_id(int(voice))
            else:
                raise Unsupported(f"voice {voice!r} is neither a file nor a speaker of this model")
        elif default_voice:
            session.set_voice(default_voice)
        for setter, value in settings.items():
            if not hasattr(session, setter):
                raise Unsupported(f"this crispasr package has no {setter}")
            getattr(session, setter)(value)
    except BaseException:
        session.close()
        raise
    return session


def synthesize(config, text, voice_override, model_params_override, output_path):
    """Synthesize ``text`` to ``output_path`` (WAV) in-process.

    Raises Unsupported when the request needs the CLI, and RuntimeError/OSError
    when the library itself fails.
    """
    import soundfile as sf

    cr = _crispasr()
    if cr is None:
        raise Unsupported("the crispasr package is not installed")
    backend = config.get("crispasr_backend")
    if not backend or backend not in cr.Session.available_backends():
        raise Unsupported(f"the crispasr package was built without {backend}")

    settings, voice, ref_text = _settings(config, voice_override, model_params_override)
    model, codec, default_voice = _resolve_model(cr, config, backend)
    key = json.dumps([model, codec, voice, default_voice, ref_text, sorted(settings.items())], default=str)
    entry, fresh = _cached_session(
        key, lambda: _open_session(cr, model, codec, voice, default_voice, ref_text, settings))
    logger.info("CrispASR library: %s session for %s", "loaded a" if fresh else "reusing the", backend)

    with entry.lock:
        pcm = entry.session.synthesize(text)
        rate = entry.session.output_sample_rate()
    sf.write(output_path, pcm, rate, subtype="PCM_16")
    return output_path
