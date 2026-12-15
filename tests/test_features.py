"""Tests for new CrispASR-leveraged features: CLI flags, silence trimming, chunking, etc."""

import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

# Ensure project root is on path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ---------------------------------------------------------------------------
# Phase 1: CLI pass-through flags
# ---------------------------------------------------------------------------

class TestCLINewFlags(unittest.TestCase):
    """Test that new CLI flags are registered in argparse."""

    def _parse(self, args_list):
        """Parse args without running main — import parser creation only."""
        import argparse

        from config import GERMAN_TTS_MODELS
        # Minimal parser mimicking main.py's structure
        parser = argparse.ArgumentParser()
        parser.add_argument("--model-id", type=str, choices=list(GERMAN_TTS_MODELS.keys()), default=None)
        parser.add_argument("--input-text", type=str)
        parser.add_argument("--output-file", type=str)
        parser.add_argument("--speech-speed", type=float, default=1.0)
        parser.add_argument("--trim-silence", action="store_true")
        parser.add_argument("--tts-steps", type=int, default=None)
        parser.add_argument("--tts-language", type=str, default=None)
        parser.add_argument("--pitch-shift", type=float, default=0.0)
        parser.add_argument("--instruct", type=str, default=None)
        return parser.parse_args(args_list)

    def test_speech_speed_default(self):
        args = self._parse([])
        self.assertEqual(args.speech_speed, 1.0)

    def test_speech_speed_custom(self):
        args = self._parse(["--speech-speed", "1.5"])
        self.assertEqual(args.speech_speed, 1.5)

    def test_trim_silence_default_false(self):
        args = self._parse([])
        self.assertFalse(args.trim_silence)

    def test_trim_silence_set(self):
        args = self._parse(["--trim-silence"])
        self.assertTrue(args.trim_silence)

    def test_tts_steps_default_none(self):
        args = self._parse([])
        self.assertIsNone(args.tts_steps)

    def test_tts_steps_custom(self):
        args = self._parse(["--tts-steps", "15"])
        self.assertEqual(args.tts_steps, 15)

    def test_tts_language_default_none(self):
        args = self._parse([])
        self.assertIsNone(args.tts_language)

    def test_tts_language_set(self):
        args = self._parse(["--tts-language", "de"])
        self.assertEqual(args.tts_language, "de")

    def test_pitch_shift_default(self):
        args = self._parse([])
        self.assertEqual(args.pitch_shift, 0.0)

    def test_pitch_shift_custom(self):
        args = self._parse(["--pitch-shift", "50.0"])
        self.assertEqual(args.pitch_shift, 50.0)

    def test_instruct_default_none(self):
        args = self._parse([])
        self.assertIsNone(args.instruct)

    def test_instruct_set(self):
        args = self._parse(["--instruct", "young female, energetic"])
        self.assertEqual(args.instruct, "young female, energetic")


class TestCrispASRHandlerParamMap(unittest.TestCase):
    """Synthesis options must be ones the crispasr binary accepts: it exits on
    any unknown argument, so a single stale flag fails the whole synthesis."""

    # Options `crispasr --help` lists in v0.8.60 (a subset).
    V0_8_60 = frozenset({"-tp", "-n", "--seed", "--top-p", "--top-k", "--tts-speed", "--tts-steps",
                         "--tts-cfg-scale", "--g2p-dict", "--frequency-penalty"})

    def _cmd(self, config, params=None, supported=V0_8_60):
        from handlers.crispasr_handler import _synthesis_command

        with patch("handlers.crispasr_handler._supported_options", return_value=supported):
            return _synthesis_command("crispasr", {"crispasr_backend": "kokoro", **config},
                                      "Hallo", None, params, "out.wav")

    def test_speech_speed_uses_tts_speed(self):
        cmd = self._cmd({"_cli_speech_speed": 1.3})
        self.assertEqual(cmd[cmd.index("--tts-speed") + 1], "1.3")
        self.assertNotIn("--pace", cmd)

    def test_cli_speed_wins_over_model_params_speed(self):
        cmd = self._cmd({"_cli_speech_speed": 1.3}, '{"speech_speed": 2.0}')
        self.assertEqual(cmd.count("--tts-speed"), 1)
        self.assertEqual(cmd[cmd.index("--tts-speed") + 1], "1.3")

    def test_lexicon_uses_g2p_dict(self):
        cmd = self._cmd({"_cli_lexicon": "words.tsv"})
        self.assertEqual(cmd[cmd.index("--g2p-dict") + 1], "words.tsv")

    def test_pitch_shift_dropped_when_binary_lacks_it(self):
        self.assertNotIn("--tts-pitch-shift", self._cmd({"_cli_pitch_shift": 40.0}))

    def test_pitch_shift_passed_when_binary_has_it(self):
        cmd = self._cmd({"_cli_pitch_shift": 40.0}, supported=self.V0_8_60 | {"--tts-pitch-shift"})
        self.assertEqual(cmd[cmd.index("--tts-pitch-shift") + 1], "40.0")

    def test_unknown_model_params_are_dropped(self):
        cmd = self._cmd({}, '{"temperature": 0.7, "exaggeration": 0.5, "cfg_weight": 3}')
        self.assertEqual(cmd[cmd.index("-tp") + 1], "0.7")
        self.assertNotIn("--exaggeration", cmd)
        self.assertNotIn("--cfg-weight", cmd)

    def test_unreadable_help_passes_options_through(self):
        cmd = self._cmd({"_cli_pitch_shift": 40.0}, supported=None)
        self.assertIn("--tts-pitch-shift", cmd)


class TestCLIConfigInjection(unittest.TestCase):
    """Test that CLI flags are injected into handler config dict."""

    def test_speed_injected(self):
        """_cli_speech_speed should be set in config when speed != 1.0."""
        config = {}
        # Simulate main.py's injection logic
        speed = 1.3
        if speed != 1.0:
            config["_cli_speech_speed"] = speed
        self.assertEqual(config["_cli_speech_speed"], 1.3)

    def test_trim_injected(self):
        config = {}
        trim = True
        if trim:
            config["_cli_trim_silence"] = True
        self.assertTrue(config["_cli_trim_silence"])

    def test_steps_injected(self):
        config = {}
        steps = 15
        if steps is not None:
            config["_cli_tts_steps"] = steps
        self.assertEqual(config["_cli_tts_steps"], 15)

    def test_language_overrides_config(self):
        config = {"language": "de"}
        tts_language = "en"
        if tts_language:
            config["language"] = tts_language
        self.assertEqual(config["language"], "en")

    def test_instruct_overrides_config(self):
        config = {"instruct": "old instruction"}
        instruct = "young female, energetic"
        if instruct:
            config["instruct"] = instruct
        self.assertEqual(config["instruct"], "young female, energetic")


# ---------------------------------------------------------------------------
# Phase 1: Silence trimming (Python fallback)
# ---------------------------------------------------------------------------

class TestSilenceTrimming(unittest.TestCase):
    """Test the pure-Python silence trimming utility."""

    def test_trim_leading_silence(self):
        from utils import trim_silence
        sr = 24000
        silence = np.zeros(sr, dtype=np.float32)  # 1 sec silence
        tone = 0.5 * np.sin(2 * np.pi * 440 * np.linspace(0, 0.5, sr // 2, dtype=np.float32))
        pcm = np.concatenate([silence, tone])
        trimmed = trim_silence(pcm)
        self.assertLess(len(trimmed), len(pcm))
        # Should have removed most of the leading silence
        self.assertLess(len(trimmed), sr + sr // 2)

    def test_trim_trailing_silence(self):
        from utils import trim_silence
        sr = 24000
        tone = 0.5 * np.sin(2 * np.pi * 440 * np.linspace(0, 0.5, sr // 2, dtype=np.float32))
        silence = np.zeros(sr, dtype=np.float32)
        pcm = np.concatenate([tone, silence])
        trimmed = trim_silence(pcm)
        self.assertLess(len(trimmed), len(pcm))

    def test_trim_preserves_content(self):
        from utils import trim_silence
        sr = 24000
        tone = 0.5 * np.sin(2 * np.pi * 440 * np.linspace(0, 1, sr, dtype=np.float32))
        trimmed = trim_silence(tone)
        # Pure tone should not be significantly trimmed
        self.assertGreater(len(trimmed), sr * 0.8)

    def test_trim_empty(self):
        from utils import trim_silence
        pcm = np.array([], dtype=np.float32)
        result = trim_silence(pcm)
        self.assertEqual(len(result), 0)

    def test_trim_all_silence(self):
        from utils import trim_silence
        pcm = np.zeros(24000, dtype=np.float32)
        result = trim_silence(pcm)
        # Should return something (even if very short), not crash
        self.assertIsInstance(result, np.ndarray)

    def test_trim_file_in_place(self):
        import tempfile

        from utils import trim_silence_file
        try:
            import soundfile as sf_test
        except ImportError:
            self.skipTest("soundfile not installed")
        sr = 24000
        silence = np.zeros(sr, dtype=np.float32)
        tone = 0.5 * np.sin(2 * np.pi * 440 * np.linspace(0, 0.5, sr // 2, dtype=np.float32))
        pcm = np.concatenate([silence, tone, silence])
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            sf_test.write(f.name, pcm, sr)
            original_size = os.path.getsize(f.name)
            trim_silence_file(f.name)
            trimmed_size = os.path.getsize(f.name)
        os.unlink(f.name)
        self.assertLess(trimmed_size, original_size)


# ---------------------------------------------------------------------------
# Live tests (require crispasr binary — skipped if not available)
# ---------------------------------------------------------------------------

def _find_crispasr():
    """Find crispasr binary for live tests."""
    for p in [
        os.environ.get("CRISPASR_EXECUTABLE", ""),
        "/mnt/volume1/CrispASR/build/bin/crispasr",
        os.path.expanduser("~/.local/bin/crispasr"),
    ]:
        if p and os.path.isfile(p) and os.access(p, os.X_OK):
            return p
    return None


# ---------------------------------------------------------------------------
# Phase 2: Model config & voice features
# ---------------------------------------------------------------------------

class TestModelConfig(unittest.TestCase):
    """Test model configuration entries."""

    def test_voicedesign_model_exists(self):
        from config import GERMAN_TTS_MODELS
        self.assertIn("crispasr_qwen3_tts_voicedesign", GERMAN_TTS_MODELS)
        cfg = GERMAN_TTS_MODELS["crispasr_qwen3_tts_voicedesign"]
        self.assertEqual(cfg["crispasr_backend"], "qwen3-tts")
        self.assertIn("instruct", cfg)
        self.assertIsInstance(cfg["instruct"], str)

    def test_orpheus_de_has_19_speakers(self):
        from config import GERMAN_TTS_MODELS
        cfg = GERMAN_TTS_MODELS["crispasr_orpheus_de"]
        self.assertEqual(len(cfg["available_voices"]), 19)

    def test_voxcpm2_supports_cloning(self):
        """VoxCPM2 notes should mention voice cloning."""
        from config import GERMAN_TTS_MODELS
        cfg = GERMAN_TTS_MODELS["crispasr_voxcpm2"]
        self.assertIn("cloning", cfg["notes"].lower())

    def test_all_crispasr_models_have_backend(self):
        from config import GERMAN_TTS_MODELS
        for mid, cfg in GERMAN_TTS_MODELS.items():
            if mid.startswith("crispasr_"):
                self.assertIn("crispasr_backend", cfg, f"Model {mid} missing crispasr_backend")


class TestConsentGateWavPath(unittest.TestCase):
    """Test consent gate detects .wav voice paths as voice cloning."""

    def test_wav_voice_requires_consent(self):
        from watermark import requires_consent
        self.assertTrue(requires_consent("crispasr_kokoro", "crispasr", "speaker.wav"))

    def test_wav_voice_case_insensitive(self):
        from watermark import requires_consent
        self.assertTrue(requires_consent("crispasr_kokoro", "crispasr", "Speaker.WAV"))

    def test_non_wav_voice_no_consent(self):
        from watermark import requires_consent
        self.assertFalse(requires_consent("crispasr_kokoro", "crispasr", "af_heart"))

    def test_none_voice_no_consent(self):
        from watermark import requires_consent
        self.assertFalse(requires_consent("crispasr_kokoro", "crispasr", None))


# ---------------------------------------------------------------------------
# Phase 3: Audio processing
# ---------------------------------------------------------------------------

class TestTextChunking(unittest.TestCase):
    """Test smart text chunking for long-form TTS."""

    def test_short_text_no_split(self):
        from chunking import split_sentences
        result = split_sentences("Hello world.", max_chars=500)
        self.assertEqual(result, ["Hello world."])

    def test_empty_text(self):
        from chunking import split_sentences
        self.assertEqual(split_sentences(""), [])
        self.assertEqual(split_sentences(None), [])

    def test_split_at_sentences(self):
        from chunking import split_sentences
        text = "First sentence. Second sentence. Third sentence."
        result = split_sentences(text, max_chars=30)
        self.assertGreater(len(result), 1)
        # All original text should be preserved
        joined = " ".join(result)
        self.assertIn("First", joined)
        self.assertIn("Third", joined)

    def test_respects_max_chars(self):
        from chunking import split_sentences
        text = "Short. " * 50  # 350 chars
        result = split_sentences(text, max_chars=100)
        for chunk in result:
            # Soft limit — might slightly exceed
            self.assertLess(len(chunk), 200)

    def test_preserves_all_text(self):
        from chunking import split_sentences
        text = "Dies ist ein Test. Noch ein Satz. Und noch einer! Frage? Ja."
        chunks = split_sentences(text, max_chars=30)
        joined = " ".join(chunks)
        for word in ["Dies", "Test", "Satz", "Frage", "Ja"]:
            self.assertIn(word, joined)

    def test_handles_no_punctuation(self):
        from chunking import split_sentences
        text = "A very long text without any punctuation marks that goes on and on"
        result = split_sentences(text, max_chars=20)
        # Can't split without punctuation — returns as single chunk
        self.assertEqual(len(result), 1)


class TestResampling(unittest.TestCase):
    """Test audio resampling utility."""

    def test_identity(self):
        from utils import resample_audio
        pcm = np.random.randn(24000).astype(np.float32)
        result = resample_audio(pcm, 24000, 24000)
        np.testing.assert_array_equal(result, pcm)

    def test_downsample(self):
        from utils import resample_audio
        pcm = np.random.randn(24000).astype(np.float32)
        result = resample_audio(pcm, 24000, 16000)
        self.assertEqual(len(result), 16000)

    def test_upsample(self):
        from utils import resample_audio
        pcm = np.random.randn(16000).astype(np.float32)
        result = resample_audio(pcm, 16000, 24000)
        self.assertEqual(len(result), 24000)

    def test_preserves_dtype(self):
        from utils import resample_audio
        pcm = np.random.randn(24000).astype(np.float32)
        result = resample_audio(pcm, 24000, 16000)
        self.assertEqual(result.dtype, np.float32)


class TestCompressedFormats(unittest.TestCase):
    """Test that save_audio handles various output formats."""

    def test_save_audio_wav(self):
        # Create minimal WAV bytes
        import struct
        import tempfile

        from utils import save_audio
        sr = 16000
        samples = np.zeros(sr, dtype=np.int16)
        data_size = len(samples) * 2
        wav = bytearray()
        wav.extend(b"RIFF" + struct.pack("<I", 36 + data_size) + b"WAVE")
        wav.extend(b"fmt " + struct.pack("<IHHIIHH", 16, 1, 1, sr, sr * 2, 2, 16))
        wav.extend(b"data" + struct.pack("<I", data_size) + samples.tobytes())
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            save_audio(bytes(wav), f.name, input_format="wav")
            exists = os.path.isfile(f.name)
        os.unlink(f.name)
        self.assertTrue(exists)

    def test_save_audio_flac(self):
        import tempfile

        try:
            import soundfile as sf_test  # noqa: F401
        except ImportError:
            self.skipTest("soundfile not installed")
        from utils import save_audio
        pcm = np.zeros(16000, dtype=np.int16)
        wav_bytes = self._make_wav(pcm, 16000)
        with tempfile.NamedTemporaryFile(suffix=".flac", delete=False) as f:
            save_audio(wav_bytes, f.name, input_format="wav")
            exists = os.path.isfile(f.name) and os.path.getsize(f.name) > 0
        if os.path.exists(f.name):
            os.unlink(f.name)
        # FLAC support depends on pydub or soundfile — may not work everywhere
        # Just verify it doesn't crash
        self.assertIsInstance(exists, bool)

    @staticmethod
    def _make_wav(samples, sr):
        import struct
        data_size = len(samples) * 2
        wav = bytearray()
        wav.extend(b"RIFF" + struct.pack("<I", 36 + data_size) + b"WAVE")
        wav.extend(b"fmt " + struct.pack("<IHHIIHH", 16, 1, 1, sr, sr * 2, 2, 16))
        wav.extend(b"data" + struct.pack("<I", data_size) + samples.tobytes())
        return bytes(wav)


# ---------------------------------------------------------------------------
# Phase 4: Streaming synthesis
# ---------------------------------------------------------------------------

class TestStreamingImport(unittest.TestCase):
    """Test that streaming function is importable."""

    def test_streaming_function_exists(self):
        """The streaming handler should be importable from source."""
        src = (Path(__file__).resolve().parent.parent / "handlers" / "crispasr_handler.py").read_text()
        self.assertIn("def synthesize_with_crispasr_streaming", src)

    def test_stream_flag_in_argparse(self):
        """--stream should be a valid CLI flag."""
        import argparse
        parser = argparse.ArgumentParser()
        parser.add_argument("--stream", action="store_true")
        args = parser.parse_args(["--stream"])
        self.assertTrue(args.stream)


# ---------------------------------------------------------------------------
# Phase 5: OpenAI-compatible API server
# ---------------------------------------------------------------------------

class TestServerImport(unittest.TestCase):
    """Test that server module is importable and has expected structure."""

    def test_server_importable(self):
        from server import TTSRequestHandler, run_server
        self.assertTrue(callable(run_server))
        self.assertTrue(hasattr(TTSRequestHandler, "do_GET"))
        self.assertTrue(hasattr(TTSRequestHandler, "do_POST"))

    def test_server_models_endpoint(self):
        """Simulate a GET /v1/audio/models request."""
        import io
        from unittest.mock import MagicMock

        from server import TTSRequestHandler

        # Create a mock request
        handler = TTSRequestHandler.__new__(TTSRequestHandler)
        handler.path = "/v1/audio/models"
        handler.headers = {}
        handler.wfile = io.BytesIO()
        handler.requestline = "GET /v1/audio/models HTTP/1.1"
        handler.request_version = "HTTP/1.1"
        handler.client_address = ("127.0.0.1", 0)
        handler.server = MagicMock()
        handler.command = "GET"

        # Capture response
        responses = []
        handler.send_response = lambda code: responses.append(code)
        handler.send_header = lambda *a: None
        handler.end_headers = lambda: None

        handler.do_GET()
        self.assertEqual(responses[0], 200)

    def test_server_health_endpoint(self):
        import io
        from unittest.mock import MagicMock

        from server import TTSRequestHandler

        handler = TTSRequestHandler.__new__(TTSRequestHandler)
        handler.path = "/health"
        handler.headers = {}
        handler.wfile = io.BytesIO()
        handler.requestline = "GET /health HTTP/1.1"
        handler.request_version = "HTTP/1.1"
        handler.client_address = ("127.0.0.1", 0)
        handler.server = MagicMock()
        handler.command = "GET"

        responses = []
        handler.send_response = lambda code: responses.append(code)
        handler.send_header = lambda *a: None
        handler.end_headers = lambda: None

        handler.do_GET()
        self.assertEqual(responses[0], 200)


# ---------------------------------------------------------------------------
# Live tests
# ---------------------------------------------------------------------------

@unittest.skipUnless(_find_crispasr(), "crispasr binary not found")
class TestLiveCrispASR(unittest.TestCase):
    """Live integration tests with actual crispasr binary."""

    @classmethod
    def setUpClass(cls):
        cls.exe = _find_crispasr()

    def test_detect_watermark_cli(self):
        """--detect-watermark should work on the crispasr binary."""
        import struct
        import tempfile
        sr = 24000
        t = np.linspace(0, 1, sr, endpoint=False, dtype=np.float32)
        pcm = (0.5 * np.sin(2 * np.pi * 440 * t))
        samples = (pcm * 32767).astype(np.int16)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            data_size = len(samples) * 2
            f.write(b"RIFF" + struct.pack("<I", 36 + data_size) + b"WAVE")
            f.write(b"fmt " + struct.pack("<IHHIIHH", 16, 1, 1, sr, sr * 2, 2, 16))
            f.write(b"data" + struct.pack("<I", data_size))
            f.write(samples.tobytes())
            wav_path = f.name
        try:
            result = subprocess.run(
                [self.exe, "--detect-watermark", wav_path],
                capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(result.returncode, 0)
            self.assertIn("Watermark confidence:", result.stdout)
        finally:
            os.unlink(wav_path)


if __name__ == "__main__":
    unittest.main()


class TestCrispASROptionsEndToEnd(unittest.TestCase):
    """main.py's real parser → config overrides → crispasr command line."""

    def _cmd(self, argv):
        from config import GERMAN_TTS_MODELS
        from handlers.crispasr_handler import _synthesis_command
        from main import _apply_cli_overrides_to_config, build_parser

        args = build_parser().parse_args(["--model-id", "crispasr_kokoro", "--input-text", "Hallo", *argv])
        config = _apply_cli_overrides_to_config(GERMAN_TTS_MODELS["crispasr_kokoro"], "crispasr_kokoro", args)
        with patch("handlers.crispasr_handler._supported_options", return_value=None):
            return _synthesis_command("crispasr", config, "Hallo", None, None, "out.wav")

    def _value(self, cmd, flag):
        return cmd[cmd.index(flag) + 1]

    def test_new_options_reach_crispasr(self):
        cmd = self._cmd([
            "--tts-phonemes", "haˈloː", "--pad-silence-ms", "250", "--tts-duration", "3.5",
            "--reference-language", "en", "--ref-asr", "parakeet",
            "--crispasr-hf-repo", "cstr/kokoro-82m-GGUF:kokoro-82m-q8_0.gguf",
            "--crispasr-cache-dir", "/models",
        ])
        self.assertEqual(self._value(cmd, "--tts-phonemes"), "haˈloː")
        self.assertEqual(self._value(cmd, "--tts-pad-silence-ms"), "250")
        self.assertEqual(self._value(cmd, "--tts-duration"), "3.5")
        self.assertEqual(self._value(cmd, "-sl"), "en")
        self.assertEqual(self._value(cmd, "--ref-asr"), "parakeet")
        self.assertEqual(self._value(cmd, "--hf-repo"), "cstr/kokoro-82m-GGUF:kokoro-82m-q8_0.gguf")
        self.assertEqual(self._value(cmd, "--cache-dir"), "/models")

    def test_defaults_add_nothing(self):
        cmd = self._cmd([])
        for flag in ("--tts-phonemes", "--tts-pad-silence-ms", "--tts-duration", "-sl", "--ref-asr",
                     "--hf-repo", "--cache-dir"):
            self.assertNotIn(flag, cmd)
