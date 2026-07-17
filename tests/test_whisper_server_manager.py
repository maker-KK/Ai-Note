from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

from services.transcription.profiles import get_profile
from services.transcription.server_manager import ServerLaunchSpec, WhisperServerManager


class _FakeProcess:
    def __init__(self) -> None:
        self.pid = 4321
        self.returncode: int | None = None
        self.terminated = False
        self.killed = False

    def poll(self) -> int | None:
        return self.returncode

    def terminate(self) -> None:
        self.terminated = True
        self.returncode = 0

    def wait(self, timeout: float | None = None) -> int:
        if self.returncode is None:
            raise subprocess.TimeoutExpired("whisper-server", timeout)
        return self.returncode

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9


class _PopenFactory:
    def __init__(self, process: _FakeProcess | None = None) -> None:
        self.process = process or _FakeProcess()
        self.calls: list[tuple[list[str], dict[str, object]]] = []

    def __call__(self, command: list[str], **kwargs: object) -> _FakeProcess:
        self.calls.append((command, kwargs))
        return self.process


class _StubbornProcess(_FakeProcess):
    def terminate(self) -> None:
        self.terminated = True


class WhisperServerManagerTests(unittest.TestCase):
    def _runtime_files(self, root_path: Path) -> tuple[Path, Path, Path]:
        executable = root_path / "build with spaces" / "whisper-server.exe"
        model = root_path / "models with spaces" / "model.bin"
        vad = root_path / "models with spaces" / "vad.bin"
        for path in (executable, model, vad):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"x")
        return executable, model, vad

    def test_constructor_has_no_process_side_effect(self) -> None:
        popen = _PopenFactory()
        manager = WhisperServerManager(
            host="127.0.0.1",
            port=8766,
            start_timeout_sec=3,
            stop_timeout_sec=2,
            log_path=Path("server.log"),
            popen=popen,
            health_check=lambda _: True,
        )

        self.assertEqual(popen.calls, [])
        self.assertEqual(manager.status()["state"], "stopped")

    def test_start_is_localhost_only_and_uses_safe_windows_process_flags(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            executable, model, vad = self._runtime_files(root_path)
            popen = _PopenFactory()
            health_calls: list[str] = []

            def health_check(url: str) -> bool:
                health_calls.append(url)
                return len(health_calls) >= 2

            manager = WhisperServerManager(
                host="127.0.0.1",
                port=8766,
                start_timeout_sec=3,
                stop_timeout_sec=2,
                log_path=root_path / "logs" / "server.log",
                popen=popen,
                health_check=health_check,
                sleeper=lambda _: None,
            )
            spec = ServerLaunchSpec(
                backend="whisper_cpp_vulkan",
                executable=executable,
                model=model,
                vad_model=vad,
                threads=16,
                flash_attn=True,
                profile=get_profile("balanced"),
            )

            cold_start = manager.ensure_running(spec)

            command, kwargs = popen.calls[0]
            self.assertTrue(cold_start)
            self.assertEqual(command[command.index("--host") + 1], "127.0.0.1")
            self.assertEqual(command[command.index("--port") + 1], "8766")
            self.assertEqual(command[command.index("--model") + 1], str(model.resolve()))
            self.assertIn("--flash-attn", command)
            self.assertIn("--vad", command)
            self.assertIs(kwargs["shell"], False)
            self.assertEqual(kwargs["creationflags"], getattr(subprocess, "CREATE_NO_WINDOW", 0))
            self.assertEqual(manager.status()["state"], "ready")
            self.assertFalse(manager.ensure_running(spec))
            self.assertEqual(len(popen.calls), 1)

            manager.stop()
            self.assertTrue(popen.process.terminated)
            self.assertEqual(manager.status()["state"], "stopped")

    def test_changed_model_restarts_the_server(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            executable, model, vad = self._runtime_files(root_path)
            quality_model = root_path / "models with spaces" / "quality.bin"
            quality_model.write_bytes(b"x")
            processes = [_FakeProcess(), _FakeProcess()]
            calls: list[list[str]] = []

            def popen(command: list[str], **_: object) -> _FakeProcess:
                calls.append(command)
                return processes[len(calls) - 1]

            manager = WhisperServerManager(
                host="127.0.0.1",
                port=8766,
                start_timeout_sec=1,
                stop_timeout_sec=1,
                log_path=root_path / "server.log",
                popen=popen,
                health_check=lambda _: True,
            )
            balanced = ServerLaunchSpec(
                backend="whisper_cpp_vulkan",
                executable=executable,
                model=model,
                vad_model=vad,
                threads=16,
                flash_attn=True,
                profile=get_profile("balanced"),
            )
            quality = ServerLaunchSpec(
                backend="whisper_cpp_vulkan",
                executable=executable,
                model=quality_model,
                vad_model=vad,
                threads=16,
                flash_attn=True,
                profile=get_profile("quality"),
            )

            manager.ensure_running(balanced)
            manager.ensure_running(quality)

            self.assertEqual(len(calls), 2)
            self.assertTrue(processes[0].terminated)
            self.assertEqual(manager.status()["model"], quality_model.name)
            manager.stop()

    def test_external_process_exit_is_cleaned_before_restart(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            executable, model, vad = self._runtime_files(root_path)
            processes = [_FakeProcess(), _FakeProcess()]
            calls = 0

            def popen(*_: object, **__: object) -> _FakeProcess:
                nonlocal calls
                process = processes[calls]
                calls += 1
                return process

            manager = WhisperServerManager(
                host="127.0.0.1",
                port=8766,
                start_timeout_sec=1,
                stop_timeout_sec=1,
                log_path=root_path / "server.log",
                popen=popen,
                health_check=lambda _: True,
            )
            spec = ServerLaunchSpec(
                backend="whisper_cpp_cpu",
                executable=executable,
                model=model,
                vad_model=vad,
                threads=8,
                flash_attn=False,
                profile=get_profile("balanced"),
            )
            manager.ensure_running(spec)
            processes[0].returncode = -9

            self.assertTrue(manager.ensure_running(spec))
            self.assertEqual(calls, 2)
            self.assertTrue(manager.status()["server_running"])
            manager.stop()

    def test_stop_kills_process_after_graceful_timeout(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            executable, model, vad = self._runtime_files(root_path)
            process = _StubbornProcess()
            manager = WhisperServerManager(
                host="127.0.0.1",
                port=8766,
                start_timeout_sec=1,
                stop_timeout_sec=0.1,
                log_path=root_path / "server.log",
                popen=_PopenFactory(process),
                health_check=lambda _: True,
            )
            manager.ensure_running(
                ServerLaunchSpec(
                    backend="whisper_cpp_cpu",
                    executable=executable,
                    model=model,
                    vad_model=vad,
                    threads=8,
                    flash_attn=False,
                    profile=get_profile("balanced"),
                )
            )

            manager.stop()

            self.assertTrue(process.terminated)
            self.assertTrue(process.killed)


if __name__ == "__main__":
    unittest.main()
