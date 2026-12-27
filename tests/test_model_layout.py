"""Tests for Hugging Face subfolder layout detection."""

from pathlib import Path

import huggingface_hub
import pytest

from wyoming_onnx_asr.__main__ import _ensure_hf_layout, _repo_has_subfolder


def test_root_layout_repo_skips_subfolder_hack(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_path = tmp_path / "istupakov_canary-180m-flash-onnx"

    class FakeApi:
        def list_repo_files(self, repo_id: str) -> list[str]:
            assert repo_id == "istupakov/canary-180m-flash-onnx"
            return [
                "config.json",
                "encoder-model.int8.onnx",
                "decoder-model.int8.onnx",
                "vocab.txt",
            ]

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)

    def no_download(**kwargs):
        raise AssertionError("snapshot_download should not be called")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", no_download)

    assert not _repo_has_subfolder(
        "istupakov/canary-180m-flash-onnx", str(model_path), "int8"
    )
    _ensure_hf_layout("istupakov/canary-180m-flash-onnx", str(model_path), "int8")
    assert not model_path.exists()


def test_existing_root_snapshot_skips_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_path = tmp_path / "model"
    model_path.mkdir()
    (model_path / "config.json").write_text("{}", encoding="utf-8")

    class FailingApi:
        def list_repo_files(self, repo_id: str) -> list[str]:
            raise AssertionError("network lookup should not be needed")

    monkeypatch.setattr(huggingface_hub, "HfApi", FailingApi)

    assert not _repo_has_subfolder(
        "istupakov/canary-1b-flash-onnx", str(model_path), "int8"
    )


def test_subfolder_layout_is_exposed_at_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_path = tmp_path / "Olicorne_parakeet-tdt-0.6b-v3-ultra-onnx"

    class FakeApi:
        def list_repo_files(self, repo_id: str) -> list[str]:
            return [
                "config.json",
                "int8/encoder-model.int8.onnx",
                "int8/decoder_joint-model.int8.onnx",
            ]

    def fake_download(
        *, repo_id: str, local_dir: str, allow_patterns: list[str]
    ) -> str:
        assert repo_id == "Olicorne/parakeet-tdt-0.6b-v3-ultra-onnx"
        assert "int8/*" in allow_patterns
        dst = Path(local_dir)
        (dst / "int8").mkdir(parents=True)
        (dst / "config.json").write_text("{}", encoding="utf-8")
        (dst / "int8" / "encoder-model.int8.onnx").write_bytes(b"encoder")
        (dst / "int8" / "decoder_joint-model.int8.onnx").write_bytes(b"decoder")
        return local_dir

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_download)

    _ensure_hf_layout(
        "Olicorne/parakeet-tdt-0.6b-v3-ultra-onnx", str(model_path), "int8"
    )

    assert (model_path / "encoder-model.int8.onnx").read_bytes() == b"encoder"
    assert (model_path / "decoder_joint-model.int8.onnx").read_bytes() == b"decoder"
