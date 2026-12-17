"""Unit tests for secure secret resolution and strategic Flash/Pro model routing."""

from __future__ import annotations

from pathlib import Path

import pytest

from kaze_triage_agent.agent import build_kaze_app
from kaze_triage_agent.config.secrets import SecretProvider, SecretResolutionError
from kaze_triage_agent.config.settings import KazeSettings
from kaze_triage_agent.memory.memory_store import PersistentMemoryStore


class _FakeSecretManagerClient:
    def __init__(self, secrets: dict[str, str]) -> None:
        self._secrets = secrets
        self.calls: list[tuple[str, str, str]] = []

    def access_secret(self, project_id: str, secret_id: str, version: str = "latest") -> str:
        self.calls.append((project_id, secret_id, version))
        return self._secrets[secret_id]


def test_secret_provider_uses_gcp_secret_manager_when_configured() -> None:
    cfg = KazeSettings(
        KAZE_SECRET_BACKEND="gcp_secret_manager",
        GOOGLE_CLOUD_PROJECT="sandbox-proj-123",
        KAZE_GEMINI_API_KEY_SECRET_ID="kaze-gemini-key",
    )
    fake_client = _FakeSecretManagerClient({"kaze-gemini-key": "resolved-from-sm"})
    provider = SecretProvider(settings=cfg, gcp_client=fake_client)

    val = provider.get_secret("GOOGLE_API_KEY", secret_id="kaze-gemini-key")
    assert val == "resolved-from-sm"
    assert fake_client.calls == [("sandbox-proj-123", "kaze-gemini-key", "latest")]


def test_secret_provider_rejects_placeholder_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "your-gemini-api-key-here")
    cfg = KazeSettings(KAZE_SECRET_BACKEND="env")
    provider = SecretProvider(settings=cfg)

    with pytest.raises(SecretResolutionError):
        provider.get_secret("GOOGLE_API_KEY", required=True)


def test_strategic_model_routing_and_app_configurations(tmp_path: Path) -> None:
    cfg = KazeSettings(
        KAZE_FLASH_MODEL="gemini-3.5-flash-lite",
        KAZE_PRO_MODEL="gemini-3.8-flash",
        KAZE_MEMORY_DB_PATH=tmp_path / "mem.db",
        KAZE_COMPACTION_INTERVAL=5,
        KAZE_COMPACTION_OVERLAP_SIZE=2,
    )
    adk_app, coordinator = build_kaze_app(
        settings=cfg,
        include_mcp=False,
        memory_store=PersistentMemoryStore(db_path=tmp_path / "mem.db"),
    )

    assert coordinator.model == "gemini-3.5-flash-lite"
    sub_models = {agent.name: agent.model for agent in coordinator.sub_agents}
    assert sub_models["symptom_intake_specialist"] == "gemini-3.5-flash-lite"
    assert sub_models["guideline_triage_reasoner"] == "gemini-3.8-flash"
    assert sub_models["care_action_executor"] == "gemini-3.5-flash-lite"

    assert adk_app.resumability_config is not None
    assert adk_app.resumability_config.is_resumable is True
    assert adk_app.events_compaction_config is not None
    assert adk_app.events_compaction_config.compaction_interval == 5
    assert adk_app.events_compaction_config.overlap_size == 2
    assert len(adk_app.plugins) == 3
