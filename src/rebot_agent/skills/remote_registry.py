"""Remote Skill Registry (Skill Hub) client supporting HTTP(S) registries and local file catalogs.

Protocol specification: `docs/skill_registry_protocol.md`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

import httpx
from pydantic import BaseModel, Field

from rebot_agent.core.config import AppConfig
from rebot_agent.core.secrets import SecretStore
from rebot_agent.skills.package_manager import SkillPackageManager
from rebot_agent.skills.registry import SkillRegistry


class RemoteSkillEntry(BaseModel):
    skill_id: str
    name: str
    version: str
    description: str
    author: str = "community"
    category: str = "manipulation"
    implementation_mode: str = "mock"  # mock | hardware | hybrid
    safety_level: str = "low_risk"
    tags: list[str] = Field(default_factory=list)
    trigger_keywords: list[str] = Field(default_factory=list)
    supported_models: list[str] = Field(default_factory=lambda: ["B601-DM", "B601-RS", "mock"])
    download_url: str
    sha256: str = ""
    min_framework_version: str = "0.1.0"


class RemoteSkillRegistryClient:
    """Connects to an HTTP(S) Skill Hub server or a local index.json catalog."""

    def __init__(
        self,
        config: AppConfig,
        secrets: SecretStore,
        registry: SkillRegistry,
        package_manager: SkillPackageManager,
        *,
        root_dir: Path | None = None,
    ) -> None:
        self._config = config
        self._secrets = secrets
        self._registry = registry
        self._pm = package_manager
        self._root_dir = root_dir or Path.cwd()
        self._registry_url = config.skills.registry_url
        self._publish_url = config.skills.registry_publish_url

    @property
    def registry_url(self) -> str:
        return self._registry_url

    @property
    def publish_url(self) -> str:
        return self._publish_url

    def update_config(
        self,
        *,
        registry_url: str | None = None,
        publish_url: str | None = None,
        api_token: str | None = None,
    ) -> dict[str, Any]:
        if registry_url is not None:
            self._registry_url = registry_url.strip()
            self._config.skills.registry_url = self._registry_url
        if publish_url is not None:
            self._publish_url = publish_url.strip()
            self._config.skills.registry_publish_url = self._publish_url
        if api_token is not None and api_token.strip():
            self._secrets.set_secret(self._config.skills.registry_api_key_ref, api_token.strip())
        return self.config_summary()

    def config_summary(self) -> dict[str, Any]:
        ref = self._config.skills.registry_api_key_ref
        return {
            "registry_url": self._registry_url,
            "publish_url": self._publish_url,
            "allow_remote_install": self._config.skills.allow_remote_install,
            "allow_upload_install": self._config.skills.allow_upload_install,
            "has_token": self._secrets.has_secret(ref),
            "token_masked": self._secrets.get_masked(ref),
        }

    def _headers(self) -> dict[str, str]:
        token = self._secrets.get_secret(self._config.skills.registry_api_key_ref)
        return {"Authorization": f"Bearer {token}"} if token else {}

    def _is_http(self, url: str) -> bool:
        return url.startswith(("http://", "https://"))

    def _resolve_local_path(self, raw_path: str) -> Path:
        clean = raw_path.removeprefix("file://")
        p = Path(clean)
        return p if p.is_absolute() else (self._root_dir / p)

    async def fetch_catalog(self) -> dict[str, Any]:
        """Fetch remote (or local sample) skill index and annotate install status."""
        if not self._registry_url:
            return {
                "registry_url": "",
                "source_type": "unconfigured",
                "skills": [],
                "message": "尚未配置远端技能服务器地址。",
            }

        if self._is_http(self._registry_url):
            async with httpx.AsyncClient(timeout=10.0) as client:
                resp = await client.get(self._registry_url, headers=self._headers())
                resp.raise_for_status()
                raw = resp.json()
            source_type = "http_server"
        else:
            index_path = self._resolve_local_path(self._registry_url)
            if not index_path.exists():
                return {
                    "registry_url": self._registry_url,
                    "source_type": "local_catalog",
                    "skills": [],
                    "message": f"本地目录文件不存在: {index_path}",
                }
            raw = json.loads(index_path.read_text(encoding="utf-8"))
            source_type = "local_catalog"

        entries_raw = raw.get("skills", []) if isinstance(raw, dict) else []
        annotated: list[dict[str, Any]] = []
        for item in entries_raw:
            entry = RemoteSkillEntry.model_validate(item)
            existing = self._registry.get(entry.skill_id)
            inst_manifest = self._registry.get_manifest(entry.skill_id) if existing else None
            annotated.append(
                {
                    **entry.model_dump(),
                    "installed": inst_manifest is not None and inst_manifest.origin != "builtin",
                    "overrides_builtin": inst_manifest is not None and inst_manifest.origin == "builtin",
                    "installed_version": inst_manifest.version if inst_manifest else None,
                    "update_available": (
                        inst_manifest is not None
                        and inst_manifest.origin != "builtin"
                        and inst_manifest.version != entry.version
                    ),
                }
            )
        return {
            "registry_name": raw.get("registry_name", "ReBot Skill Hub") if isinstance(raw, dict) else "Skill Hub",
            "registry_url": self._registry_url,
            "source_type": source_type,
            "skills": annotated,
        }

    async def install_from_remote(self, skill_id: str, *, allow_override: bool = True) -> dict[str, Any]:
        """Download a skill .zip from the configured catalog, verify SHA-256, audit AST, and hot-install."""
        if not self._config.skills.allow_remote_install:
            raise PermissionError("Remote skill installation is disabled by configuration.")

        catalog = await self.fetch_catalog()
        match = next((s for s in catalog["skills"] if s["skill_id"] == skill_id), None)
        if match is None:
            raise KeyError(f"Skill '{skill_id}' not found in registry catalog '{self._registry_url}'.")

        entry = RemoteSkillEntry.model_validate(match)
        dl_url = entry.download_url

        if self._is_http(dl_url) or self._is_http(self._registry_url):
            resolved_url = dl_url if self._is_http(dl_url) else urljoin(self._registry_url, dl_url)
            async with httpx.AsyncClient(timeout=30.0) as client:
                resp = await client.get(resolved_url, headers=self._headers())
                resp.raise_for_status()
                zip_bytes = resp.content
        else:
            index_dir = self._resolve_local_path(self._registry_url).parent
            pkg_path = Path(dl_url) if Path(dl_url).is_absolute() else (index_dir / dl_url)
            if not pkg_path.exists():
                raise FileNotFoundError(f"Catalog package file not found: {pkg_path}")
            zip_bytes = pkg_path.read_bytes()
            resolved_url = str(pkg_path)

        return self._pm.install_from_zip_bytes(
            zip_bytes,
            origin="remote",
            source_url=resolved_url,
            expected_sha256=entry.sha256 or None,
            allow_override=allow_override,
        )

    async def publish_installed_skill(self, skill_id: str) -> dict[str, Any]:
        """Upload an installed skill .zip package to the configured remote Skill Hub server."""
        if not self._publish_url:
            raise RuntimeError(
                "尚未配置远端发布接口 `skills.registry_publish_url`。"
                "请先在配置或 Web 技能商店设置中填写服务器发布地址（规范见 docs/skill_registry_protocol.md），"
                "或先点击“导出 .zip”离线分享技能包。"
            )
        zip_bytes, filename = self._pm.export_installed_zip(skill_id)
        manifest = self._registry.get_manifest(skill_id)
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(
                self._publish_url,
                headers=self._headers(),
                files={"package": (filename, zip_bytes, "application/zip")},
                data={
                    "skill_id": manifest.skill_id,
                    "version": manifest.version,
                    "name": manifest.name,
                    "description": manifest.description,
                },
            )
            resp.raise_for_status()
            return {"ok": True, "filename": filename, "server_response": resp.json()}
