"""Config-driven MCP server discovery without modifying core orchestration code."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

MCPMode = Literal["read", "verify", "write"]
_ALLOWED_SCHEMES = ("http://", "https://", "stdio://", "mock://")


class MCPToolSpec(BaseModel):
    """Metadata describing one tool exposed by an MCP server."""

    model_config = ConfigDict(str_strip_whitespace=True)

    name: str = Field(..., min_length=1, max_length=120)
    description: str = Field(..., min_length=1, max_length=500)
    mode: MCPMode = "verify"
    read_only: bool = True


class MCPServerConfig(BaseModel):
    """Validated config entry for a single external or mock MCP server."""

    model_config = ConfigDict(str_strip_whitespace=True)

    name: str = Field(..., min_length=1, max_length=120)
    endpoint: str = Field(..., min_length=1, max_length=500)
    enabled: bool = True
    timeout_sec: float = Field(default=2.0, gt=0.0, le=30.0, allow_inf_nan=False)
    allowed_modes: list[MCPMode] = Field(default_factory=lambda: ["read", "verify"])
    tools: list[MCPToolSpec] = Field(default_factory=list)

    @field_validator("endpoint")
    @classmethod
    def validate_endpoint_scheme(cls, value: str) -> str:
        if not value.startswith(_ALLOWED_SCHEMES):
            raise ValueError(
                f"Endpoint must start with one of {_ALLOWED_SCHEMES}, got {value!r}."
            )
        return value


class MCPRegistry:
    """Loads and resolves MCP tools strictly from JSON configuration."""

    def __init__(self, servers: list[MCPServerConfig] | None = None) -> None:
        self._servers: dict[str, MCPServerConfig] = {}
        for server in servers or []:
            self.register_server(server)

    @classmethod
    def from_config_dict(cls, data: dict[str, Any]) -> MCPRegistry:
        raw_servers = data.get("servers", [])
        if not isinstance(raw_servers, list):
            raise TypeError("MCP config 'servers' field must be a list.")
        configs = [MCPServerConfig.model_validate(item) for item in raw_servers]
        return cls(configs)

    @classmethod
    def from_json_file(cls, path: str | Path) -> MCPRegistry:
        content = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(content, dict):
            raise TypeError("MCP config file root must be a JSON object.")
        return cls.from_config_dict(content)

    def register_server(self, config: MCPServerConfig) -> None:
        if config.name in self._servers:
            raise ValueError(f"MCP server '{config.name}' is already registered.")
        self._servers[config.name] = config

    def get_server(self, name: str) -> MCPServerConfig | None:
        return self._servers.get(name)

    def list_enabled_servers(self) -> list[MCPServerConfig]:
        return [cfg for cfg in self._servers.values() if cfg.enabled]

    def list_tools(self, *, mode: MCPMode | None = None) -> list[MCPToolSpec]:
        tools: list[MCPToolSpec] = []
        for server in self.list_enabled_servers():
            for tool in server.tools:
                if tool.mode not in server.allowed_modes:
                    continue
                if mode is None or tool.mode == mode:
                    tools.append(tool)
        return tools

    def resolve_tool(self, tool_name: str) -> tuple[MCPServerConfig, MCPToolSpec] | None:
        """Resolve an enabled, mode-permitted tool by name."""
        for server in self.list_enabled_servers():
            for tool in server.tools:
                if tool.name == tool_name:
                    if tool.mode not in server.allowed_modes:
                        return None
                    return server, tool
        return None