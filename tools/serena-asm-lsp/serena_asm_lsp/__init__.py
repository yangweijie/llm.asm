"""Serena / solidlsp adapter exposing asm-lsp as the ``asm`` language server.

Install into the Serena environment::

    uv pip install --python ~/.local/share/uv/tools/serena-agent/bin/python -e tools/serena-asm-lsp

then add ``asm`` to ``language_servers`` in ``.serena/project.yml``.
"""

from __future__ import annotations

import logging
import os
import shutil

from solidlsp.ls import SolidLanguageServer
from solidlsp.ls_config import ExternalLanguageServerId, FilenameMatcher, LanguageServerConfig, LanguageServerRegistry
from solidlsp.lsp_protocol_handler.server import ProcessLaunchInfo
from solidlsp.settings import SolidLSPSettings

log = logging.getLogger(__name__)


def _find_asm_lsp() -> str:
    env = os.environ.get("ASM_LSP_BIN")
    if env:
        return env
    path = shutil.which("asm-lsp")
    if path:
        return path
    cargo = os.path.expanduser("~/.cargo/bin/asm-lsp")
    if os.path.isfile(cargo):
        return cargo
    raise RuntimeError("asm-lsp not found; install it or set ASM_LSP_BIN")


class AsmLanguageServer(SolidLanguageServer):
    """SolidLanguageServer wrapper around the ``asm-lsp`` Rust LSP server."""

    def __init__(self, config: LanguageServerConfig, repository_root_path: str, solidlsp_settings: SolidLSPSettings):
        binary = (solidlsp_settings.get_ls_specific_settings(config.ls_id) or {}).get("binary") or _find_asm_lsp()
        process_launch_info = ProcessLaunchInfo(cmd=[binary], cwd=repository_root_path)
        super().__init__(
            config,
            repository_root_path,
            process_launch_info=process_launch_info,
            language_id="asm",
            solidlsp_settings=solidlsp_settings,
        )

    def _create_base_initialize_params(self) -> dict:
        return {
            "locale": "en",
            "capabilities": {
                "textDocument": {
                    "synchronization": {"didSave": True, "dynamicRegistration": True},
                    "documentSymbol": {"dynamicRegistration": True, "hierarchicalDocumentSymbolSupport": True},
                    "definition": {"dynamicRegistration": True},
                    "references": {"dynamicRegistration": True},
                    "hover": {"dynamicRegistration": True, "contentFormat": ["markdown", "plaintext"]},
                    "completion": {"dynamicRegistration": True},
                },
                "workspace": {"workspaceFolders": True, "symbol": {"dynamicRegistration": True}},
            },
        }

    def _start_server(self) -> None:
        def do_nothing(params: dict) -> None:
            pass

        self.server.on_notification("window/showMessage", do_nothing)
        self.server.on_notification("window/logMessage", do_nothing)
        self.server.on_notification("textDocument/publishDiagnostics", do_nothing)

        log.info("Starting asm-lsp server process")
        self.server.start()
        init_response = self.server.send.initialize(self._create_initialize_params())
        log.debug("asm-lsp initialize response: %s", init_response)
        self.server.notify.initialized({})
        log.info("asm-lsp initialization complete")


def register() -> None:
    """Register ``asm`` with solidlsp's LanguageServerRegistry (entry point)."""
    LanguageServerRegistry.get_instance().register(
        ExternalLanguageServerId(
            "asm",
            FilenameMatcher(".S", ".s", ".asm", case_sensitive=True),
            AsmLanguageServer,
            priority=2,
        ),
        allow_override=True,
    )
