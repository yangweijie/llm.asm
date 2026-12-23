# serena-asm-lsp

Serena / solidlsp adapter registering [`asm-lsp`](https://github.com/bergercookie/asm-lsp)
as the `asm` language server for `.S`, `.s`, `.asm` sources (arm64 GAS in this repo).

## Install

1. Install `asm-lsp` (`cargo install asm-lsp`, or ensure `~/.cargo/bin/asm-lsp` is on PATH;
   override with `ASM_LSP_BIN`).
2. Install this adapter into the Serena Python environment:

```sh
uv pip install --python ~/.local/share/uv/tools/serena-agent/bin/python \
  --no-deps -e tools/serena-asm-lsp
```

3. `.serena/project.yml` already lists `asm` in `language_servers`; restart the
   Serena MCP server to load the entry point.

## Project config

Root `.asm-lsp.toml` selects `assembler = "gas"`, `instruction_set = "arm64"` and
disables compiler diagnostics (Darwin `.S` files need clang `-Wa,-defsym,DARWIN=1`
and local `.include` files). Symbol, hover, definition, and reference features
work across all assembly sources.
