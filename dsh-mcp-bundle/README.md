# DeepSeek Harness bundle (template)

This directory is a configuration-only DeepSeek Harness bundle: it mounts the
`laya-mcp` stdio server through the harness's own MCP client, so the harness owns
the process lifecycle.

**It ships as a template, not a ready-to-install bundle.** The two paths in
`cordis.patch.yml` are placeholders because they differ on every machine:

| Placeholder | Replace with |
|---|---|
| `<absolute path to the Python that can import laya_mcp>` | The interpreter of the virtualenv where `laya-mcp` is installed, e.g. `C:\Users\you\.venv-laya\Scripts\python.exe` or `/home/you/.venv-laya/bin/python`. Use the real interpreter executable, not an `npx`/console-script shim. |
| `<absolute path to the local Laya model snapshot>` | A directory holding a local Laya checkpoint snapshot. With it, startup reads local files and makes no Hub request; without it, Laya would download and re-verify the checkpoint. |

The placeholders are deliberately invalid paths rather than defaults so a
bundle installed without editing fails at startup with a missing-executable
error instead of silently running a different interpreter or model on another
machine.

## Install

1. Install the Python package (`pip install 'laya-mcp[mcp]'`).
2. Edit the two placeholder values in `cordis.patch.yml`.
3. Add this directory as a bundle to the profile, for example with the local
   path:

   ```sh
   dsh plugin --profile <profile> add /absolute/path/to/laya-mcp/dsh-mcp-bundle
   ```

## Why the interpreter is named directly

The MCP stdio transport spawns with `shell: false`. On Windows the `npx` and
`laya-mcp` console-script shims are `.cmd` files, which cannot be executed that
way (`spawn("npx", {shell:false})` is ENOENT and `spawn("npx.cmd", ...)` is
EINVAL). A real interpreter executable avoids the problem entirely, and naming
it removes the launcher's search for a Python that can import `laya_mcp` — on a
machine where `python` on PATH is the Microsoft Store stub, that search
legitimately fails.

## Why `--sidecar`

This row is a thin stdio proxy to a warm sidecar at `http://127.0.0.1:8787`; run
`laya-mcp serve` (or let the sibling `laya` plugin start one). `--filter` drops
the tools the plugin renders itself, leaving `laya_noul`, `laya_choice` and
`laya_score`. Remove the `--sidecar` flag and the model options below it if you
want this bundle to host the model itself; the options are currently unused
while the sidecar is configured.

The bundle passes `--model-root` so that a self-hosted fallback does not reach
the Hub, and `--sidecar` so that the usual path shares one resident checkpoint
with the plugin. The detailed reasoning is in the comments at the top of
`cordis.patch.yml`.
