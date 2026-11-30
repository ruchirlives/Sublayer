---
name: deploy-sublayer
description: Rebuild Sublayer, bundle the Windows NSIS installer (with open-source Autodesk Aurora), push commits to GitHub, and upload the updated installer to the GitHub release. Use when the user asks to rebuild, rebundle, deploy, or publish a new Sublayer build/release.
---

# Deploy Sublayer

Follow these steps in order to safely rebuild, rebundle, commit/push, and publish the Windows installer for Sublayer.

## 1. Pre-flight Cleanup (Avoid Locked Exe & Aurora Staged-Resource Issues)

1. Stop any running desktop instances that could lock `I:\AI\Sublayer\build\debug\Sublayer.exe`:
   ```powershell
   Get-Process | Where-Object { $_.ProcessName -match 'sublayer|tauri-app' } | Stop-Process -Force -ErrorAction SilentlyContinue
   ```
2. Remove any stale `src-tauri\staged-aurora` folder (if a previous bundle was interrupted, a non-empty regular directory causes `cmd /c rmdir` in `bundle-windows.ps1` to fail):
   ```powershell
   if (Test-Path "src-tauri\staged-aurora") { Remove-Item "src-tauri\staged-aurora" -Recurse -Force }
   ```
3. Verify `src-tauri\tauri.conf.json` does **not** contain a leftover `"staged-aurora/"` entry under `bundle.resources`. (`bundle-windows.ps1` injects it temporarily during bundling and restores the original file in its `finally` block; leaving it in `tauri.conf.json` breaks `scripts/build.ps1`.)

## 2. Rebuild Debug App & Bundle Windows Installer

Run the debug build first, then the NSIS installer bundle:

```powershell
.\scripts\build.ps1
if ($LASTEXITCODE -eq 0) { .\scripts\bundle-windows.ps1 }
```

- `build.ps1` builds the frontend and debug desktop binary (skipping `sublayer-mcp.exe` if the MCP server is currently held open by an IDE/client).
- `bundle-windows.ps1` stages open-source Autodesk Aurora (stripping proprietary `libmdl_*.dll`), builds `I:\AI\Sublayer\build\release\bundle\nsis\Sublayer_0.1.0_x64-setup.exe`, and cleans up `src-tauri\staged-aurora` and `src-tauri\tauri.conf.json`.

## 3. Post-Bundle Sanity Check

Before committing, confirm:
- `src-tauri\staged-aurora` does not exist in `git status -s`.
- `src-tauri\tauri.conf.json` does not contain `"staged-aurora/"`.

## 4. Commit, Push & Upload Release Asset

1. Stage and commit changes (if `git status --porcelain` is non-empty), then push to `origin/main`:
   ```powershell
   git add -A
   git commit -m "Rebuild and rebundle latest Sublayer app and installer"
   git push origin main
   ```
2. Upload the newly built installer to the `v0.1.0` GitHub release (replacing the previous asset with `--clobber`):
   ```powershell
   gh release upload v0.1.0 "I:\AI\Sublayer\build\release\bundle\nsis\Sublayer_0.1.0_x64-setup.exe" --clobber
   ```
