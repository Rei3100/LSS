# Renaming the repository and display name

1. The owner renames the repository on GitHub and updates the fetch and push remote URLs in each clone. Update `DEVENV_GITHUB_REPOSITORY` and, if the checkout moves, `DEVENV_REPO_ROOT` in the trusted publication configuration before resuming publication. Recheck the single required Actions check, `result`, and the publishing configuration.
2. Change `displayName` in `product.json` and rebuild the application. The Tauri product name and main window title, React brand and deployment shortcut take their name from that file.
3. Deploy the rebuilt version through the approved release route. Once the new Start menu shortcut works, retire the old shortcut with the owner's authorization.

Retain `local.audio-next`, the state and deployment roots, the product's `AN_` environment variable names, and `audio-next.exe` across a display-name change. Use `DEVENV_` names for development environment settings. The gates continue to read the former `LSS_` names during the transition described in `gates/ENTRY_POINTS.md`.

## Account and repository preflight

Plan changes to the developer display identity, hosting account identifier, repository slug and product display name separately. If the owner chooses to keep the existing account and repository, preserve the development history. Check that history, the remotes, the protection rules and the publishing configuration before the authorized change and verify them again afterwards.
