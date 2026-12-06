# Fixtures

`fixtures.toml` lists the shared test portraits with source, license, attribution and tags. `cargo xtask fetch-fixtures` downloads them into `cache/` (git-ignored) and checks them against the SHA-256 pins in `fixtures.lock`.

- **Shared set:** 30 Wikimedia Commons images (26 CC0 Unsplash uploads, 4 CC BY / CC BY-SA). They're fetched as Wikimedia's standard thumbnails, at most 3840 px wide; automated full-size downloads are rate-limited. That's enough for analysis and effect tests.
- **Full-resolution and RAW cases (24–50 MP):** put your own photos in `private/` (git-ignored). They're used only for local performance and exploratory runs, and never leave your machines.
- **Tags** were inferred from titles. They're reviewed at the M0 gate, and coverage gaps are tracked in `docs/test-plan.md`.

To add a fixture, add a `[[fixture]]` entry with a standard-size thumbnail URL from the Commons imageinfo API (`iiurlwidth` set to 3840, 1920, 1280 …), then run `cargo xtask fetch-fixtures` to pin it.
