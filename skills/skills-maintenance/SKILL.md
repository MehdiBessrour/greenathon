---
name: skills-maintenance
description: Keep the personal skills in ~/.claude/skills up to date and versioned - list, check (frontmatter, sources, no secrets), refresh reference files from the source project, bump version with a changelog line, backup. Use whenever a project teaches something new that belongs in an existing skill, when the user says "update the skills", or before creating a new skill.
version: 1.0.1
updated: 2026-12-06
---

# Skills maintenance

Skills managed here: `edge-seg-raspberry-pi5`, `embedded-runtime-tuning`, `yolo-structured-pruning`,
`foundation-teacher-student-seg`, `hackathon-ml-delivery` (+ this one).

## How to update a skill (procedure)
1. `python3 ~/.claude/skills/skills-maintenance/scripts/update_skill.py backup`
2. Edit the skill's `SKILL.md` (keep it short; details go in `references/`). Only MEASURED values, with their source
   (file, script, date). Replace an outdated number instead of keeping two; the old one stays in `CHANGELOG.md`.
3. If the source scripts changed: `update_skill.py refresh <skill>` (paths in `sources.json`; edit that file if the project moved).
4. `update_skill.py bump <skill> patch|minor|major "what changed"` (patch = fix/number, minor = new technique, major = rewrite).
5. `update_skill.py check` must print OK for every skill (frontmatter name = folder, sources exist, no secrets).
6. Tell the user what changed (one line per skill).

## When to create a new skill instead
A new, reusable technique that would be triggered by different requests (different description) -> new folder with
`SKILL.md` (frontmatter: name, description, version, updated), `CHANGELOG.md`, `references/`, and an entry in `sources.json`.

## Never
Put credentials, SSH private keys, tokens, n8n encryption keys, or dataset images in a skill.
