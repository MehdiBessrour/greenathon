#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
update_skill.py — mettre à jour les skills personnels (~/.claude/skills) de façon traçable.

  python3 update_skill.py list                                  état de chaque skill (version, date, fichiers de référence)
  python3 update_skill.py check                                 vérifie l'en-tête YAML, les références et l'absence de secrets
  python3 update_skill.py refresh [skill|all]                   recopie les fichiers de référence depuis sources.json
  python3 update_skill.py bump <skill> <patch|minor|major> "note"   nouvelle version + date du jour + ligne de CHANGELOG
  python3 update_skill.py backup                                archive ~/.claude/skills dans ~/.claude/skills_backups/

Règle : n'ajouter dans un skill que des valeurs MESURÉES (avec leur source) ; garder les anciennes valeurs dans le CHANGELOG.
"""
import datetime
import json
import os
import re
import shutil
import sys
import tarfile

ROOT = os.path.expanduser("~/.claude/skills")
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCES = json.load(open(os.path.join(HERE, "sources.json")))
SECRET = re.compile(r"(-----BEGIN [A-Z ]*PRIVATE KEY-----|ghp_[A-Za-z0-9]{20}|github_pat_|N8N_ENCRYPTION_KEY|sk-[A-Za-z0-9]{20})")


def skills():
    return sorted(d for d in os.listdir(ROOT) if os.path.isfile(os.path.join(ROOT, d, "SKILL.md")))


def front(path):
    s = open(path, encoding="utf-8").read()
    m = re.match(r"---\n(.*?)\n---\n", s, re.S)
    meta = dict(re.findall(r"^(\w[\w_]*):\s*(.*)$", m.group(1), re.M)) if m else {}
    return s, m, meta


def set_meta(path, **kv):
    s, m, meta = front(path)
    head = m.group(1)
    for k, v in kv.items():
        if re.search(r"^%s:" % k, head, re.M):
            head = re.sub(r"^%s:.*$" % k, "%s: %s" % (k, v), head, flags=re.M)
        else:
            head += "\n%s: %s" % (k, v)
    open(path, "w", encoding="utf-8").write("---\n" + head + "\n---\n" + s[m.end():])


def cmd_list():
    for d in skills():
        _, _, meta = front(os.path.join(ROOT, d, "SKILL.md"))
        refs = os.listdir(os.path.join(ROOT, d, "references")) if os.path.isdir(os.path.join(ROOT, d, "references")) else []
        print("%-32s v%-7s %s  (%d fichiers de référence)" % (d, meta.get("version", "?"), meta.get("updated", "?"), len(refs)))


def cmd_check():
    bad = 0
    for d in skills():
        p = os.path.join(ROOT, d, "SKILL.md")
        _, m, meta = front(p)
        problems = []
        if not m:
            problems.append("en-tête YAML absent")
        for k in ("name", "description"):
            if k not in meta:
                problems.append("champ '%s' manquant" % k)
        if meta.get("name") and meta["name"] != d:
            problems.append("name (%s) différent du dossier" % meta["name"])
        for src in SOURCES.get(d, []):
            if not os.path.exists(src):
                problems.append("source introuvable : %s" % src)
        for base, _, files in os.walk(os.path.join(ROOT, d)):
            for f in files:
                if f.endswith(".pyc") or os.path.abspath(os.path.join(base, f)) == os.path.abspath(__file__):
                    continue                     # le scanner ne s'analyse pas lui-même
                try:
                    if SECRET.search(open(os.path.join(base, f), encoding="utf-8", errors="ignore").read()):
                        problems.append("possible secret dans %s" % f)
                except OSError:
                    pass
        print(("OK   " if not problems else "PROB ") + d + ("" if not problems else " : " + " ; ".join(problems)))
        bad += bool(problems)
    sys.exit(1 if bad else 0)


def cmd_refresh(which):
    for d in (skills() if which in (None, "all") else [which]):
        dst = os.path.join(ROOT, d, "references")
        os.makedirs(dst, exist_ok=True)
        for src in SOURCES.get(d, []):
            if os.path.exists(src):
                shutil.copy2(src, dst)
                print("recopié :", d, "<-", src)
            else:
                print("ABSENT  :", src)


def cmd_bump(d, level, note):
    p = os.path.join(ROOT, d, "SKILL.md")
    _, _, meta = front(p)
    a, b, c = [int(x) for x in meta.get("version", "1.0.0").split(".")]
    a, b, c = (a + 1, 0, 0) if level == "major" else (a, b + 1, 0) if level == "minor" else (a, b, c + 1)
    v, today = "%d.%d.%d" % (a, b, c), datetime.date.today().isoformat()
    set_meta(p, version=v, updated=today)
    with open(os.path.join(ROOT, d, "CHANGELOG.md"), "a", encoding="utf-8") as f:
        f.write("- %s (%s) : %s\n" % (v, today, note))
    print(d, "->", v)


def cmd_backup():
    os.makedirs(os.path.expanduser("~/.claude/skills_backups"), exist_ok=True)
    out = os.path.expanduser("~/.claude/skills_backups/skills_%s.tar.gz" % datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
    with tarfile.open(out, "w:gz") as t:
        t.add(ROOT, arcname="skills")
    print("sauvegarde :", out)


if __name__ == "__main__":
    a = sys.argv[1:] or ["list"]
    if a[0] == "list":
        cmd_list()
    elif a[0] == "check":
        cmd_check()
    elif a[0] == "refresh":
        cmd_refresh(a[1] if len(a) > 1 else None)
    elif a[0] == "bump" and len(a) >= 4:
        cmd_bump(a[1], a[2], " ".join(a[3:]))
    elif a[0] == "backup":
        cmd_backup()
    else:
        print(__doc__)
