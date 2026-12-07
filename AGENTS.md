# AGENTS.md

Instructions for any AI coding agent working in this repository.

## Project

`quant-ml-lab` is a hands-on lab for quant finance and ML: formulas in Markdown, ideas tested as
reproducible POCs, failures included. It is for **education and research only, not financial advice**.

## Layout

```
notes/        theory & formulas (Markdown + LaTeX), numbered folders 00-math ... 05-machine-learning
              plus notes/cheatsheet.md
src/          Python package (managed with uv, see pyproject.toml), with src/data and src/models
.agents/skills/     reusable skills for agents (tool-agnostic)
```

## Skills

Skills live in `.agents/skills/<name>/SKILL.md`. Read the matching skill **before** doing the task.

| Task | Skill |
|---|---|
| Create, add to, or edit anything in `notes/` (notes, formulas, concept explanations, cheatsheet) | [.agents/skills/write-note/SKILL.md](.agents/skills/write-note/SKILL.md) |

**Rule:** before creating or editing any file in `notes/`, read `write-note/SKILL.md` and follow it.
Every concept needs the mandatory blocks: formula, plain English, symbols, example, code,
finance use, and caveats/gotchas.

## General rules

- Do not commit, push or open PRs unless the user asks.
- Do not modify `README.md` or `LICENSE` unless asked.
- Keep the educational disclaimer intact; never present anything as investment advice.
