# CLAUDE.md

Working rules for rag-eval-lab. **Read SPEC.md before any task** — it holds the requirements (R-numbers) and milestones (M1–M7). If a request conflicts with SPEC.md, say so before writing code.

## Who this is for

This is a portfolio project. The owner must be able to explain every part of it in an interview, so:
- Prefer clear, conventional code over clever code. Small functions, descriptive names, type hints everywhere.
- Every pull request description explains **what** was built, **why** it was done that way, and the **alternatives considered**, in plain language.
- Record significant design choices (a library, an algorithm, a data format) as a short note in `docs/decisions/NNN-title.md`: context, decision, alternatives, consequences.

## Study notes (private)

At the end of every milestone, before opening its pull request, write a study page for the owner at `study/m<N>-<short-name>.md` and add a link to it in `study/README.md` (create it if missing). `study/` is git-ignored: never commit it, and never mention it in commits or pull requests.

Each page covers:
- **What was built**, in plain language
- **Key concepts** needed to understand it
- **Design decisions**: what was chosen, the alternatives, and the trade-offs
- **Interview questions**: 8–10 questions an interviewer might ask about this milestone, each with a strong answer
- **Whiteboard**: what to be able to sketch or walk through from memory
- **Weak spots**: current limitations and what you'd improve next

## Commands

- Setup: `uv sync` (install uv first if missing: https://docs.astral.sh/uv/)
- Run: `uv run rag --help`
- Test: `uv run pytest`
- Lint and types: `uv run ruff check . && uv run ruff format --check . && uv run mypy src`

Run tests, lint and types before every commit. Never commit with any of them failing.

## Code conventions

- `src/` layout, one package. Pydantic models for every boundary (config, stage inputs and outputs, results).
- Configuration lives in `rag.toml`; secrets only from environment variables (listed in `.env.example`). Never hard-code a model name, key or path.
- Before writing code that calls the Claude API, use the `claude-api` skill to pick current model IDs and SDK patterns.
- Tests never call paid APIs or live websites; use fakes. Each requirement you implement gets at least one test, and the test name or docstring references its R-number.

## Git workflow

- One branch per milestone, named `m<N>-<short-name>` (e.g. `m2-retrieval`). Never commit directly to `main`.
- Small commits, each doing one thing and leaving tests passing.
- Commit messages follow Conventional Commits:
  - Subject: `<type>(<scope>): <imperative summary>`, at most 72 characters, no trailing period. Types: `feat`, `fix`, `test`, `refactor`, `docs`, `chore`, `ci`, `perf`.
  - Body (when the change isn't obvious): why the change was made, wrapped at 72 characters. Reference requirements, e.g. `Implements R4.3.`
- **The owner is the only author.** Do not add `Co-Authored-By` lines, "Generated with Claude Code" lines, or any other AI attribution to commits or pull requests.
- At the end of a milestone: push the branch and open a pull request with `gh pr create`, titled `M<N>: <milestone name>`, describing what was built, why, how it was tested, and which acceptance check from SPEC.md it meets. **Do not merge it** — the owner reviews and merges.
- Never force-push `main`, rewrite published history, or commit secrets, model weights, generated indexes or run outputs (see `.gitignore`).
