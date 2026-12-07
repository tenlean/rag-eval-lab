# Data

## Corpus: uv documentation

| | |
| :- | :- |
| **What** | The documentation of [uv](https://github.com/astral-sh/uv), the Python package and project manager |
| **Version** | Release tag `0.13.13`, commit `f213d1e48907decaf429002021f5f8a0c282c074` |
| **Files** | The 81 Markdown files under `docs/` (hidden folders excluded), in `corpus/uv-docs/` with their paths unchanged |
| **Licence** | Dual-licensed under MIT or Apache-2.0, at your option. Both licence texts are included: [`LICENSE-MIT`](corpus/uv-docs/LICENSE-MIT), [`LICENSE-APACHE`](corpus/uv-docs/LICENSE-APACHE). Copyright Astral Software Inc. and contributors. |
| **Changes** | None. The files are exactly as published at the tag. |

The corpus is committed rather than downloaded, so chunk IDs, and the evaluation labels that point at them, never change under us. See [`docs/decisions/006-evaluation-corpus.md`](../docs/decisions/006-evaluation-corpus.md).

To rebuild it from source:

```bash
git clone --depth 1 --branch 0.13.13 https://github.com/astral-sh/uv.git /tmp/uv
cd /tmp/uv/docs && find . -name '*.md' -not -path '*/.*' -exec cp --parents {} <repo>/data/corpus/uv-docs/ \;
cp /tmp/uv/LICENSE-MIT /tmp/uv/LICENSE-APACHE <repo>/data/corpus/uv-docs/
```

To index it:

```bash
uv run rag ingest data/corpus/uv-docs
```

With the default chunk settings (1,000 characters, 150 overlap) this gives 803 chunks.
