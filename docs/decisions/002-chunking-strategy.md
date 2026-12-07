# 002: Chunking strategy

## Context

Retrieval quality depends heavily on chunking. R2.1 asks for splitting by
structure first and size second, R2.2 for stable chunk IDs with source,
heading path and offsets, and R2.3 for determinism. Evaluation labels (R7.5)
point at chunk IDs, so the IDs must not change between runs.

## Decision

1. **Sections first.** Blocks (paragraphs, list items, code blocks) are grouped
   by heading path. A chunk never crosses a heading, so every chunk has exactly
   one heading path.
2. **Pack blocks.** Inside a section, consecutive blocks are joined while the
   result fits in `chunk_size`. A chunk's text is always the exact slice
   `document.text[start:end]`, blank lines between blocks included.
3. **Split oversized blocks.** One block longer than `chunk_size` is cut into
   windows that overlap by at least `chunk_overlap` characters. Windows end on
   a whole word where possible and start at the beginning of a word. A single
   word longer than the window is cut through.
4. **Sizes are in characters**, not tokens.
5. **IDs are `<source>#<index>`**, e.g. `guide.md#12`: the file's path relative
   to the ingested directory plus the chunk's position in that file. This
   matches the citation format in R6.1 (`[c:guide.md#12]`).
6. **Headings are metadata.** The heading path is stored on each chunk, not
   copied into its text. Later stages can decide whether to prepend it when
   embedding or prompting.

Overlap applies only when a block is cut by size. Chunks that end at a
paragraph or heading boundary don't need it, because that boundary is already
a natural break in meaning.

## Alternatives considered

- **Token-based sizes.** Closer to what models see, but they tie chunking to
  one tokenizer and add a dependency. Characters are deterministic, easy to
  explain, and roughly proportional to tokens for English prose. They can be
  revisited if M3's metrics show that chunk length matters.
- **Content-hash IDs** (hash of the chunk text). These survive edits
  elsewhere in the file, but they're unreadable in citations and change
  whenever a chunk's own text changes. Position-based IDs are readable, and
  the evaluation corpus is fixed, so the shifting problem doesn't arise in
  practice.
- **Fixed-size windows over the whole document.** Simpler, but they cut
  through headings and mix unrelated sections into one chunk, which hurts
  retrieval and makes failures harder to explain.
- **LangChain's `RecursiveCharacterTextSplitter`.** Similar behaviour, but a
  large dependency for about 100 lines of code, and the logic would be
  harder to explain in detail.

## Consequences

- Editing a document shifts the IDs of chunks after the edit. Evaluation
  labels are tied to a corpus version (R7.5).
- Changing `chunk_size` or `chunk_overlap` changes chunk IDs, so ingest
  re-chunks every file when these settings change, even if no file did.
- Very small sections become very small chunks. That's accepted: merging them
  across headings would break rule 1.
- A seeded randomized test checks the invariants (size limit, exact slices,
  one section per chunk, chunks moving strictly forward, full coverage) on
  hundreds of generated documents. While the chunker was being written, it
  caught edge cases with long runs of whitespace.
