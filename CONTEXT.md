# Domain Context — ChunkHash

## Terms

- **ChunkHash validation**: pushdown hash-diff between a source (single source of truth) and a target replica over a filtered key range. Emits counts and differing-key evidence. Detects; never repairs.
- **Source / Target**: source is the single source of truth; target is a replica maintained by an ELT process (incremental checkpoint, not CDC).
- **Diff classes**: every differing row classifies into exactly one of:
  - `only_in_source` — key exists in source, absent in target. For the owner's ELT: incremental checkpoint missed it (e.g. late-arriving updates).
  - `only_in_target` — key exists in target, absent in source. For the owner's ELT: deleted in source after extraction; replicated deletes are impossible without CDC.
  - `mismatch` — key exists on both sides; compared-column hash differs.
  - `duplicate_in_source` / `duplicate_in_target` — the key occurs more than once on that side.
  - `unclassified` — a range whose checksums differ but where no row difference could be classified (data changed during the run). Always a failure.
- **Diff evidence**: the classified differing keys a run reports. Complete within the validated range; may be truncated to a sample in the result frame.
- **Repair**: downstream action taken on diff evidence (merge `only_in_source` into target, soft-delete `only_in_target` in Doris). Explicitly out of scope for the validation tool.
- **Downloaded row**: the `(primary_keys, key_canon, row_hash)` triple fetched from each side for a mismatching bucket. Does not include compared-column values. Joined on `key_canon`, the engine-independent key text.
- **Canonical text**: the one string each hashed value renders to on every engine (per type category); NULL is distinct from the empty string.
- **Budget**: opt-in cap on rows downloaded for diffing (`--max-diff-rows`,
  reladiff `--limit` equivalent), default unlimited. Once it trips nothing
  more is downloaded and the run fails.
- **Diff emission**: streaming, keys-only output of every classified differing
  row (JSONL via `--emit-diff-file`). Its last line is a trailer, `complete`
  or `budget_exceeded`; a crashed run leaves only `PATH.partial`.
- **Hash refinement**: narrowing a range that cannot be cut by key value by
  re-checksumming its mismatched buckets at a finer key-hash modulus.
- **Expansion**: the bisection step that checksums all children of a
  mismatching range in one grouped query, uniform across engines.
- **Boundary derivation**: the bisection step that finds interior split
  points; keyset offset sampling on PK indexes, grouped aggregate only where
  an engine's limits force it.
