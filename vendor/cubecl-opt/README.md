# Compiler Optimizations

Custom optimization passes and analyses that may be shared between backends

This copy comes from `cubecl-opt` 0.12.0-pre.3. `RemoveStackMoves` does nothing here: its
pointer liveness can report a local dead while a pointer that aliases it is still read, so the
pass merges a mutable copy into the local it was copied from and later reads see the copy's writes.
