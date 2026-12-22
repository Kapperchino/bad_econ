# Compiler Optimizations

Custom optimization passes and analyses that may be shared between backends

This copy comes from `cubecl-opt` 0.12.0-pre.4. `RemoveStackMoves` does nothing here: the
pointer liveness of 0.12.0-pre.3 could report a local dead while a pointer that aliases it was
still read, so the pass merged a mutable copy into the local it was copied from and later reads
saw the copy's writes. 0.12.0-pre.4 rewrote that liveness, but nothing here shows it fixes the case.
