SingOpt originated in jacscanomaly and retains its MIT copyright notice.

The four C++ files in `vendor/lcbinint` come from the
[lcbinint single-lens implementation](https://github.com/NunotaKansuke/lcbinint/tree/cd87bd28d6fb3de809d72d58c3209b5ebf2bdefb).
The signed chord method originated in SingOpt (see LICENSE).
The exact source revision is recorded in `vendor/lcbinint/REVISION`.
Run `python tools/sync_single.py /path/to/lcbinint --check` to verify the
snapshot. To update all four files together, replace `--check` with
`--revision COMMIT` and rerun the tests. Builds never fetch a repository.

The native extensions no longer compile or link VBMicrolensing. The
`_vbm_cpp` module name is retained for compatibility with existing callers.

The bundled Earth ephemeris is from NASA/JPL Horizons. Query and reference-frame
details are preserved in the header of the original table.
