# Compiler memory regression on OPD2515

After `tools/build-bundle build/out`, run the following on the Mac:

```sh
python3 tools/mesa-memory/build.py build/out
```

The probe uses the bundle's own Mesa compilation settings and static archives.
Copy `build/out/probe` to the tablet and run each case in a separate process:

```sh
./probe nir
./probe nir-local
./probe ir3
```

Each line reports process peak RSS in bytes before and after the pass and CPU
time for that pass. Exit 1 means the peak grew by at least 32 MiB; exit 2
means a correctness check or the command line failed. These are synthetic
compiler workloads, not application frame times.

* **NIR:** 600 conditional writes through global pointers follow initialization
  of a 1,024-element local array. A constant index must still yield 52; a
  dynamic index must not become constant. The old pass kept about 98 MiB of
  copied entries for the branches. Patch 0024 skips those disjoint writes.
  `nir-local` writes to element 1 instead, so each branch needs its own copy.
  Patch 0023 must free it when the branch ends, without losing element 17.
* **IR3:** a chain of 4,096 blocks defines 65,536 values but carries only one
  into each subsequent block. Two dense bitsets per block would need at least
  64 MiB. Patch 0022 keeps sparse sets, with the existing indexed uses and
  checked next-use tables. The probe checks last uses on block boundaries and
  includes a loop whose backedge requires another liveness iteration.

For a baseline, run the same build script on a bundle directory built without
patches 0022–0024. Keep the Mesa pin and other patches identical. The probes
deliberately enter Mesa directly: the AIR front end's separate compile-time
budget still applies to real applications.
