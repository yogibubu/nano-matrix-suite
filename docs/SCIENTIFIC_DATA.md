# Optional scientific data

The public nano-MATRIX checkout contains the suite, its documentation, and
the fixtures used by the portable checks. Large checkpoints, full
quantum-chemistry outputs and working datasets are kept separately.
Installation and ordinary use require only the checkout.

The private historical asset `MATRIX-scientific-data-2026-07-23.tar.zst`
has SHA-256 `8f0e5c95a3adf8cd02f0cc8d4c3c9b5d19d728c2c701bcd030ce0fd84656d146`.
If you already have access to the private archive, download or restore it
separately. Verify the digest before extracting its contents.

```sh
shasum -a 256 MATRIX-scientific-data-2026-07-23.tar.zst
```

Compare the printed digest with the recorded value before using the archive.

## Data kept outside the publication checkout

The [archive manifest](audit/reference/publication-archive-manifest.json)
records repository paths, sizes and SHA-256 values for scientific archives,
optional parameters and reference files excluded from this checkout. The
[LOCK replay manifest](science/perturbative_hw_h31_20261121/archived_replay_inputs.json)
retains the checksums of the previously archived replay inputs. Verify the
size and SHA-256 of each restored file before using it. These manifests record
provenance and do not imply that the files have been uploaded.

For optional Clary tunneling benchmarks, the [PES source manifest](../benchmarks/clary_tunneling/public_pes/manifest.json)
records upstream sources and checksums. Obtain the PES files from their
listed sources and follow the applicable distribution terms.

## Compute hosts and historical evidence

Keep deployment settings outside Git. Set `MATRIX_ORACLE_COMPUTE_HOST`
to the verified Oracle FQDN. Set `MATRIX_MAC_STUDIO_COMPUTE_HOST` to the
verified Mac Studio FQDN when producing or validating TRINITY evidence.
The launch checks also verify Mac Studio hardware and ComputerName.

The [initial host redaction manifest](audit/reference/host-redaction-manifest.json)
records the first publication pass. The [publication path redaction manifest](audit/reference/publication-path-redaction-manifest.json)
records the original and current SHA-256 values for 467 additional file
revisions. For files in both manifests, use the newer manifest to verify the
publication copy. Historical reports retain their original input hashes.
Use the private originals for hash-bound qualifications or checkpoint resume.
Paths under `/example/local-workspace` and `/example/compute-workspace` stand
for local installation or historical run locations.
