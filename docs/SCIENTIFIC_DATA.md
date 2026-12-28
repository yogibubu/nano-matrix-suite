# Optional scientific data

The MATRIX source repository intentionally contains only code, documentation
sources, small examples, and minimal test fixtures. Large formatted
checkpoints, quantum-chemistry outputs, generated benchmark results, paper
artifacts, and working datasets are distributed separately:

- release: [MATRIX scientific data (2026-07-23)](https://github.com/yogibubu/MATRIX/releases/tag/scientific-data-2026-07-23)
- asset: `MATRIX-scientific-data-2026-07-23.tar.zst`
- SHA-256: `8f0e5c95a3adf8cd02f0cc8d4c3c9b5d19d728c2c701bcd030ce0fd84656d146`

The archive is not needed to install or use MATRIX. To run the optional
full-corpus regression tests, download it and overlay it on the repository
root:

```bash
gh release download scientific-data-2026-07-23 \
  --repo yogibubu/MATRIX \
  --pattern 'MATRIX-scientific-data-2026-07-23.tar.zst'
zstd -dc MATRIX-scientific-data-2026-07-23.tar.zst | tar -xf -
```

The extracted data paths are ignored by Git. Normal `git clone`, `git pull`,
package installation, and lightweight tests never download the archive.
