# ORACLE installation check

After installing the wheel or editable package, run:

```bash
python tools/audit/check_oracle_install.py
oracle doctor --json
```

The first command checks the minimum import contract; the second checks the
configured data, cache and work directories.
