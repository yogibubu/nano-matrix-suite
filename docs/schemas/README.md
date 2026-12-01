# MATRIX schema registry

Files in this directory are normative JSON Schemas. Version strings used only
as internal record discriminators are listed in `matrix.schema-registry.v1.json`
with classification `internal-contract-tag`; they must not be presented as
JSON Schemas. A discriminator promoted to a persisted public artifact must gain
a JSON Schema here and be removed from that exception list.

Run `python tools/audit/check_schema_registry.py` to detect unregistered schema
identifiers, missing schema files and stale exceptions.
