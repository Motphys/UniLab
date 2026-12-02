# Heightfield Import

Heightfield terrain is configured through `SceneCfg` and the terrain generator,
then materialized by the backend on the init path. The covered path generates a
merged heightfield PNG from procedural sub-terrains; it is not a general
importer for user-supplied heightfield images. Current materialization tests
cover MuJoCo and Motrix.

## Files To Read

- `src/unilab/terrains/heightfield_terrains.py`
- `unisim.terrain.generator`
- `tests/utils/test_xml_utils.py`
- `unisim.backend.mujoco.xml`
- `unisim.backend.motrix.scene`

## Smoke Commands

```bash
uv run pytest tests/utils/test_xml_utils.py \
  -k materialize_hfield_attached_scene
```

This selects both MuJoCo and Motrix materialization tests; Motrix cases skip
when its optional simulator dependency is unavailable.

Height scan IDs and offsets are cached during env initialization; hot paths call
the backend height-scanner contract instead of parsing XML or asset metadata.
