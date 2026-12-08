# Synthetic test fixtures

This directory holds small synthetic images and masks used by the unit and
regression tests.  **No patient data, no real dermoscopy images and no real
annotator masks ever belong here.**

Fixtures are generated at test-collection time by
`nest/theory/synthetic.py::generate_synthetic_scene` so there is no binary
blob to keep in Git under normal operation.  The one exception is the small
`.npz` reference files used by `tests/regression/test_decomposition.py`,
which are regenerated from the Python helper with a fixed seed.

Layout:

```
tests/fixtures/
├── README.md
└── scenes/                 # created on demand by the Python helper
```
