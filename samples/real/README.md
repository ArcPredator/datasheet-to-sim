# Real Manufacturer Catalog PDFs (Optional Local Regression Samples)

To respect manufacturer copyrights, unmodified third-party PDF datasheets (**maxon RE 35** and **FAULHABER 2342 ... CR**) are intentionally **not** redistributed inside this Git repository.

All built-in test fixtures (`samples/dc3590_24v_datasheet.pdf`, `samples/rlc_emi_filter_datasheet.pdf`, and intentionally faulty fixtures) are self-authored and included directly in the repository so the CI test suite passes out of the box.

To also run the real-world multi-variant catalog regression tests locally:

```bash
python scripts/fetch_real_samples.py
pytest -v tests/test_real_datasheets.py
```
