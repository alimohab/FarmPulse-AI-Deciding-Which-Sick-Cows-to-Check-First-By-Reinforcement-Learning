# Input data

Put the dataset here:

- `dataset1-1.csv` … `dataset4-1.csv`: the INRAE cow activity and health files (doi 10.15454/52J8YS). Required. They can also stay inside a zip here; the first run extracts them to `data/inrae/`.
- MmCows (optional): an extracted folder that contains `main_data/uwb`, or a zip that contains the MmCows folders.
  Without either, `prepare_episodes.py` downloads only the parts it needs from Hugging Face.
