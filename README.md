# Benford analysis of magnetic transition temperatures

## Contents
- `clean_and_benford_curie_neel.py`

  Python script for dataset cleaning, deduplication,
  first-digit extraction, and Benford-law analysis.

- `deduplicated_magnetic_dataset.csv`

  Final cleaned and deduplicated Curie and Néel
  temperature dataset used for the Benford analysis.

## Dataset processing
The original dataset was obtained from:
C. R. Kelly and J. M. Cole,
"A dataset of Curie and Néel temperatures auto-generated
with ChemDataExtractor and the Snowball algorithm",
Scientific Data 12, 2000 (2025).

The following filtering procedures were applied:
1. Kelvin-only filtering
2. Finite-temperature filtering (`0 < T < 2000 K`)
3. Curie/Néel keyword filtering
4. Nonmagnetic keyword exclusion
5. Material deduplication

Representative transition temperatures were defined
using the median value for each deduplicated material class.

## Requirements
- Python 3
- numpy
- pandas
- matplotlib

## Usage
python3 clean_and_benford_curie_neel.py
