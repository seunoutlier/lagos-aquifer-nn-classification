# Lagos Aquifer Neural Network Classification

## Automated lithological classification and 3D spatial interpolation of the Lagos coastal aquifer from borehole geophysical logs

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![TensorFlow 2.x](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)](https://www.tensorflow.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Overview

The Lagos coastal aquifer supplies groundwater to over 15 million people, yet the subsurface has been modelled since 1996 as a simplified four-layer system based on subjective borehole interpretations. This project uses a **neural network ensemble** to reclassify the aquifer from geophysical logs (gamma ray and electrical resistivity) and generate continuous 3D subsurface models from sparse borehole data.

Key capabilities:

- **Ensemble classification**: Averages predictions across multiple trained neural networks to classify borehole intervals into four hydrostratigraphic classes (cemented clay, freshwater sand, saline sand, clay)
- **Virtual borehole generation**: Predicts formation classes at arbitrary coordinates using SRTM elevation data, filling data gaps between real boreholes
- **Cross-section modelling**: Generates 2D geological cross-sections between any two surface points
- **3D stratigraphy**: Interactive Plotly visualisation of predicted subsurface geology
- **Uncertainty quantification**: Class probability plots showing ensemble prediction confidence at each depth

## Key Finding

The neural network ensemble reveals that the clay aquitard separating upper and lower aquifer units is **laterally discontinuous** — a finding invisible to the traditional four-layer conceptual model. Saline intrusion follows spatially variable patterns that can only be captured through data-driven 3D interpolation.

## Method

```
Borehole geophysical logs (gamma ray, resistivity)
        │
        ▼
┌─────────────────────────────┐
│  Supervised Classification  │
│  (trained on labelled logs) │
└──────────────┬──────────────┘
               │
               ▼
┌─────────────────────────────┐
│  Neural Network Ensemble    │
│  (N models, averaged)       │
│  Inputs: lat, lon, depth    │
│  Outputs: P(class 0..3)     │
└──────────────┬──────────────┘
               │
               ▼
┌─────────────────────────────┐
│  3D Spatial Interpolation   │
│  Virtual boreholes at any   │
│  coordinate + cross-sections│
└──────────────┬──────────────┘
               │
               ▼
    3D geological model of
    Lagos coastal aquifer
```

## Repository Structure

```
lagos-aquifer-nn-classification/
├── lagos_nn_classification.py   # Core pipeline: loading, prediction, visualisation
├── requirements.txt
├── .gitignore
├── LICENSE
├── README.md
└── outputs/                     # Auto-generated figures and maps
```

## Installation

```bash
git clone https://github.com/seunoutlier/lagos-aquifer-nn-classification.git
cd lagos-aquifer-nn-classification
pip install -r requirements.txt
```

## Usage

### Full pipeline

```bash
python lagos_nn_classification.py
```

### As a module

```python
from lagos_nn_classification import (
    load_ensemble,
    predict_virtual_borehole,
    predict_cross_section,
    plot_uncertainty_log,
    plot_3d_stratigraphy,
)

# Load pre-trained ensemble
nn_models, scaler = load_ensemble("nn_models.pkl", "scaler.pkl")

# Generate a virtual borehole at any coordinate in Lagos
vb = predict_virtual_borehole(lat=6.4970, lon=3.3879,
                               nn_models=nn_models, scaler=scaler)
plot_uncertainty_log(vb, save_path="outputs/virtual_borehole.png")

# Generate a cross-section between two points
section = predict_cross_section(6.5023, 3.3768, 6.5003, 3.3925,
                                 nn_models=nn_models, scaler=scaler)
fig = plot_3d_stratigraphy(section)
fig.show()
```

## Data

- **Borehole logs**: 100+ gamma ray and electrical resistivity logs compiled and quality-controlled across the Lagos metropolitan area (~5,440 km²)
- **Training labels**: Four hydrostratigraphic classes derived from expert geological interpretation
- **Elevation**: SRTM digital elevation model for surface-to-depth conversion
- **Coordinate system**: WGS84 (latitude/longitude)

Note: The borehole datasets (`coordinates.csv`, `Neural_Network_Data.csv`, `Conceptual_Testing.csv`) and trained model files (`nn_models.pkl`, `scaler.pkl`) are not included in this repository due to size and data-sharing agreements. Contact the author for access.

## Formation Classes

| Class | Description | Typical GR | Typical Resistivity |
|-------|-------------|-----------|-------------------|
| 0 | Cemented Clay | High | Low |
| 1 | Freshwater Sand | Low | High |
| 2 | Saline Sand | Low | Low |
| 3 | Clay | High | Very Low |

## Generated Outputs

| Output | Description |
|--------|-------------|
| `virtual_borehole_log.png` | Class probabilities and formation log for a virtual borehole |
| `borehole_map.html` | Interactive Folium map of all borehole locations |
| `3d_stratigraphy.html` | Interactive 3D Plotly visualisation of predicted formations |

## Related Publications

- Olabode, O.F. & Comte, J.-C. (2024). Water scarcity in the fast-growing megacity of Lagos, Nigeria and opportunities for managed aquifer recharge. *WIREs Water*, e1733.
- Olabode, O.F. & Comte, J.-C. (2025). Long-term groundwater security in the fast-growing coastal megacity of Lagos, Nigeria: insights from distributed recharge simulations. *Hydrological Sciences Journal*, 70(11), 1813–1833.
- Olabode, O.F., Giannakis, I. & Comte, J.-C. (2026). Neural network ensemble reclassification of the Lagos coastal aquifer system. *In progress*.

## Collaborators

- **Jean-Christophe Comte**, University of Aberdeen — PhD supervisor, Executive Editor of Hydrogeology Journal
- **Iraklis Giannakis**, State Key Laboratory of Lunar and Planetary Sciences / University of Aberdeen — Computational geophysicist, co-developed the neural network interpolation methodology

## Citation

```bibtex
@software{olabode_lagos_nn_2026,
  author = {Olabode, Oluwaseun Franklin},
  title = {Lagos Aquifer Neural Network Classification and 3D Interpolation},
  year = {2026},
  url = {https://github.com/seunoutlier/lagos-aquifer-nn-classification}
}
```

## License

MIT — see [LICENSE](LICENSE).

## Contact

- **Author**: Oluwaseun Franklin Olabode (PhD)
- **Institution**: University of Aberdeen
- **Email**: oluwaseun.folabode@gmail.com
