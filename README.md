# Academic Success Prediction (Playground Series S4E6)

> Predict student academic outcomes: Dropout, Enrolled, or Graduated.

## About

| | |
|---|---|
| **Type** | Multi-Class Classification |
| **Metric** | Accuracy |
| **Kaggle** | [Academic Success Prediction (Playground Series S4E6)](https://www.kaggle.com/competitions/playground-series-s4e6) |
| **Live Demo** | [HuggingFace Space](https://huggingface.co/spaces/yusufbodur/KG_AcademicSuccess_CLS) |

## Project Files

| File | Purpose |
|------|---------|
| `notebook.ipynb` | End-to-end ML pipeline |
| `streamlit_app.py` | Interactive demo app |
| `data/` | Dataset files *(not tracked by Git)* |
| `models/` | Saved model artifacts |
| `outputs/` | Submission CSV |

## How to Run

**1. Install dependencies**
```bash
pip install -r requirements.txt
```

**2. Add data** — Download from the [Kaggle competition page](https://www.kaggle.com/competitions/playground-series-s4e6) and place files in `data/`.

**3. Run the notebook**
```bash
jupyter notebook notebook.ipynb
```

**4. Launch the demo app**
```bash
streamlit run streamlit_app.py
```
