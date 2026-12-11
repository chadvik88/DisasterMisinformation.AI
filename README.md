# DisasterMisinformation.AI

**Multimodal disaster misinformation demo**

The notebooks explore text, image, and graph models. The Gradio and Streamlit apps score a tweet when the local checkpoints are present. A missing image or graph is skipped. It is not filled in as "real".

## Demo Video

[![Click to watch the demo](https://img.youtube.com/vi/pM-i4KOZ8zE/0.jpg)](https://www.youtube.com/watch?v=pM-i4KOZ8zE)

## Screenshots

![Gradio UI Screenshot](./screenshots/dismisoff1.png)

### Gradio UI

![Gradio Screenshot](./screenshots/gradio_ui.png)

### Streamlit Output

![Streamlit Screenshot](./screenshots/streamlit_output.png)

## What is in this repository

```text
DisasterMisinformation.AI/
├── app.py                 # Streamlit UI
├── gradio_app.py          # Gradio UI
├── ensemble.py            # Vote across the modalities that were provided
├── gnn_model.py           # 2-layer node-level GCN
├── notebooks/             # Training and exploration notebooks
├── scripts/
├── tests/test_ensemble.py
└── requirements.txt
```

`models/` and `data/` are gitignored. The apps expect:

- `models/stance_model` — a Hugging Face sequence-classification checkpoint
- `models/gnn_misinformation.pt` — a state dict for `GNNBinaryClassifier(in_channels=4, hidden_channels=16, num_classes=2)`

CLIP weights download from `openai/clip-vit-base-patch32` on first image prediction. There is no `src/` package and no `.env` file in this tree.

## How to run

```bash
pip install -r requirements.txt
python -m unittest tests.test_ensemble -v
python gradio_app.py
```

The Streamlit UI is `streamlit run app.py`. If `models/stance_model` is missing, the text score falls back to a keyword baseline so the demo still runs. When that checkpoint is present, the transformer uses CUDA if a GPU is visible.

## Graph files

Upload a dict of tensors. `torch.load` is called with `weights_only=True`, so a pickled `torch_geometric.data.Data` object is rejected.

```python
import torch

x = torch.randn((3, 4))  # 4 features, matching GNNBinaryClassifier
edge_index = torch.tensor([[0, 1, 2], [1, 2, 0]], dtype=torch.long)
torch.save({"x": x, "edge_index": edge_index}, "graph_test.pt")
```

`gnn_model.py` scores each node. The app averages the node probabilities into one graph score.

## Ensemble

`ensemble.py` weights text, image, and graph only when that input was provided. A confident "fake" lowers the score. With only a confident fake tweet, the result is fake.
