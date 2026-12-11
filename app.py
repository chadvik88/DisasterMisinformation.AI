import torch
import streamlit as st
from transformers import AutoTokenizer, AutoModelForSequenceClassification, CLIPProcessor, CLIPModel
from PIL import Image
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt
import networkx as nx
from sklearn.manifold import TSNE
import numpy as np
from types import SimpleNamespace

from ensemble import ensemble_with_gnn, label_confidence

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@st.cache_resource
def load_text_model():
    model = AutoModelForSequenceClassification.from_pretrained("models/stance_model").to(device)
    tokenizer = AutoTokenizer.from_pretrained("models/stance_model")
    return model, tokenizer


@st.cache_resource
def load_clip_model():
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    return model, processor


@st.cache_resource
def load_gnn_model():
    from gnn_model import GNNBinaryClassifier

    model = GNNBinaryClassifier(in_channels=4, hidden_channels=16, num_classes=2)
    state = torch.load("models/gnn_misinformation.pt", map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.to(device).eval()
    return model


def load_uploaded_graph(path):
    """Load a graph saved as a dict of tensors, not a pickled PyG Data object."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or "x" not in payload or "edge_index" not in payload:
        raise ValueError(
            "Save the graph with torch.save({'x': x, 'edge_index': edge_index}, path)"
        )
    return SimpleNamespace(
        x=payload["x"],
        edge_index=payload["edge_index"],
        y=payload.get("y"),
    )


def predict_stance(text):
    try:
        return _predict_stance_model(text)
    except Exception:
        from text_baseline import predict_text

        return predict_text(text)


def _predict_stance_model(text):
    stance_model, stance_tokenizer = load_text_model()
    inputs = stance_tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = stance_model(**inputs)
        probs = torch.softmax(outputs.logits, dim=1)
    pred_label = torch.argmax(probs, dim=1).item()
    confidence = probs[0, pred_label].item()
    return ("real" if pred_label == 1 else "fake"), confidence


def predict_clip(image, caption):
    clip_model, clip_processor = load_clip_model()
    inputs = clip_processor(text=[caption], images=image, return_tensors="pt", padding=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = clip_model(**inputs)
        img_emb = outputs.image_embeds.cpu().numpy()
        txt_emb = outputs.text_embeds.cpu().numpy()
        sim = float(cosine_similarity(img_emb, txt_emb)[0, 0])
    label = "real" if sim > 0.3 else "fake"
    return label, sim


def predict_with_gnn(graph_data):
    """Average the node logits. The GCN itself is node-level, not a graph classifier."""
    model = load_gnn_model()
    x = graph_data.x.to(device)
    edge_index = graph_data.edge_index.to(device)
    with torch.no_grad():
        out = model(x, edge_index)
        probs = torch.softmax(out, dim=1)
    real_prob = probs[:, 1].mean().item() if probs.size(1) > 1 else probs.mean().item()
    return ("real" if real_prob >= 0.5 else "fake"), real_prob


def visualize_graph(graph_data):
    G = nx.Graph()
    edge_list = graph_data.edge_index.t().tolist()
    G.add_edges_from(edge_list)
    fig, ax = plt.subplots()
    nx.draw(G, ax=ax, with_labels=True)
    st.pyplot(fig)


def visualize_tsne(model, graph_data):
    if getattr(graph_data, "y", None) is None:
        st.info("This graph file has no node labels, so the embedding plot is skipped.")
        return
    model.eval()
    with torch.no_grad():
        embeds = model.conv1(graph_data.x.to(device), graph_data.edge_index.to(device)).cpu().numpy()
    labels = graph_data.y.cpu().numpy()
    if len(embeds) < 2:
        st.info("Need at least two nodes for a t-SNE plot.")
        return
    tsne = TSNE(n_components=2, random_state=42)
    tsne_embeds = tsne.fit_transform(embeds)
    fig, ax = plt.subplots(figsize=(6, 4))
    for label in np.unique(labels):
        idx = labels == label
        ax.scatter(tsne_embeds[idx, 0], tsne_embeds[idx, 1], label=f"Class {label}", alpha=0.7)
    ax.legend()
    ax.set_title("GCN Node Embeddings (t-SNE)")
    st.pyplot(fig)


if __name__ == "__main__":
    st.title("Disaster Misinformation Detector (Multimodal)")
    st.markdown("Analyze a disaster-related tweet using **text**, **image**, and **graph** data.")
    st.caption("Checkpoints under models/ are not in git. A missing image or graph is skipped, not labeled real.")

    tweet = st.text_area("Tweet Text")
    image_file = st.file_uploader("Upload Disaster Image (optional)", type=["jpg", "jpeg", "png"])
    graph_file = st.file_uploader("Upload Graph Data (.pt, optional)", type=["pt"])

    if st.button("Run Misinformation Check"):
        if not tweet:
            st.warning("Please enter tweet text.")
        else:
            text_pred, text_conf = predict_stance(tweet)
            st.markdown(f"**Text:** `{text_pred.upper()}` ({text_conf:.2f}) → {label_confidence(text_conf)}")

            clip_pred, clip_conf = None, None
            if image_file:
                image = Image.open(image_file).convert("RGB")
                st.image(image, caption="Uploaded Image")
                clip_pred, clip_conf = predict_clip(image, tweet)
                st.markdown(
                    f"**Image:** `{clip_pred.upper()}` (Similarity: {clip_conf:.2f}) → {label_confidence(clip_conf)}"
                )
            else:
                st.markdown("**Image:** skipped")

            gnn_pred, gnn_conf = None, None
            if graph_file:
                try:
                    graph_data = load_uploaded_graph(graph_file)
                    gnn_pred, gnn_conf = predict_with_gnn(graph_data)
                    st.markdown(f"**Graph (GNN):** `{gnn_pred.upper()}` ({gnn_conf:.2f})")
                    st.markdown("**Graph structure:**")
                    visualize_graph(graph_data)
                    visualize_tsne(load_gnn_model(), graph_data)
                except Exception as exc:
                    st.error(f"GNN graph loading failed: {exc}")
            else:
                st.markdown("**Graph:** skipped")

            final_pred, final_score = ensemble_with_gnn(
                text_pred, text_conf, clip_pred, clip_conf, gnn_pred, gnn_conf
            )
            st.markdown("---")
            if final_pred == "real":
                st.success(f"**Final Decision: REAL** (Score: {final_score}, {label_confidence(final_score)})")
            elif final_pred == "fake":
                st.error(f"**Final Decision: FAKE** (Score: {final_score}, {label_confidence(final_score)})")
            else:
                st.warning("No modality produced a score.")
