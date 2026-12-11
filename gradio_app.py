import gradio as gr

from app import load_uploaded_graph, predict_clip, predict_stance, predict_with_gnn
from ensemble import ensemble_with_gnn, label_confidence


def _modality_line(name, pred, conf):
    if pred is None:
        return f"**{name}**: skipped"
    if conf is None:
        return f"**{name}**: `{pred}`"
    return f"**{name}**: `{pred}` ({conf:.2f}) → {label_confidence(conf)}"


def run_demo(tweet_text, image, graph_file):
    text_pred, text_conf = predict_stance(tweet_text)

    clip_pred, clip_conf = None, None
    if image is not None:
        clip_pred, clip_conf = predict_clip(image, tweet_text)

    gnn_pred, gnn_conf = None, None
    gnn_error = ""
    if graph_file is not None:
        path = graph_file if isinstance(graph_file, str) else graph_file.name
        try:
            graph_data = load_uploaded_graph(path)
            gnn_pred, gnn_conf = predict_with_gnn(graph_data)
        except Exception as exc:
            gnn_error = f"\n\nGraph could not be read: {exc}"

    final_pred, final_score = ensemble_with_gnn(
        text_pred, text_conf, clip_pred, clip_conf, gnn_pred, gnn_conf
    )
    output = (
        f"{_modality_line('Text Prediction', text_pred, text_conf)}  \n"
        f"{_modality_line('Image Prediction', clip_pred, clip_conf)}  \n"
        f"{_modality_line('GNN Prediction', gnn_pred, gnn_conf)}  \n"
        f"---  \n"
        f"**Final Ensemble**: `{final_pred.upper()}` → {label_confidence(final_score)} (Score: {final_score})"
        f"{gnn_error}"
    )
    return output


iface = gr.Interface(
    fn=run_demo,
    inputs=[
        gr.Textbox(label="Tweet Text"),
        gr.Image(label="Disaster Image (optional)", type="pil"),
        gr.File(label="Graph Data (.pt, optional)", type="filepath"),
    ],
    outputs=gr.Markdown(),
    title="Real-Time Disaster Misinformation Detector",
    description=(
        "Text uses a local DeBERTa checkpoint in models/stance_model. "
        "An image and a graph are optional. A missing modality is skipped, not labeled real. "
        "Graph files must be a dict of tensors, not a pickled PyG Data object."
    ),
)

if __name__ == "__main__":
    iface.launch()
