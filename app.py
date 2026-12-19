
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from PIL import Image, ImageOps

from src.predict import PetPredictor
from src.gradcam import generate_gradcam


# ========================================
# Page configuration
# ========================================

st.set_page_config(
    page_title="PawPrint AI",
    page_icon="🐾",
    layout="wide"
)

st.markdown(
    """
    <style>
    .block-container {
        max-width: 1150px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }
    </style>
    """,
    unsafe_allow_html=True
)


@st.cache_resource
def load_predictor(path, modified_time):
    return PetPredictor(path)


def show_prediction_page():

    st.title("🐾 PawPrint AI")

    st.subheader(
        "Discover your pet's visual breed characteristics"
    )

    st.write(
        "Upload a photograph of a cat or dog to explore "
        "potential breed matches and visual explanations."
    )

    checkpoints = sorted(
        Path("checkpoints").glob("*.pt")
    )

    checkpoints = [
        path for path in checkpoints
        if path.stem != "smoke_test"
    ]

    if not checkpoints:

        st.warning(
            "No trained models found. "
            "Please run the training script first."
        )

        st.code(
            "uv run python -m src.train "
            "--model resnet_frozen --epochs 12"
        )

        return

    names = {
        path.stem: path
        for path in checkpoints
    }

    # Prefer fine-tuned ResNet when available.
    preferred = "resnet_finetune"

    model_names = list(names.keys())

    default_index = (
        model_names.index(preferred)
        if preferred in model_names
        else 0
    )

    selected_model = st.sidebar.selectbox(
        "Select prediction model",
        model_names,
        index=default_index
    )

    checkpoint_path = names[selected_model]

    predictor = load_predictor(
        str(checkpoint_path),
        checkpoint_path.stat().st_mtime
    )

    st.sidebar.caption(
        f"Architecture: "
        f"{predictor.checkpoint['model_name']}"
    )

    st.sidebar.write(
        "Supported breed categories:",
        len(predictor.classes)
    )

    selected_species = st.radio(
        "Pet species",
        ["Automatic", "Cat", "Dog"],
        horizontal=True
    )

    species_override = (
        None
        if selected_species == "Automatic"
        else selected_species
    )

    uploaded_file = st.file_uploader(
        "Upload a pet photograph",
        type=["jpg", "jpeg", "png", "webp"]
    )

    if uploaded_file is None:

        st.info(
            "Upload a clear photograph containing "
            "one cat or dog."
        )

        return

    try:

        image = Image.open(uploaded_file)

        image = ImageOps.exif_transpose(
            image
        ).convert("RGB")

    except Exception:

        st.error("The uploaded image could not be opened.")
        return

    with st.spinner("Analyzing pet appearance..."):

        result = predictor.predict(
            image,
            top_k=5,
            species_override=species_override
        )

    left, right = st.columns([1, 1.2])

    with left:

        st.subheader("Uploaded photograph")

        st.image(
            image,
            use_container_width=True
        )

        st.write(
            "Predicted species:",
            result["predicted_species"]
        )

        if species_override:

            st.caption(
                f"Breed ranking restricted to "
                f"{species_override} categories."
            )

    with right:

        st.subheader("Potential breed matches")

        st.metric(
            "Top visual breed match",
            result["predictions"][0]["breed"]
        )

        prediction_df = pd.DataFrame(
            result["predictions"]
        )

        prediction_df["score_percent"] = (
            prediction_df["score"] * 100
        )

        fig = px.bar(
            prediction_df,
            x="score_percent",
            y="breed",
            orientation="h",
            text="score_percent",
            labels={
                "score_percent":
                    "Relative classifier score (%)",
                "breed": "Breed"
            },
            color_discrete_sequence=["#4A9787"]
        )

        fig.update_traces(
            texttemplate="%{text:.1f}%",
            textposition="outside"
        )

        fig.update_layout(
            yaxis={
                "categoryorder": "total ascending"
            },
            xaxis_range=[0, 110],
            showlegend=False,
            height=330
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    # ========================================
    # Species probabilities and uncertainty
    # ========================================

    st.divider()

    st.subheader("Prediction uncertainty")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Cat classifier score",
        f"{result['cat_probability']:.1%}"
    )

    col2.metric(
        "Dog classifier score",
        f"{result['dog_probability']:.1%}"
    )

    col3.metric(
        "Normalized breed entropy",
        f"{result['normalized_entropy']:.2f}"
    )

    if result["confidence_status"] == "Uncertain":

        st.warning(
            "The prediction distribution is uncertain. "
            "The animal may have an unfamiliar appearance, "
            "belong to an unsupported breed, or be "
            "difficult to identify from this photograph."
        )

    else:

        st.info(
            "Prediction distribution: "
            + result["confidence_status"]
            + ". This is a heuristic indicator, "
            "not a genetic or calibrated certainty estimate."
        )

    # ========================================
    # Grad-CAM
    # ========================================

    st.divider()

    st.subheader("Explainable AI")

    if predictor.checkpoint["model_name"] != "mlp":

        cam_breeds = {
            item["breed"]: item["class_index"]
            for item in result["predictions"]
        }

        selected_breed = st.selectbox(
            "Explain a breed prediction",
            list(cam_breeds.keys())
        )

        with st.spinner("Generating Grad-CAM..."):

            cam = generate_gradcam(
                predictor,
                image,
                cam_breeds[selected_breed]
            )

        a, b = st.columns(2)

        a.image(
            image.resize((224, 224)),
            caption="Model input image",
            use_container_width=True
        )

        b.image(
            cam,
            caption=f"Grad-CAM: {selected_breed}",
            use_container_width=True
        )

        st.caption(
            "Warmer colors highlight image regions "
            "that positively influence the selected "
            "breed score."
        )

    else:

        st.info(
            "Grad-CAM is available for CNN "
            "and ResNet models."
        )

    # ========================================
    # Optional owner-provided DNA comparison
    # ========================================

    st.divider()

    st.subheader("Optional DNA test comparison")

    dna_input = st.text_input(
        "Enter verified DNA breed names separated by commas",
        placeholder="Beagle, Boxer, Labrador Retriever"
    )

    if dna_input.strip():

        from src.mixed_evaluate import (
            canonical_breed,
            calculate_metrics
        )

        from src.data import get_species

        actual = [
            canonical_breed(b)
            for b in dna_input.split(",")
            if b.strip()
        ]

        predicted = [
            canonical_breed(p["breed"])
            for p in result["predictions"]
        ]

        vocabulary = {
            canonical_breed(b)
            for b in predictor.classes
            if get_species(b) == result["selected_species"]
        }

        metrics = calculate_metrics(
            predicted,
            actual,
            vocabulary,
            k=5
        )

        x, y, z = st.columns(3)

        x.metric(
            "Precision@5",
            f"{metrics['precision_at_5']:.1%}"
        )

        y.metric(
            "Recall@5",
            f"{metrics['recall_at_5']:.1%}"
        )

        z.metric(
            "Supported breed coverage",
            f"{metrics['breed_coverage']:.1%}"
        )

        st.write(
            "Matching breeds:",
            ", ".join(
                sorted(set(predicted) & set(actual))
            ) or "None"
        )

    st.caption(
        "PawPrint AI estimates visual breed resemblance. "
        "Its predictions do not establish mixed-breed status, "
        "genetic ancestry percentages, health risks, "
        "or behavioral traits."
    )


# ========================================
# Model performance page
# ========================================

def show_performance_page():

    st.title("Model Performance")

    comparison_path = Path(
        "results/model_comparison.csv"
    )

    if not comparison_path.exists():

        st.info(
            "Run final model evaluation to generate results."
        )

        st.code(
            "uv run python -m src.evaluate --split test"
        )

        return

    df = pd.read_csv(comparison_path)

    selected_metrics = st.multiselect(
        "Select evaluation metrics",
        [
            "top1_accuracy",
            "top3_accuracy",
            "top5_accuracy",
            "macro_f1",
            "cat_accuracy",
            "dog_accuracy",
            "species_accuracy"
        ],
        default=[
            "top1_accuracy",
            "top5_accuracy",
            "macro_f1"
        ]
    )

    if selected_metrics:

        plot_df = df.melt(
            id_vars="model",
            value_vars=selected_metrics,
            var_name="metric",
            value_name="score"
        )

        fig = px.bar(
            plot_df,
            x="model",
            y="score",
            color="metric",
            barmode="group"
        )

        fig.update_layout(
            yaxis_range=[0, 1]
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.subheader("Evaluation results")

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )

    chosen_model = st.selectbox(
        "Inspect a model",
        df["model"].tolist()
    )

    history_path = Path(
        f"results/{chosen_model}_history.csv"
    )

    if history_path.exists():

        history = pd.read_csv(history_path)

        st.subheader("Training and validation loss")

        st.line_chart(
            history.set_index("epoch")[
                ["train_loss", "val_loss"]
            ]
        )

        st.subheader("Training and validation accuracy")

        st.line_chart(
            history.set_index("epoch")[
                ["train_accuracy", "val_accuracy"]
            ]
        )

    cm_path = Path(
        f"results/{chosen_model}_test_confusion.png"
    )

    if cm_path.exists():

        st.subheader("Breed confusion matrix")

        st.image(
            str(cm_path),
            use_container_width=True
        )

    prediction_path = Path(
        f"results/{chosen_model}_test_predictions.csv"
    )

    if prediction_path.exists():

        predictions = pd.read_csv(prediction_path)

        errors = predictions[
            predictions["correct"] == False
        ].sort_values(
            "confidence",
            ascending=False
        )

        st.subheader("High-confidence prediction errors")

        st.dataframe(
            errors.head(20),
            use_container_width=True
        )


# ========================================
# External DNA evaluation page
# ========================================

def show_dna_page():

    st.title("Mixed-Breed DNA Evaluation")

    st.write(
        "This analysis compares visual breed predictions "
        "against reported DNA ancestry labels."
    )

    metrics_path = Path(
        "results/mixed_breed_metrics.csv"
    )

    predictions_path = Path(
        "results/mixed_breed_predictions.csv"
    )

    if not metrics_path.exists():

        st.info(
            "External DNA evaluation has not been run yet."
        )

        return

    df = pd.read_csv(metrics_path)

    st.dataframe(
        df,
        use_container_width=True
    )

    fig = px.bar(
        df,
        x="model",
        y=[
            "recall_at_5",
            "supported_recall_at_5",
            "mean_breed_coverage"
        ],
        color_discrete_sequence=[
            "#4A9787",
            "#748DAF",
            "#C2A376"
        ],
        barmode="group",
        facet_col="species"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    if predictions_path.exists():

        predictions = pd.read_csv(
            predictions_path
        )

        st.subheader("Individual pet case studies")

        st.dataframe(
            predictions,
            use_container_width=True
        )

    st.warning(
        "Agreement with reported DNA labels does not "
        "establish that image classification can "
        "determine genetic ancestry percentages."
    )


# ========================================
# Navigation
# ========================================

st.sidebar.title("🐾 PawPrint AI")

page = st.sidebar.radio(
    "Navigation",
    [
        "Pet Identification",
        "Model Performance",
        "DNA Comparison"
    ]
)

if page == "Pet Identification":

    show_prediction_page()

elif page == "Model Performance":

    show_performance_page()

else:

    show_dna_page()
