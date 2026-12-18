"""BloodMNIST educational demo."""
import sys
from pathlib import Path
from pickle import UnpicklingError
from threading import Lock

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import CLASS_NAMES_EN, CLASS_NAMES_PL, NUM_CLASSES, RANDOM_SEED
from src.data.datasets import get_val_test_transform
from src.data.load import load_numpy_split
from src.evaluation.leaderboard import SPLIT_LABELS, load_records, ranked_records
from src.explain.gradcam import gradcam, overlay_gradcam
from src.explain.inference import CNN_WEIGHTS, cnn_probabilities, load_cnn, prepare_image, sklearn_probabilities
from src.models.train_sklearn import BEST_MODEL_PATH, MODEL_LABELS_PL, load_best_sklearn

MODEL_NAMES_PL = {**MODEL_LABELS_PL, "resnet18": "ResNet-18", "resnet18_no_aug": "ResNet-18 bez augmentacji"}
METRIC_NAMES_PL = {
    "accuracy": "Accuracy",
    "balanced_accuracy": "Balanced accuracy",
    "f1_macro": "Macro F1",
    "auc_macro_ovr": "Macro AUC OvR",
}


@st.cache_resource
def cached_model(path: Path, version: int):
    if path == CNN_WEIGHTS:
        return load_cnn(path), Lock()
    return load_best_sklearn(path), Lock()


@st.cache_data(show_spinner="Wczytywanie BloodMNIST…")
def gallery_split(split: str):
    return load_numpy_split(split)


def choose_image(records: list[dict]):
    completed_test = {"resnet18", *MODEL_LABELS_PL} <= {
        record["model_name"] for record in ranked_records(records, "test")
    }
    sources = {"Galeria walidacyjna": "val"}
    if completed_test:
        sources["Galeria testowa"] = "test"
    choice = st.radio("Źródło obrazu", [*sources, "Własny obraz"], horizontal=True)
    if choice == "Własny obraz":
        upload = st.file_uploader("Wybierz obraz komórki", type=["png", "jpg", "jpeg", "webp"])
        if upload:
            try:
                with Image.open(upload) as source:
                    return prepare_image(source), None
            except (OSError, ValueError, Image.DecompressionBombError):
                st.error("Plik nie jest obsługiwanym obrazem lub jest uszkodzony.")
        return None, None

    try:
        images, labels = gallery_split(sources[choice])
    except (OSError, RuntimeError) as error:
        st.warning(f"Nie udało się wczytać galerii. Możesz przesłać własny obraz. {error}")
        return None, None
    label = st.selectbox("Prawdziwa klasa", list(CLASS_NAMES_PL), format_func=CLASS_NAMES_PL.get)
    pool = np.flatnonzero(labels == label)
    rng = np.random.default_rng(RANDOM_SEED)
    indices = sorted(rng.choice(pool, size=min(8, len(pool)), replace=False).tolist())
    index = st.selectbox("Próbka", indices, format_func=lambda value: f"Obraz #{value}")
    return Image.fromarray(images[index]), label


def show_top_three(probabilities):
    top = np.argsort(-probabilities, kind="stable")[:3]
    for label in top:
        score = float(probabilities[label])
        st.progress(score, text=f"{CLASS_NAMES_PL[label]}  {score:.1%}")


def sklearn_model_label(model):
    estimator = getattr(model, "named_steps", {}).get("model", model)
    model_ids = {"LogisticRegression": "logistic_regression", "RandomForestClassifier": "random_forest"}
    estimator_name = type(estimator).__name__
    model_id = model_ids.get(estimator_name)
    if estimator_name == "SVC" and estimator.kernel == "rbf":
        model_id = "svm_rbf"
    label = MODEL_LABELS_PL.get(model_id)
    return f"{label} (model klasyczny)" if label else "Model klasyczny"


def show_metrics(records):
    if not records:
        st.info("Wyniki pojawią się po zapisaniu metryk modeli w reports/results/.")
        return
    splits = [split for split in ("test", "val") if ranked_records(records, split)]
    split = st.selectbox("Zbiór", splits, format_func=SPLIT_LABELS.get)
    ranked = ranked_records(records, split)
    rows = [
        {"Model": MODEL_NAMES_PL.get(record["model_name"], record["model_name"]),
         **{label: record["metrics"][key] for key, label in METRIC_NAMES_PL.items()}}
        for record in ranked
    ]
    table = pd.DataFrame(rows).set_index("Model")
    st.dataframe(table.round(4))
    st.bar_chart(table[["Macro F1"]])

    with_cm = [record for record in ranked if np.shape(record.get("confusion_matrix")) == (NUM_CLASSES, NUM_CLASSES)]
    if with_cm:
        name = st.selectbox(
            "Macierz pomyłek dla modelu",
            [record["model_name"] for record in with_cm],
            format_func=lambda value: MODEL_NAMES_PL.get(value, value),
        )
        selected = next(record for record in with_cm if record["model_name"] == name)
        cm = np.asarray(selected["confusion_matrix"])
        fractions = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        names = list(CLASS_NAMES_PL.values())
        display = pd.DataFrame(
            [[f"{share:.1%} ({count})" for share, count in zip(row, counts)] for row, counts in zip(fractions, cm)],
            index=names, columns=names,
        )
        st.caption("Wiersze — klasa prawdziwa. Kolumny — predykcja. W komórce podano udział w wierszu i liczność.")
        st.dataframe(display)
        report = selected.get("classification_report", {})
        per_class = {
            CLASS_NAMES_PL[idx]: report[name]
            for idx, name in CLASS_NAMES_EN.items()
            if name in report
        }
        if per_class:
            st.subheader("Metryki według klas")
            st.dataframe(pd.DataFrame.from_dict(per_class, orient="index").round(4))


def show_gradcam(image):
    st.subheader("Grad-CAM dla ResNet-18")
    st.write("Ciepłe kolory na mapie wskazują obszary obrazu, które wspierają wynik ResNet-18 dla wybranego typu komórki.")
    if not CNN_WEIGHTS.is_file():
        st.info("Grad-CAM będzie dostępny po dodaniu models/best_cnn.pt.")
        return
    if image is None:
        st.info("Wybierz obraz w zakładce Predykcja.")
        return

    requested = st.selectbox(
        "Typ komórki do wyjaśnienia", [None, *CLASS_NAMES_PL],
        format_func=lambda value: CLASS_NAMES_PL.get(value, "Typ wskazany przez ResNet-18"),
    )
    generate = st.button("Pokaż mapę Grad-CAM")
    try:
        version = CNN_WEIGHTS.stat().st_mtime_ns
        selection = (image.tobytes(), requested, version)
        if generate:
            model, lock = cached_model(CNN_WEIGHTS, version)
            with lock:
                heatmap, target = gradcam(model, get_val_test_transform()(image), requested)
            overlay = overlay_gradcam(image, heatmap)
            st.session_state["gradcam_result"] = (selection, overlay, target)

        result = st.session_state.get("gradcam_result")
        if result is not None and result[0] == selection:
            _, overlay, target = result
            st.image(
                [panel.resize((224, 224), Image.Resampling.NEAREST) for panel in (image, overlay)],
                caption=["Obraz wejściowy", f"Grad-CAM — {CLASS_NAMES_PL[target]}"],
                width=224,
            )
    except (OSError, ValueError, RuntimeError, TypeError, KeyError, AttributeError, UnpicklingError) as error:
        st.error(f"Grad-CAM jest niedostępny. {error}")


def main():
    st.set_page_config(page_title="BloodMNIST Classifier", layout="wide")
    st.title("BloodMNIST Classifier")
    st.caption("Klasyfikacja ośmiu typów krwinek na obrazach mikroskopowych 28 × 28")
    st.warning("Demo ma charakter edukacyjny. BloodMNIST nie jest przeznaczony do zastosowań klinicznych.")
    try:
        records = load_records()
        metrics_error = None
    except (OSError, ValueError, KeyError, TypeError) as error:
        records = []
        metrics_error = error

    tab_pred, tab_metrics, tab_xai, tab_about = st.tabs(
        ["Predykcja", "Metryki", "Wyjaśnialność", "O projekcie"]
    )
    with tab_pred:
        image_column, results_column = st.columns([1, 1], gap="large")
        with image_column:
            image, label = choose_image(records)
            if image is not None:
                caption = CLASS_NAMES_PL[label] if label is not None else "Wejście modelu"
                st.image(image.resize((224, 224), Image.Resampling.NEAREST), caption=caption, width=224)
        with results_column:
            st.subheader("Przewidywane typy komórek")
            st.caption("Procenty dotyczą wybranego obrazu. Każdy model pokazuje trzy najwyższe wyniki spośród ośmiu typów.")
            for name, path, predictor in (
                ("ResNet-18 (sieć neuronowa)", CNN_WEIGHTS, cnn_probabilities),
                ("Model klasyczny", BEST_MODEL_PATH, sklearn_probabilities),
            ):
                if not path.is_file():
                    st.info(f"{name} będzie dostępny po dodaniu {path.name} do katalogu models/.")
                    continue
                if image is not None:
                    try:
                        model, lock = cached_model(path, path.stat().st_mtime_ns)
                        with lock:
                            scores = predictor(model, np.asarray(image)[None])[0]
                        if path == BEST_MODEL_PATH:
                            name = sklearn_model_label(model)
                        st.markdown(f"**{name}**")
                        show_top_three(scores)
                    except (OSError, ValueError, RuntimeError, TypeError, KeyError, AttributeError, UnpicklingError) as error:
                        st.error(f"Predykcja modelu jest niedostępna. {error}")

    with tab_metrics:
        if metrics_error is not None:
            st.error(f"Nie udało się odczytać metryk. {metrics_error}")
        else:
            show_metrics(records)

    with tab_xai:
        show_gradcam(image)

    with tab_about:
        st.write("BloodMNIST zawiera 17 092 obrazy RGB. Oficjalny podział ma 11 959 próbek treningowych, "
                 "1 712 walidacyjnych i 3 421 testowych.")
        st.write("Zespół: Mateusz (dane), Julia (modele klasyczne), Marcin (CNN), Karol Gacoń (XAI i integracja).")
        st.markdown(
            "- [Yang i in., MedMNIST v2, Scientific Data (2023)](https://doi.org/10.1038/s41597-022-01721-8)\n"
            "- [Acevedo i in., zbiór obrazów krwinek, Data in Brief (2020)](https://doi.org/10.1016/j.dib.2020.105474)"
        )
        st.caption("Rozdzielczość i dobór próbek ograniczają sposób interpretacji wyników.")


main()
