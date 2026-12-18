# BloodMNIST Classifier

Klasyfikacja **8 typów krwinek obwodowych** na zbiorze [BloodMNIST](https://medmnist.com/) (MedMNIST v2): EDA, modele klasyczne (scikit-learn), **ResNet-18** (PyTorch), Grad-CAM / SHAP, demo **Streamlit**, raport z przedmiotu UMwDM.

> **Uwaga:** Dataset MedMNIST nie jest przeznaczony do użycia klinicznego. Obrazy 28×28 nie odzwierciedlają pełnej diagnostyki morfologii krwi.

## Zespół

| Rola | Osoba | Zakres |
|------|--------|--------|
| O1 — Data Lead | **Mateusz Fudala** | EDA, pipeline danych, `data_contract` |
| O2 — Classical ML | **Julia Golonka** | LR, SVM, RF, tuning CV |
| O3 — Deep Learning | **Marcin Fortuna** | ResNet-18, trening, benchmark |
| O4 — XAI & integracja | **Karol Gacoń** | Grad-CAM, SHAP, Streamlit, raport |

**Repo:** https://github.com/karolgacon/bloodmnist-classifier

**Postęp:** [docs/PROGRESS.yaml](docs/PROGRESS.yaml) · **Agenci AI:** [docs/AGENTS.md](docs/AGENTS.md) · **GitHub:** [docs/GITHUB_SETUP.md](docs/GITHUB_SETUP.md)

Plan: [docs/PLAN_IMPLEMENTACJI.md](docs/PLAN_IMPLEMENTACJI.md) · Role: [docs/ROLES.md](docs/ROLES.md)

## Dataset

- **BloodMNIST:** 17 092 obrazy RGB 28×28, 8 klas
- Split (oficjalny): train **11 959** | val **1 712** | test **3 421**
- Instalacja: `pip install medmnist`

## Instalacja

```bash
cd bloodmnist-classifier
python -m venv .venv
.venv\Scripts\activate   # Windows
pip install -r requirements.txt
```

Uruchamiaj skrypty i testy z **katalogu głównego** repozytorium (import pakietu `src`).
Wersje bibliotek użyte podczas D20 zapisano w [requirements-d20.txt](requirements-d20.txt).

```bash
python -m pytest tests/
```

## Wyniki

Szczegóły i statusy zadań: **`python scripts/progress_summary.py`** lub [docs/PROGRESS.yaml](docs/PROGRESS.yaml).

Na oficjalnym teście (3 421 obrazów) ResNet-18 osiągnął macro F1 **0,9543** i accuracy **0,9585**. Najlepszy model klasyczny, SVM RBF, uzyskał macro F1 **0,8482**. [Ranking wszystkich modeli](reports/results/leaderboard.csv)

[Raport DOCX](reports/raport_koncowy_umwdm.docx) · [Raport PDF](reports/raport_koncowy_umwdm.pdf) · [Prezentacja](reports/prezentacja_umwdm.pptx)

## Uruchomienie

```bash
python -m streamlit run src/app/streamlit_app.py
```

Aplikacja wyświetla metryki walidacji i testu oraz pozwala wybrać obraz z galerii lub przesłać własny plik. ResNet-18 i Grad-CAM korzystają z `models/best_cnn.pt` w repozytorium. Aby włączyć również predykcję SVM, odtwórz potok na zbiorze treningowym poleceniem `python scripts/refit_frozen_sklearn.py`.

Ranking i galerie testowe można ponownie wygenerować z zapisanych rekordów i etykiet:

```bash
python scripts/make_results_table.py --split test
python scripts/error_analysis.py --split test --model sklearn
python scripts/error_analysis.py --split test --model cnn
```

Przebieg ewaluacji i pochodzenie artefaktów opisano w [dokumentacji D20](docs/D20_TEST_DAY.md) i [statusie O4](docs/O4_STATUS.md).

## Cytowania

- Yang, J. et al. MedMNIST v2. *Scientific Data*, 2023.
- Acevedo, A. et al. Dataset of microscopic peripheral blood cell images.

## Licencja

MIT — see [LICENSE](LICENSE).
