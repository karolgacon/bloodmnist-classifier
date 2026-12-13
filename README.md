# BloodMNIST Classifier

Klasyfikacja **8 typów krwinek obwodowych** na zbiorze [BloodMNIST](https://medmnist.com/) (MedMNIST v2): EDA, modele klasyczne (scikit-learn), **ResNet-18** (PyTorch), Grad-CAM / SHAP, demo **Streamlit**, raport z przedmiotu UMwDM.

> **Uwaga:** Dataset MedMNIST nie jest przeznaczony do użycia klinicznego. Obrazy 28×28 nie odzwierciedlają pełnej diagnostyki morfologii krwi.

## Zespół

| Rola | Osoba | Zakres |
|------|--------|--------|
| O1 — Data Lead | **Mateusz** | EDA, pipeline danych, `data_contract` |
| O2 — Classical ML | **Julia** | LR, SVM, RF, tuning CV |
| O3 — Deep Learning | **Marcin** | ResNet-18, trening, benchmark |
| O4 — XAI & integracja | **Karol** | Grad-CAM, SHAP, Streamlit, raport |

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

```bash
python -m pytest tests/
```

## Roadmap

Szczegóły i statusy zadań: **`python scripts/progress_summary.py`** lub [docs/PROGRESS.yaml](docs/PROGRESS.yaml).

- [x] Szkielet repozytorium (Faza 1 — większość zadań P1-*)
- [x] Przypisanie ról O1–O4 (P1-07)
- [ ] Push / sync GitHub (P1-08) — po każdej większej zmianie
- [ ] Faza 2: zadania O1-* … O4-* według PROGRESS.yaml
- [ ] Test day (D20)

## Uruchomienie

```bash
python scripts/run_eda.py
python -m streamlit run src/app/streamlit_app.py
```

Aplikacja wyświetla zapisane metryki, galerię walidacyjną BloodMNIST i przyjmuje własne obrazy. Do predykcji klasycznej potrzebuje `models/best_sklearn.joblib` z O2. Można go odtworzyć poleceniem `python scripts/train_sklearn.py`. Predykcja CNN i Grad-CAM korzystają z `models/best_cnn.pt` i architektury O3. Wyniki na walidacji można odtworzyć poleceniami:

```bash
python -m src.explain.shap_sklearn
python scripts/error_analysis.py --split val --model sklearn
python scripts/make_results_table.py --split val
```

Galeria testowa pojawia się po zapisaniu metryk finalnych CNN i wszystkich modeli klasycznych. Procedura końcowej ewaluacji jest w [checkliście D20](docs/D20_TEST_DAY.md), a stan integracji i zależności w [statusie O4](docs/O4_STATUS.md).

## Cytowania

- Yang, J. et al. MedMNIST v2. *Scientific Data*, 2023.
- Acevedo, A. et al. Dataset of microscopic peripheral blood cell images.

## Licencja

MIT — see [LICENSE](LICENSE).
