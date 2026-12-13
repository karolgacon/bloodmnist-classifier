# O3 — Marcin

| Zadanie | Wynik | Warunek zamknięcia |
|---|---|---|
| O3-01 ResNet-18 | `build_resnet18` buduje ResNet-18 ze stemem 3×3 i `Identity` zamiast max-pool. Forward `(2, 3, 28, 28)` daje `(2, 8)`, jest `layer4[-1]`. | Ukończone. |
| O3-02 Pętla treningu | Adam, batch 64, seed 42, early stopping na val loss. Log `reports/results/val/cnn_train_log.csv` i rekord `cnn_resnet18.json` (`split: val`). | Ukończone. |
| O3-03 Tuning | Siatka 9 par. Wybrano lr 0,001 i weight decay 10⁻⁵ (val macro F1 0,962). Próby w `reports/results/cnn_tuning.json`. | Ukończone. |
| O3-04 Ablacja | Ta sama para: z augmentacją macro F1 0,962, bez 0,942. | Ukończone. Jako `models/best_cnn.pt` zapisano wariant z augmentacją, ponieważ na walidacji miał wyższe macro F1 (0,962 wobec 0,942). |
| O3-05 Checkpoint | `models/best_cnn.pt` ładuje się przez `load_cnn`, 8 logitów, `predict_proba` sumuje się do 1. Konfiguracja w `reports/results/cnn_frozen_config.json`. Powtórna ocena val zgodna z rekordem. Plików D20 nie zapisano. | Ukończone. |
| O3-06 Benchmark | Test: accuracy 0,9585, macro-AUC 0,9979, macro F1 0,954. Wobec benchmarku 0,958 i 0,998 różnica mieści się w zaokrągleniu do trzech miejsc. Hiperparametry zgodne z `cnn_frozen_config.json`. | Ukończone. Próg accuracy ≥ 0,93 jest spełniony. Komentarz galerii błędów zostaje przy O4-03. |
| O3-07 Tekst CNN | `reports/text/03_modelowanie_cnn.md`: architektura, early stopping, seed, metryki val, ablacja i rysunek `reports/figures/cnn_learning_curves.png`. Bez metryk testu. | Ukończone. |

## Kolejność i walidacja

Implementacja idzie w kolejności O3-01 → O3-02 → O3-03 → O3-04 → O3-05 → O3-07. O3-06 startuje dopiero wtedy, gdy rekord testowy z D20 już istnieje. Przed każdym krokiem sprawdzić bramkę poprzedniego. Krok jest zamknięty, gdy bramka „po zmianie” przechodzi; inaczej nie zaczynać następnego.

| Krok | Przed rozpoczęciem | Po zmianie |
|---|---|---|
| O3-01 | `docs/data_contract.md` §3 i §5 są aktualnym API. `python -m pytest tests/test_data.py tests/test_imports.py` przechodzi. `build_resnet18` jest stubem. | `build_resnet18(8)` ma `layer4[-1]`. Tensor `(2, 3, 28, 28)` daje logity `(2, 8)`. Pierwsza konwolucja ma jądro 3×3 i przed blokami residualnymi nie ma max-pool. Istniejące testy przechodzą. |
| O3-02 | Bramka O3-01. W `src/config.py` są `RANDOM_SEED`, `CNN_BATCH_SIZE`, `CNN_EPOCHS`, `CNN_LR`, `CNN_WEIGHT_DECAY`, `CNN_EARLY_STOPPING_PATIENCE`. | Log CSV ma co najmniej jedną epokę loss train i val. Early stopping zachowuje epokę o najniższym val loss. Rekord `reports/results/val/cnn_resnet18.json` ma pola `metrics_schema.json` i `split: val`. W `src/models/train_cnn.py` i `scripts/train_cnn.py` split test nie występuje. |
| O3-03 | Bramka O3-02. Ten sam seed powtarza bieg walidacyjny. | Plik prób zawiera lr, weight decay i wybraną parę. Żadna próba nie ma metryk splitu test. Rekord val zwycięzcy ma tę parę w `hyperparameters`. |
| O3-04 | Bramka O3-03. Wybrana para jest zapisana. `get_dataloaders(..., augment=False)` pochodzi z kontraktu O1. | Dwa rekordy val różnią się flagą augmentacji, a architektura, lr, weight decay i seed są wspólne. Jedno zdanie wskazuje wariant zapisywany jako `best_cnn.pt`. |
| O3-05 | Bramka O3-04. Wiadomo, który bieg jest finalny. | `load_cnn()` zwraca model w trybie `eval` z `layer4[-1]` i ośmioma logitami. `predict_proba` na jednym tensorze CHW daje osiem klas sumujących się do 1. Ocena val odtwarza rekord finalnego biegu. `reports/results/cnn_frozen_config.json` jest niepustym obiektem JSON. Nie powstają `reports/results/cnn_resnet18.json` ani `reports/results/test_predictions/cnn_resnet18.npy`. |
| O3-07 | Bramki O3-02, O3-04 i O3-05: log, ablacja, checkpoint i JSON konfiguracji. Plik O2 `03_modelowanie_klasyczne.md` zostaje bez edycji. | `reports/text/03_modelowanie_cnn.md` opisuje architekturę, early stopping, seed, metryki val i ablację oraz wskazuje rysunek krzywych z logu. Nie podaje metryk testu. |
| O3-06 | D20 zapisane przez procedurę z `docs/D20_TEST_DAY.md`: istnieje `reports/results/cnn_resnet18.json` ze splitem test. Konfiguracja w tym rekordzie jest tą samą, którą O3-05 zamroził. | Tekst O3 podaje accuracy i macro-AUC CNN obok 0,958 i 0,998 oraz omawia różnicę. Hiperparametry względem `cnn_frozen_config.json` są te same. |

## Zależności i granica roli

Wejście O3 jest gotowe po stronie danych: O1-03 i O1-05 mają status `done` (`get_dataloaders`, `docs/data_contract.md`). Milestone D3 pozostaje `in_progress` do potwierdzenia O2 i O3; samo O3 nie ustawia mu statusu `done`. D17 zostaje kamieniem zespołowym: O3 oddaje zamrożony JSON CNN, a status milestone zmienia się po akceptacji O2 i O3. D20 jest `blocked` i prowadzi je O4.

Po O3-05 Karol bierze `build_resnet18` i `models/best_cnn.pt` do O4-01 (mapy Grad-CAM) oraz do gałęzi CNN w aplikacji. Galerie błędów, leaderboard testowy i skład raportu końcowego zostają przy O4.

Plan wymienia własną sieć CNN jako opcję edukacyjną. W `PROGRESS.yaml` nie ma dla niej identyfikatora, więc nie wchodzi do kolejki O3-01–O3-07.

## Punkt startowy

Zamrożony bieg: ResNet-18, Adam, lr 0,001, weight decay 10⁻⁵, batch 64, seed 42, augmentacja włączona, najlepsza epoka 32. Na walidacji accuracy 0,966, balanced accuracy 0,960, macro F1 0,962, macro AUC 0,999. Normalizacja to statystyki train z kontraktu O1, nie ImageNet. Zamrożony `models/best_cnn.pt` wchodzi do gita, żeby dało się wczytać model bez treningu. Pozostałe `models/*.pt` zostają lokalne.
