# 3. Modelowanie i ewaluacja — CNN (O3)

> **Status szkicu:** sekcje 3.6–3.10 opisują walidację. Sekcja 3.11 podaje jednorazową ewaluację testową zamrożonego CNN.

## 3.6. Architektura

Główny model to ResNet-18 w wariancie MedMNIST dla obrazów 28×28 (`src/models/resnet.py`, `build_resnet18`). Stem 7×7 ze skokiem 2 oraz max-pool na wejściu zastąpiono konwolucją 3×3 ze skokiem 1 i warstwą `Identity`. Dzięki temu bloki residualne dostają mapę w pełnej rozdzielczości wejścia. Ostatni blok przestrzenny to `layer4[-1]` (punkt zaczepienia Grad-CAM po stronie O4). Głowa ma 8 logitów, po jednej klasie BloodMNIST. Wag ImageNet nie używano.

Wejście jest znormalizowane średnią i odchyleniem policzonymi na zbiorze treningowym (kontrakt O1), nie statystykami ImageNet. Augmentacja, gdy włączona, działa tylko na train: obrót ±15°, oba flipy i lekki `ColorJitter`.

## 3.7. Trening i early stopping

Optymalizator to Adam, batch 64, najwyżej 50 epok, ziarno 42. Funkcja straty to entropia krzyżowa bez ważenia klas. Early stopping (patience 10) śledzi stratę na walidacji i przywraca wagi epoki o najniższej wartości. Pętla czyta train i val (`src/models/train_cnn.py`). Krzywe straty zwycięskiego biegu są na rysunku `reports/figures/cnn_learning_curves.png`, a liczby epok w `reports/results/val/cnn_train_log.csv`.

Wybrany bieg (sekcja 3.8, z augmentacją) osiągnął najniższą stratę walidacyjną 0,093 w epoce 32 i zatrzymał się po epoce 42.

## 3.8. Strojenie

Przeszukano siatkę 9 par: lr ∈ {10⁻⁴, 10⁻³, 10⁻²} oraz weight decay ∈ {10⁻⁵, 10⁻⁴, 10⁻³}. Każdy bieg miał augmentację, ten sam seed i ten sam limit epok. Kryterium wyboru było macro F1 na walidacji. Próby są w `reports/results/cnn_tuning.json`.

Najlepsza para to lr = 0,001 i weight decay = 10⁻⁵ (macro F1 0,962). Sąsiednie pary przy lr = 0,001 i 10⁻⁴ zostają w przedziale 0,945–0,958. lr = 0,01 wypada słabiej, a najsłabsza para (lr = 0,01, weight decay = 10⁻³) schodzi do macro F1 0,846. Domyślne weight decay 10⁻⁴ przy lr = 0,001 dało 0,954, więc siatka poprawiła wynik o około 0,8 pp.

## 3.9. Ablacja augmentacji

Ten sam przepis (architektura, lr = 0,001, weight decay = 10⁻⁵, seed 42) puszczono bez augmentacji.

| Wariant | Najlepsza epoka | Strata val | Accuracy | Balanced acc. | Macro F1 | Macro AUC |
|---|---:|---:|---:|---:|---:|---:|
| Z augmentacją | 32 | 0,093 | 0,966 | 0,960 | 0,962 | 0,999 |
| Bez augmentacji | 12 | 0,185 | 0,948 | 0,936 | 0,942 | 0,997 |

Augmentacja podnosi macro F1 o 2,0 pp i obniża stratę walidacyjną. Bieg bez niej wcześniej się zatrzymuje (epoka 12), co pasuje do szybszego dopasowania do niezaburzonych obrazów treningowych.

Jako `models/best_cnn.pt` zapisano wariant z augmentacją, ponieważ na walidacji miał wyższe macro F1 (0,962 wobec 0,942). Konfiguracja jest w `reports/results/cnn_frozen_config.json`.

## 3.10. Wyniki na zbiorze walidacyjnym

Metryki wybranego ResNet-18 (1 712 obrazów val): accuracy 0,966, balanced accuracy 0,960, macro F1 0,962, macro AUC 0,999. Macierz pomyłek jest w `reports/results/val/cnn_resnet18.json`.

**Tabela 3.4.** F1 klas na walidacji dla zamrożonego ResNet-18.

| Klasa | F1 |
|---|---:|
| Bazofil | 0,929 |
| Eozynofil | 0,995 |
| Erytroblast | 0,970 |
| Niedojrzałe granulocyty | 0,920 |
| Limfocyt | 0,967 |
| Monocyt | 0,937 |
| Neutrofil | 0,982 |
| Płytka krwi | 0,996 |

Najsłabsze klasy to niedojrzałe granulocyty i bazofil. Najpewniejsze są płytka krwi i eozynofil. Na tej samej walidacji najlepszy model klasyczny (SVM RBF) miał macro F1 0,858, więc CNN jest wyżej o około 10 pp. To porównanie walidacyjne, nie wynik testu.

## 3.11. Benchmark i zbiór testowy

Zamrożony checkpoint oceniono raz na oficjalnym teście (3 421 obrazów). Hiperparametry w `reports/results/cnn_resnet18.json` są tym samym obiektem co `reports/results/cnn_frozen_config.json`: Adam, lr 0,001, weight decay 10⁻⁵, augmentacja, seed 42, najlepsza epoka 32. Predykcje: `reports/results/test_predictions/cnn_resnet18.npy`.

| | Accuracy | Balanced acc. | Macro F1 | Macro AUC |
|---|---:|---:|---:|---:|
| ResNet-18, test | 0,9585 | 0,950 | 0,954 | 0,9979 |
| MedMNIST v2, ResNet-18 @28 | 0,958 | — | — | 0,998 |

Accuracy jest o 0,0005 wyższa od opublikowanej, macro-AUC o 0,00005 niższa. Po zaokrągleniu do trzech miejsc obie liczby pokrywają się z benchmarkiem (0,958 i 0,998). Próg planu, accuracy testu co najmniej 0,93, jest spełniony. Rozjazd jest mniejszy niż typowa różnica między walidacją (accuracy 0,966, macro-AUC 0,999) a testem.

Na teście najniższe F1 mają niedojrzałe granulocyty (0,907) i monocyt (0,912); bazofil ma 0,935. Najwyższe są płytka krwi (0,999) i eozynofil (0,994). Macierz pomyłek jest w rekordzie testowym.
