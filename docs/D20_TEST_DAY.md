# D20 — końcowa ewaluacja BloodMNIST

Karol (O4) koordynuje sesję. Julia (O2) dostarcza zamrożone modele klasyczne, Marcin (O3) dostarcza checkpoint CNN i konfigurację, a Mateusz (O1) weryfikuje zgodność z kontraktem danych.

## Przed sesją

- [ ] D3 — O2 i O3 potwierdzili kontrakt danych. D10 — rekordy walidacyjne O2 i O3 są zgodne z `metrics_schema.json`.
- [ ] D17 — zespół zatwierdził konfiguracje, seed, preprocessing i wagi wszystkich ocenianych modeli. Zapisano commit, wersje bibliotek i SHA-256 zamrożonych plików.
- [ ] Lokalnie dostępne są cztery pliki `models/sklearn_<model>.joblib`, wybrany `models/best_sklearn.joblib` i odpowiadający im `reports/results/sklearn_tuning.json`.
- [ ] O3 dostarczył `models/best_cnn.pt`, implementację `build_resnet18` oraz JSON zamrożonych hiperparametrów. Potwierdzono `layer4[-1]`, wyjście ośmiu logitów i poprawne ładowanie checkpointu na walidacji.
- [ ] Uzgodniono termin, osobę uruchamiającą ewaluację i wspólne miejsce na małe artefakty wynikowe. Potwierdzono, że dane są dostępne, a wyniki D20 dla tych wag jeszcze nie powstały.

## Sesja D20

Użyj oficjalnego testu (3 421 obrazów) wyłącznie do końcowej oceny zamrożonych modeli. Uruchom z katalogu głównego repozytorium po zatwierdzeniu powyższej listy. Zastąp ścieżkę JSON konfiguracją O3.

```bash
python scripts/evaluate_sklearn_test.py --save-predictions
python scripts/evaluate_cnn_test.py --hyperparameters reports/results/cnn_frozen_config.json --confirm-d20
python scripts/make_results_table.py --split test
python scripts/error_analysis.py --split test --model sklearn
python scripts/error_analysis.py --split test --model cnn
```

W razie przerwania sprawdź kompletność zachowanych rekordów i predykcji przed wznowieniem. Uzupełnij wyłącznie brakujące artefakty po uzgodnieniu z zespołem. Zachowane predykcje pozwalają wygenerować macierze i galerie ponownie bez przeliczania metryk. Grad-CAM wymaga obliczenia gradientu dla wybranych obrazów.

## Zamknięcie

- [ ] Zapisano metryki wszystkich modeli na tym samym splicie, `leaderboard.csv`, wykres macro F1, macierze pomyłek i dane per klasa. Suma każdej macierzy wynosi 3 421.
- [ ] W galerii CNN skomentowano do dziewięciu błędów i trzy trafienia. Wnioski odwołują się do par pomyłek i widocznych obszarów Grad-CAM.
- [ ] Uzupełniono raport o wyniki testowe, porównanie CNN z benchmarkiem MedMNIST oraz ablację z raportu O3. Wygenerowano i sprawdzono końcowe pliki DOCX/PDF.
- [ ] Zespół potwierdził, że metryki z testu nie wpłynęły na hiperparametry, preprocessing ani wybór wag. Zaktualizowano D17, D20 i checklistę w `PROGRESS.yaml`.

Aktualne zależności opisano w [O4_STATUS.md](O4_STATUS.md).
