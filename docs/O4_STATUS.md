# O4 — Karol Gacoń

| Zadanie | Wynik | Warunek zamknięcia |
|---|---|---|
| O4-01 Grad-CAM | Implementacja i testy na zastępczym modelu PyTorch. | O3-01/O3-05 — architektura projektu i zamrożony checkpoint. Sprawdzić mapy na CNN projektu. |
| O4-02 SHAP | Kernel SHAP dla SVM RBF na 150 składowych PCA. Tło z train, objaśnienia dla 16 obrazów val. | Ukończone. |
| O4-03 Analiza błędów | Macierz, pary pomyłek i galeria na walidacji SVM. Skrypt CNN/test korzysta z predykcji zapisanych podczas D20. | O3-05 i D20 — wygenerować galerie finalne i skomentować mapy CNN. |
| O4-04 Streamlit | Cztery zakładki, upload/galeria, top 3, metryki, macierz i ekran Grad-CAM. Sprawdzono gałąź sklearn. | Ukończona integracja aplikacji. Weryfikacja gałęzi CNN z wagami projektu należy do O4-01. |
| O4-05 Leaderboard | CSV i wykres macro F1 czterech modeli klasycznych na val. Skrypt obsługuje test jako osobny zbiór. | D20 — komplet metryk testowych O2 i O3 do tabeli końcowej. |
| O4-06 Test day | Przygotowano [checklistę D20](D20_TEST_DAY.md) oraz zapis predykcji umożliwiający analizę bez ponownego liczenia metryk. | Zespół potwierdza D3/D10/D17, przekazuje zamrożone wagi i wspólnie ustala termin sesji. |
| O4-07 Raport | Złożono roboczy raport i opracowano wstęp, interpretację SVM, opis aplikacji, wnioski i załącznik. | Brakuje szablonu `Raport Końcowy Przykład.docx` w repozytorium, tekstu O3-06/O3-07, wyników ablacji O3-04 i wyników D20. |

## Pochodzenie wyników walidacyjnych

Wagi SVM odtworzono na oficjalnym train z parametrów `best_params` zapisanych w `sklearn_tuning.json`, z `probability=True` i seedem 42. Predykcje użyte w analizie błędów dały tę samą macierz, accuracy, balanced accuracy i macro F1 co rekord O2. Macro AUC zmieniło się o około 0,00000023 po odtworzeniu wag. Tabelę zaczerpnięto z oryginalnego rekordu O2.

Przetestowana konfiguracja O4 obejmowała Python 3.11.9, NumPy 2.2.6, scikit-learn 1.7.2, MedMNIST 3.0.2, PyTorch 2.14.1+cpu, torchvision 0.29.2, SHAP 0.49.1 i Streamlit 1.68.0.
