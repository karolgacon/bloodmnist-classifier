# O4 — Karol Gacoń

| Zadanie | Wynik |
|---|---|
| O4-01 Grad-CAM | Mapy zweryfikowane na zamrożonym `models/best_cnn.pt`. Opublikowano galerie dziewięciu pomyłek i trzech trafień z oficjalnego testu. |
| O4-02 SHAP | Kernel SHAP dla SVM RBF na 150 składowych PCA. Osiem obrazów tła z train, objaśnienia dla 16 obrazów val. |
| O4-03 Analiza błędów | Macierze z procentami, najczęstsze pary i galerie CNN i SVM na oficjalnym teście. Raport opisuje każdą mapę Grad-CAM z galerii. |
| O4-04 Streamlit | W Chrome sprawdzono cztery zakładki, oba zamrożone modele, obie galerie oraz obsługę poprawnego i uszkodzonego pliku. Mapa Grad-CAM pozostaje widoczna po zmianie metryk dla tej samej próbki i klasy. |
| O4-05 Leaderboard | Ranking wszystkich pięciu modeli według macro F1 i wykres na wspólnym zbiorze testowym. |
| O4-06 Test day | Zachowano opublikowany wynik O3 i wykonano końcową ewaluację czterech modeli O2. Szczegóły w [dokumentacji D20](D20_TEST_DAY.md). |
| O4-07 Raport | Złożono końcowy DOCX na szablonie z materiałów zajęć, PDF i prezentację. |

## Artefakty

- [Ranking testowy](../reports/results/leaderboard.csv) i [manifest modeli D17](../reports/results/d20_frozen_models.json)
- [Galeria CNN](../reports/figures/errors/test/cnn_resnet18/) i [galeria SVM](../reports/figures/errors/test/sklearn_svm_rbf/)
- [Raport DOCX](../reports/raport_koncowy_umwdm.docx), [raport PDF](../reports/raport_koncowy_umwdm.pdf) i [prezentacja](../reports/prezentacja_umwdm.pptx)

## Pochodzenie wyników

Analiza SHAP korzysta z SVM odtworzonego na oficjalnym train z parametrów zapisanych w `sklearn_tuning.json`, z `probability=True` i seedem 42. Po odtworzeniu macierz, accuracy, balanced accuracy i macro F1 na walidacji zgadzały się z rekordem O2. Macro AUC zmieniło się o około 0,00000023.

Końcowy test modeli klasycznych przeprowadzono na odtworzonych i zamrożonych potokach. Wynik CNN pochodzi z ewaluacji O3. Zestawienie wersji bibliotek i odchyleń walidacyjnych jest w [manifeście](../reports/results/d20_frozen_models.json).
