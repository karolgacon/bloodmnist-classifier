# 4. Interpretacja i analiza błędów

## 4.1. SHAP dla SVM RBF

Kernel SHAP [3] zastosowano do prawdopodobieństw zwracanych przez klasyfikator SVM po transformacji pikseli dopasowanym na train skalerem i PCA (150 składowych). Tło tworzyło osiem obrazów treningowych, po jednym z każdej klasy. Wyjaśniono 16 losowo wybranych obrazów walidacyjnych z ziarnem 42. Dla każdej próbki uwzględniono osiem wyjść modelu i obliczono średni bezwzględny wkład każdej składowej.

Największe średnie wkłady miały PC1 (0,088), PC3 (0,042) i PC2 (0,026). Dla przykładu #159 model przypisał klasie eozynofila prawdopodobieństwo 0,996. Względem prawdopodobieństwa bazowego 0,128 największe dodatnie wkłady miały PC3 (+0,367) i PC1 (+0,189). W przypadku #312 najwyższy wynik dla niedojrzałych granulocytów wyniósł 0,505, z największym dodatnim wkładem PC15 (+0,107).

Składowa PCA jest kombinacją wartości pikseli. Wartość SHAP opisuje jej udział w predykcji, a fizyczna interpretacja w kategoriach jądra, cytoplazmy czy ziarnistości wymagałaby dodatkowej analizy. Na kolejność składowych wpływają wielkość próbki, wybór tła i budżet aproksymacji, dlatego wyniki opisują badaną próbkę walidacyjną.

![Rys. 4.1. Średni bezwzględny wkład SHAP 12 najwyżej ocenionych składowych PCA na walidacji.](../figures/errors/val/shap/shap_importance.png)

## 4.2. Analiza błędów SVM

Na teście SVM poprawnie sklasyfikował 2 956 z 3 421 obrazów. Najczęściej przypisywał do niedojrzałych granulocytów monocyty (60 z 284, 21,1%) i bazofile (41 z 244, 16,8%). Niedojrzałe granulocyty najczęściej trafiały do neutrofili (37 z 579, 6,4%). F1 na teście wyniósł 0,735 dla bazofili, 0,752 dla niedojrzałych granulocytów i 0,759 dla monocytów. Klasy te należały też do trudniejszych na walidacji.

Na miniaturach widać, że błędnie klasyfikowane komórki często wypełniają znaczną część kadru i mają podobne ciemnofioletowe obszary. Rozdzielczość 28 × 28 ogranicza widoczność szczegółów, które różnicują klasy.

![Rys. 4.2. Macierz pomyłek SVM RBF na teście. Procenty odnoszą się do liczności klasy prawdziwej.](../figures/errors/test/sklearn_svm_rbf/confusion_matrix.png)

![Rys. 4.3. Dziewięć błędów SVM RBF na teście. Podpisy podają indeks oraz klasę prawdziwą i przewidzianą.](../figures/errors/test/sklearn_svm_rbf/errors.png)

## 4.3. Grad-CAM dla CNN

Grad-CAM [4] korzysta z gradientu logitu względem map aktywacji ostatniego bloku przestrzennego ResNet-18. Średnie przestrzenne gradienty nadają wagi kanałom aktywacji. Dodatnią część sumy ważonej interpoluje się do rozmiaru obrazu i nakłada na próbkę. Mapa wskazuje obszary wspierające wynik konkretnej klasy w bieżącym modelu i zależy od przestrzennej rozdzielczości warstwy.

ResNet-18 poprawnie rozpoznał 3 279 obrazów, popełniając 142 błędy. W 23 z 284 monocytów (8,1%) przewidział niedojrzałe granulocyty. Kolejne najczęstsze pomyłki to niedojrzałe granulocyty jako neutrofile (18) i neutrofile jako niedojrzałe granulocyty (16). Niedojrzałe granulocyty (F1 0,907) i monocyty (0,912) miały najniższe F1. Do galerii wybrano po jednej próbce z dziewięciu najczęstszych kierunków pomyłek i trzy trafienia, z ziarnem 42.

![Rys. 4.4. Macierz pomyłek ResNet-18 na teście.](../figures/errors/test/cnn_resnet18/confusion_matrix.png)

![Rys. 4.5. Grad-CAM dla dziewięciu błędnych predykcji ResNet-18 na teście. Każda para pokazuje obraz i mapę dla klasy przewidzianej.](../figures/errors/test/cnn_resnet18/errors.png)

| Próbka | Obszar z największą aktywacją dla przewidzianej klasy |
|---|---|
| #531 | Dolna część komórki, na granicy ciemnego obszaru i jego jaśniejszego otoczenia. |
| #1902 | Dolna część komórki oraz jasny obszar przy prawym brzegu kadru. |
| #2231 | Górna prawa część komórki, blisko obwodu. |
| #1846 | Przestrzeń przy prawej krawędzi i fragment dolnego obiektu w kadrze. |
| #1056 | Środek komórki i odrębny obszar nad nią. |
| #1378 | Prawa dolna część komórki i słabszy obszar w prawym górnym rogu kadru. |
| #379 | Górna lewa część ciemnego obszaru wewnątrz komórki. |
| #1967 | Dolna prawa część komórki. |
| #552 | Prawy dolny obszar komórki z przejściem na jej obrzeże. |

![Rys. 4.6. Grad-CAM dla trzech trafnych predykcji ResNet-18 na teście.](../figures/errors/test/cnn_resnet18/correct.png)

W trafnie rozpoznanym erytroblascie #325 maksimum leży przy dolnym ciemnym obszarze. W płytce #1813 obejmuje mały obiekt w centrum, a w monocycie #3340 znajduje się głównie w środkowej lewej części komórki. Aktywacja na tle w błędach #1902 i #1846 uzasadnia osobną kontrolę wrażliwości na kadrowanie. Mapy są zgrubne i skalowane osobno dla każdego obrazu, więc opisują położenie dodatniego sygnału w danej predykcji.

# 5. Implementacja aplikacji Streamlit

- **Predykcja.** Użytkownik wybiera obraz walidacyjny lub testowy albo przesyła plik. Aplikacja sprowadza wejście do RGB 28 × 28 i pokazuje trzy klasy o najwyższych prawdopodobieństwach z każdego dostępnego modelu.
- **Metryki.** Wyniki pochodzą z rekordów JSON. Dla wybranego podziału widać ranking według macro F1, macierz pomyłek i metryki klasowe.
- **Wyjaśnialność.** Dla tego samego obrazu można wywołać Grad-CAM dla klasy przewidzianej przez CNN albo dowolnej klasy wybranej przez użytkownika.
- **O projekcie.** Zakładka zawiera opis danych, cytowania i przeznaczenie edukacyjne.

Zasoby modeli są buforowane. CNN używa normalizacji O1, a model klasyczny przetwarza surowe piksele w tym samym wytrenowanym potoku, którego użyto do ewaluacji. Do uruchomienia służy `python -m streamlit run src/app/streamlit_app.py`.

# 6. Podsumowanie i ograniczenia

Wśród pięciu modeli na oficjalnym teście najwyższe macro F1 uzyskał ResNet-18 (0,954). Najlepszy model klasyczny, SVM RBF, uzyskał 0,848. Odpowiada to przewadze CNN o 10,6 punktu procentowego. Accuracy (0,9585) i macro AUC (0,9979) są zbliżone do opublikowanego benchmarku MedMNIST v2 dla ResNet-18 przy wejściu 28 × 28 (0,958 i 0,998) [1]. Ablacja na walidacji pokazała wzrost macro F1 o 2,0 punkty procentowe po włączeniu augmentacji.

BloodMNIST zawiera wykadrowane obrazy prawidłowych komórek i ma ograniczoną rozdzielczość. Zbiór oraz aplikacja mają charakter edukacyjny. Dalsza praca może porównać efekt użycia większych obrazów MedMNIST+ (64, 128 i 224 px), oryginalnej rozdzielczości Acevedo oraz zespołów modeli.

# Załączniki

Rekordy metryk walidacji są w `reports/results/val/`, ranking testowy w `reports/results/leaderboard.csv`, predykcje testowe w `reports/results/test_predictions/`, a pary pomyłek, indeksy galerii i wartości SHAP w `reports/figures/errors/`. Instrukcję uruchomienia zawiera `README.md`, a przebieg ewaluacji dokumentuje `docs/D20_TEST_DAY.md`.

# Literatura

1. Yang J. i in. *MedMNIST v2 — A large-scale lightweight benchmark for 2D and 3D biomedical image classification*. Scientific Data 10, 41 (2023). [doi:10.1038/s41597-022-01721-8](https://doi.org/10.1038/s41597-022-01721-8)
2. Acevedo A. i in. *A dataset of microscopic peripheral blood cell images for development of automatic recognition systems*. Data in Brief 30, 105474 (2020). [doi:10.1016/j.dib.2020.105474](https://doi.org/10.1016/j.dib.2020.105474)
3. Lundberg S. M., Lee S.-I. *A Unified Approach to Interpreting Model Predictions*. NeurIPS 30 (2017). [Materiały konferencyjne](https://proceedings.neurips.cc/paper_files/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html)
4. Selvaraju R. R. i in. *Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization*. ICCV (2017). [doi:10.1109/ICCV.2017.74](https://doi.org/10.1109/ICCV.2017.74)
