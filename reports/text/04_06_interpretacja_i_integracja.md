# 4. Interpretacja i analiza błędów

## 4.1. SHAP dla SVM RBF

Kernel SHAP [3] zastosowano do prawdopodobieństw zwracanych przez klasyfikator SVM po transformacji pikseli dopasowanym na train skalerem i PCA (150 składowych). Tło tworzyło osiem obrazów treningowych, po jednym z każdej klasy. Wyjaśniono 16 losowo wybranych obrazów walidacyjnych z ziarnem 42. Dla każdej próbki uwzględniono osiem wyjść modelu i obliczono średni bezwzględny wkład każdej składowej.

Największe średnie wkłady miały PC1 (0,088), PC3 (0,042) i PC2 (0,026). Dla przykładu #159 model przypisał klasie eozynofila prawdopodobieństwo 0,996. Względem prawdopodobieństwa bazowego 0,128 największe dodatnie wkłady miały PC3 (+0,367) i PC1 (+0,189). W przypadku #312 najwyższy wynik dla niedojrzałych granulocytów wyniósł 0,505, z największym dodatnim wkładem PC15 (+0,107).

Składowa PCA jest kombinacją wartości pikseli. Wartość SHAP opisuje jej udział w predykcji, a fizyczna interpretacja w kategoriach jądra, cytoplazmy czy ziarnistości wymagałaby dodatkowej analizy. Na kolejność składowych wpływają wielkość próbki, wybór tła i budżet aproksymacji, dlatego wyniki opisują badaną próbkę walidacyjną.

![Rys. 4.1. Średni bezwzględny wkład SHAP 12 najwyżej ocenionych składowych PCA na walidacji.](../figures/errors/val/shap/shap_importance.png)

## 4.2. Struktura błędów SVM

Na walidacji prawidłowo sklasyfikowano 1 499 z 1 712 obrazów. Najczęstsze błędy prowadziły do niedojrzałych granulocytów z klas bazofili (24 z 122, 19,7%) oraz monocytów (23 ze 143, 16,1%). W przeciwnym kierunku 18 z 290 niedojrzałych granulocytów przypisano do monocytów (6,2%), a 16 do bazofili (5,5%). F1 wyniósł 0,734 dla niedojrzałych granulocytów i 0,738 dla bazofili.

W galerii błędny bazofil #268 i limfocyt #1481 mają zwarty, ciemny obszar w centrum. Błędne przykłady #1387 i #941, odpowiednio monocyt i niedojrzały granulocyt, przedstawiają większe komórki z fioletowym obszarem o zbliżonym zarysie. Te podobieństwa widać przy rozdzielczości 28 × 28. Galerie pokazują także wyraźnie mniejsze płytki #153 i #1672 oraz trafnie rozpoznany neutrofil #886 z segmentowanym jądrem.

![Rys. 4.2. Macierz pomyłek SVM RBF na oficjalnym zbiorze walidacyjnym. Procenty obliczono względem liczności klasy prawdziwej.](../figures/errors/val/sklearn_svm_rbf/confusion_matrix.png)

![Rys. 4.3. Dziewięć błędnych predykcji SVM RBF. Nad każdą próbką podano indeks oraz klasę prawdziwą i przewidzianą.](../figures/errors/val/sklearn_svm_rbf/errors.png)

![Rys. 4.4. Trzy trafne predykcje SVM RBF z walidacji.](../figures/errors/val/sklearn_svm_rbf/correct.png)

## 4.3. Grad-CAM dla CNN

Grad-CAM [4] korzysta z gradientu logitu względem map aktywacji ostatniego bloku przestrzennego ResNet-18. Średnie przestrzenne gradienty nadają wagi kanałom aktywacji. Dodatnią część sumy ważonej interpoluje się do rozmiaru obrazu i nakłada na próbkę. Mapa wskazuje obszary wspierające wynik konkretnej klasy w bieżącym modelu i zależy od przestrzennej rozdzielczości warstwy.

Po udostępnieniu checkpointu O3 galeria obejmie do dziewięciu błędów i trzy trafienia CNN. Interpretacja powinna zestawić mapy i odpowiadające im pary klas, w tym obszary jądra, cytoplazmy i tła. Raport roboczy nie zawiera jeszcze map modelu projektu.

# 5. Implementacja aplikacji Streamlit

- **Predykcja.** Użytkownik wybiera obraz walidacyjny, po D20 również testowy, lub przesyła plik. Aplikacja sprowadza wejście do RGB 28 × 28 i pokazuje trzy klasy o najwyższych prawdopodobieństwach z każdego dostępnego modelu.
- **Metryki.** Wyniki pochodzą z rekordów JSON. Dla wybranego podziału widać ranking według macro F1, macierz pomyłek i metryki klasowe.
- **Wyjaśnialność.** Dla tego samego obrazu można wywołać Grad-CAM dla klasy przewidzianej przez CNN albo dowolnej klasy wybranej przez użytkownika.
- **O projekcie.** Zakładka zawiera opis danych, cytowania i przeznaczenie edukacyjne.

Zasoby modeli są buforowane. CNN używa normalizacji O1, a model klasyczny przetwarza surowe piksele w tym samym wytrenowanym potoku, którego użyto do ewaluacji. Do uruchomienia służy `python -m streamlit run src/app/streamlit_app.py`.

# 6. Podsumowanie i ograniczenia

Na walidacji wszystkie trzy modele klasyczne przewyższyły klasyfikator większościowy. Najlepszy SVM RBF uzyskał macro F1 0,858 wobec 0,838 dla lasu losowego, 0,809 dla regresji logistycznej i 0,041 dla klasyfikatora większościowego. Największy potencjał poprawy dotyczy rozróżniania niedojrzałych granulocytów, bazofili i monocytów.

Punktem odniesienia dla końcowej oceny CNN jest opublikowany benchmark ResNet-18 28 × 28 (AUC 0,998, accuracy 0,958) [1]. Porównanie ilościowe będzie możliwe po końcowej ewaluacji projektowego CNN w D20. Wyniki walidacyjne modeli klasycznych pochodzą z innego podziału.

BloodMNIST zawiera wykadrowane obrazy prawidłowych komórek i ma ograniczoną rozdzielczość. Zbiór oraz aplikacja mają charakter edukacyjny. Dalsza praca może porównać efekt użycia większych obrazów MedMNIST+ (64, 128 i 224 px), oryginalnej rozdzielczości Acevedo oraz zespołów modeli.

# Załączniki

Rekordy metryk walidacji znajdują się w `reports/results/val/`, ranking w `reports/results/leaderboard.csv`, a pary pomyłek, indeksy galerii i wartości SHAP w `reports/figures/errors/val/`. Instrukcje uruchomienia znajdują się w `README.md`, a procedura końcowej ewaluacji w `docs/D20_TEST_DAY.md`.

![Rys. A.1. Macro F1 modeli klasycznych na zbiorze walidacyjnym.](../figures/leaderboard_f1_macro_val.png)

# Literatura

1. Yang J. i in. *MedMNIST v2 — A large-scale lightweight benchmark for 2D and 3D biomedical image classification*. Scientific Data 10, 41 (2023). [doi:10.1038/s41597-022-01721-8](https://doi.org/10.1038/s41597-022-01721-8)
2. Acevedo A. i in. *A dataset of microscopic peripheral blood cell images for development of automatic recognition systems*. Data in Brief 30, 105474 (2020). [doi:10.1016/j.dib.2020.105474](https://doi.org/10.1016/j.dib.2020.105474)
3. Lundberg S. M., Lee S.-I. *A Unified Approach to Interpreting Model Predictions*. NeurIPS 30 (2017). [Materiały konferencyjne](https://proceedings.neurips.cc/paper_files/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html)
4. Selvaraju R. R. i in. *Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization*. ICCV (2017). [doi:10.1109/ICCV.2017.74](https://doi.org/10.1109/ICCV.2017.74)
