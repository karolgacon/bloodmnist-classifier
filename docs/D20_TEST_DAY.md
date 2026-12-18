# D20 — końcowa ewaluacja BloodMNIST

Zestawienie obejmuje 3 421 obrazów oficjalnego testu i pięć zamrożonych modeli. Karol (O4) zebrał wyniki O2 i O3 oraz przygotował ranking, analizę i raport. Przebieg utrwalono w [manifeście D17](../reports/results/d20_frozen_models.json) i [wynikach D20](../reports/results/leaderboard.csv).

## Przygotowanie

- [x] D10. Rekordy walidacyjne O2 i O3 zawierają wymagane pola wspólnego schematu. Zgodność potoków z kontraktem danych zweryfikowano testami. Odrębne potwierdzenie D3 przez O2 i O3 pozostaje otwarte w rejestrze projektu.
- [x] D17. Zamrożono konfiguracje i wagi użyte do ewaluacji. ResNet-18 pochodzi z biegu O3 zapisanego w `a80b328`. Cztery potoki O2 odtworzono przed ich testem na train z parametrów wybranych w CV. Zapisano seed, wersje, identyfikatory źródłowych commitów i SHA-256 modeli.
- [x] Wczytano checkpoint CNN. Potwierdzono `layer4[-1]`, osiem logitów i zgodność całej macierzy walidacyjnej z rekordem O3.
- [x] Zweryfikowano odtworzone potoki O2 na walidacji. Trzy macierze były identyczne z rekordami O2. W regresji logistycznej jedno zliczenie przesunęło się między dwiema komórkami. Parametry wszystkich modeli odpowiadały zapisom O2.

## Przebieg

1. **CNN, 13 grudnia 2026.** O3 wykonał końcową ocenę po zamrożeniu swojego modelu i opublikował rekord w `7f00532`.
2. **Modele klasyczne, 18 grudnia 2026.** O4 wykonał jednokrotną ocenę czterech zamrożonych potoków za pomocą `python scripts/evaluate_sklearn_test.py --save-predictions`. Model większościowy, regresja logistyczna, las losowy i SVM otrzymały odrębne rekordy JSON oraz pliki etykiet w kolejności oficjalnego testu.
3. **Galerie, 18 grudnia 2026.** Oryginalny plik etykiet CNN pozostał u O3. Z opublikowanego checkpointu odtworzono same etykiety, zapisano je po porównaniu całej macierzy pomyłek z rekordem O3 i użyto do doboru przykładów. Zachowano oryginalny rekord metryk CNN. Grad-CAM korzystał z gradientów dla 12 wybranych obrazów.

Modele, preprocessing i hiperparametry pozostały zamrożone przez całą ocenę. Interpretację przeprowadzono po uzyskaniu metryk.

## Odtworzenie tabeli i galerii

Poniższe polecenia wykorzystują zachowane rekordy i etykiety. Modele klasyczne można odtworzyć poleceniem `python scripts/refit_frozen_sklearn.py` na zbiorze treningowym.

```bash
python scripts/make_results_table.py --split test
python scripts/error_analysis.py --split test --model sklearn
python scripts/error_analysis.py --split test --model cnn
```

## Zamknięcie

- [x] Rekordy wszystkich modeli używają oficjalnego splitu testowego. Każda macierz zawiera 3 421 predykcji. Ranking i wykres pokazują macro F1 na wspólnym zbiorze.
- [x] Raport zawiera znormalizowane macierze SVM i CNN, najczęstsze kierunki pomyłek, komentarze do dziewięciu błędów i trzech trafień CNN oraz analizę SHAP na walidacji.
- [x] Raport DOCX/PDF zawiera zestawienie z benchmarkiem MedMNIST oraz porównanie treningu z augmentacją i bez niej. Wersje dokumentów i statusy zadań zapisano w repozytorium.
