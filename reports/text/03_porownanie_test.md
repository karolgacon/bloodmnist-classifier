# Porównanie modeli na oficjalnym teście

Wszystkie modele oceniono na tych samych 3 421 obrazach. Accuracy to udział trafień. Balanced accuracy jest średnią czułością po klasach, a macro F1 uśrednia wartości F1 z równą wagą każdej klasy. Macro AUC uśrednia AUC dla każdej klasy w schemacie one-vs-rest. Pełne wyniki precision, recall i F1 dla poszczególnych klas są w rekordach JSON.

| Model | Accuracy | Balanced accuracy | Macro precision | Macro F1 | Macro AUC |
|---|---:|---:|---:|---:|---:|
| ResNet-18 | 0,9585 | 0,9504 | 0,9587 | 0,9543 | 0,9979 |
| SVM RBF | 0,8641 | 0,8407 | 0,8574 | 0,8482 | 0,9835 |
| Las losowy | 0,8430 | 0,8132 | 0,8332 | 0,8214 | 0,9774 |
| Regresja logistyczna | 0,8123 | 0,8089 | 0,7839 | 0,7934 | 0,9728 |
| Klasyfikator większościowy | 0,1947 | 0,1250 | 0,0243 | 0,0407 | 0,5000 |

![Macro F1 pięciu modeli na oficjalnym zbiorze testowym.](../figures/leaderboard_f1_macro_test.png)

| Klasa | ResNet-18 | SVM RBF | Las losowy | Regresja logistyczna | Baseline |
|---|---:|---:|---:|---:|---:|
| Bazofil | 0,935 | 0,735 | 0,667 | 0,650 | 0,000 |
| Eozynofil | 0,994 | 0,943 | 0,915 | 0,936 | 0,000 |
| Erytroblast | 0,969 | 0,878 | 0,861 | 0,817 | 0,000 |
| Niedojrzałe granulocyty | 0,907 | 0,752 | 0,711 | 0,595 | 0,000 |
| Limfocyt | 0,950 | 0,830 | 0,834 | 0,792 | 0,000 |
| Monocyt | 0,912 | 0,759 | 0,683 | 0,692 | 0,000 |
| Neutrofil | 0,969 | 0,893 | 0,906 | 0,868 | 0,326 |
| Płytka krwi | 0,999 | 0,996 | 0,995 | 0,997 | 0,000 |

Tabela podaje F1 według klas. Wśród modeli klasycznych bazofile i niedojrzałe granulocyty należą do najsłabiej rozpoznawanych. W CNN najniższe F1 mają niedojrzałe granulocyty i monocyty. ResNet-18 uzyskał wyższe F1 od SVM we wszystkich ośmiu klasach.
