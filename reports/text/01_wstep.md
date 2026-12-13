# 1. Wstęp

Celem projektu jest automatyczne przypisywanie obrazów mikroskopowych pojedynczych krwinek obwodowych do ośmiu klas BloodMNIST. Różnicowanie typów komórek jest elementem oceny rozmazu krwi. W projekcie wykorzystano je jako zadanie edukacyjne do porównania klasyfikatorów i sprawdzenia, w jakich klasach oraz na jakich obrazach modele popełniają błędy.

Porównanie obejmuje klasyfikator większościowy, regresję logistyczną, SVM z jądrem RBF, las losowy oraz planowaną sieć ResNet-18. Projekt łączy eksplorację danych, ocenę na oficjalnych podziałach, analizę interpretowalności i demonstrację w Streamlit. Jako główną miarę przyjęto macro F1, aby każda klasa miała jednakowy wpływ na wynik mimo różnic w liczności.
