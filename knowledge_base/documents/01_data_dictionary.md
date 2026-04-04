# 📖 Dictionnaire de Données — Statistiques APF

> Généré le 2026-03-29 15:38

## Source
- **Fichier** : `apf_data.xlsx`
- **Organisme** : Ministère du Tourisme, de l'Artisanat et de l'Économie Sociale et Solidaire
- **Fournisseur** : Administration des Postes Frontières (APF) / DGSN
- **Période** : 2023-01-01 → 2026-01-05
- **Volume** : 79,700 enregistrements

## Schéma

| # | Colonne | Type | Description |
|---|---------|------|-------------|
| 1 | statistiques_apf_id | UUID | Identifiant unique |
| 2 | nationalite | String | Nationalité du voyageur (210 valeurs) |
| 3 | poste_frontiere | String | Point d'entrée (45 postes) |
| 4 | region | String | Région administrative marocaine (12 régions) |
| 5 | continent | String | Continent d'origine (14 valeurs) |
| 6 | voie | String | Mode d'entrée (3 voies) |
| 7 | date_stat | Date | Date statistique (1er du mois) |
| 8 | mre | Integer | Marocains Résidant à l'Étranger |
| 9 | tes | Integer | Touristes Étrangers Séjournistes |

## Valeurs de référence
- **Nationalités (top 10)** : France, Espagne, Allemagne, Royaume-Uni, Russie, Italie, Hollande, Turquie, Etats Unis, Pologne
- **Postes (top 8)** : A Casablanca Mohammed V, A Marrakech - Ménara, A Rabat-Salé, A Agadir Al Massira, A Tanger Ibn Battouta, A Fès Saïss, Port de Tanger Med, Port de Tanger Ville
- **Régions** : Beni Mellal-Khénifra, Casablanca-Settat, Dakhla-Oued Ed Dahab, Drâa-Tafilalt, Fès-Meknès, Guelmim-Oued Noun, Laâyoune-Sakia El Hamra, Marrakech-Safi, Oriental, Rabat-Salé-Kénitra, Souss-Massa, Tanger-Tétouan-Al Hoceima
- **Continents** : AFRIQUE, AMÉRIQUE DU NORD, ASIE, AUTRALASIE, AUTRES AMÉRIQUE, AUTRES EUROPE, Autres pays du monde, CARAÏBES, EUROPE, MICRONÉSIE, MÉLANÉSIE, PAYS DU GOLFE, POLYNÉSIE, UNION EUROPEENNE
- **Voies** : V Aérienne, V Maritime, V Terrestre

## Conventions
- Préfixes postes : **A** = Aéroport, **P** = Port, **PF** = Poste Frontière terrestre
- **MRE** = Marocains Résidant à l'Étranger (~5 millions de diaspora)
- **TES** = Touristes Étrangers Séjournistes (non-marocains)
- Chaque ligne = agrégat mensuel pour une combinaison (nationalité, poste, région, continent, voie)
- Granularité temporelle : **mensuelle**
