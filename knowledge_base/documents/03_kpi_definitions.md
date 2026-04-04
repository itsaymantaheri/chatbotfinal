# 📐 Définitions des KPIs — STATOUR

> Généré le 2026-03-29 15:38

## KPIs Principaux

### 1. Total Arrivées (TA)
- **Formule** : `TA = Σ(mre) + Σ(tes)`
- **Description** : Nombre total de voyageurs ayant franchi un poste frontière marocain
- **Unité** : Nombre de personnes
- **Fréquence** : Mensuelle, trimestrielle, annuelle

### 2. Arrivées MRE
- **Formule** : `Σ(mre)`
- **Description** : Marocains Résidant à l'Étranger revenant au Maroc
- **Importance** : Représente la diaspora (~5M personnes), fort impact économique (transferts, immobilier, consommation)

### 3. Arrivées TES
- **Formule** : `Σ(tes)`
- **Description** : Touristes Étrangers Séjournistes (non-marocains)
- **Importance** : Indicateur direct de l'attractivité touristique internationale

### 4. Part MRE (%)
- **Formule** : `(Σ mre / TA) × 100`
- **Description** : Proportion des MRE dans le total des arrivées

### 5. Part TES (%)
- **Formule** : `(Σ tes / TA) × 100`
- **Description** : Proportion des touristes étrangers

### 6. Taux de Croissance Annuel (TCA)
- **Formule** : `((TA_année_N - TA_année_N-1) / TA_année_N-1) × 100`
- **Description** : Variation annuelle en pourcentage

### 7. Indice de Saisonnalité (IS)
- **Formule** : `(Arrivées_mois / Moyenne_mensuelle_annuelle) × 100`
- **Description** : Mesure la concentration saisonnière (>100 = mois fort, <100 = mois faible)
- **Mois forts typiques** : Juillet, Août (MRE), Mars-Avril et Oct-Nov (TES)

### 8. Indice de Concentration par Nationalité (ICN)
- **Formule** : Herfindahl–Hirschman Index sur les parts par nationalité
- **Description** : Mesure la diversification des marchés sources

### 9. Taux de Pénétration par Voie
- **Formule** : `(Arrivées_voie / TA) × 100`
- **Description** : Répartition entre aérien, maritime, terrestre

### 10. Score Régional
- **Formule** : `(Arrivées_région / TA) × 100`
- **Description** : Poids relatif de chaque région dans les arrivées totales

## KPIs Avancés (Phase 2)

| KPI | Description |
|-----|-------------|
| Durée Moyenne de Séjour | Nécessite données hébergement (non disponible dans APF) |
| Recettes Touristiques | Source : Office des Changes |
| Taux d'Occupation Hôtelier | Source : Enquêtes hébergement |
| Dépense Moyenne par Touriste | Recettes / Nb TES |
| Nuitées Touristiques | Source : Observatoire du Tourisme |

## Sources de données complémentaires
- **APF (DGSN)** : Arrivées aux postes frontières ← *source actuelle*
- **Bank Al-Maghrib / Office des Changes** : Recettes en devises
- **Observatoire du Tourisme** : Nuitées, taux d'occupation
- **HCP** : Comptes satellites du tourisme
- **ONDA** : Trafic aéroportuaire
