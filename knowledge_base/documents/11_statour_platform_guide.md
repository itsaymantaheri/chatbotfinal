# 💻 Guide de la Plateforme STATOUR

> Généré le 2026-03-29 15:38

## Qu'est-ce que STATOUR ?
STATOUR est la plateforme centrale de gestion des statistiques touristiques du Ministère du Tourisme, de l'Artisanat et de l'Économie Sociale et Solidaire (MTAESS) du Maroc.

## Mission
Collecter, valider, intégrer, analyser et diffuser les données statistiques touristiques pour :
- L'administration centrale (Rabat)
- Les 12 Directions Régionales du Tourisme (DRT)
- Les 15+ Délégations Provinciales

## Architecture actuelle (en modernisation)
- **Collecte** : Power Apps + formulaires manuels
- **Stockage** : Microsoft Dataverse
- **Analyse** : Power BI
- **Sécurité** : Row-Level Security (RLS)

## Architecture cible (modernisation PaaS)

| Couche | Actuel | Cible |
|--------|--------|-------|
| Collecte | Power Apps, saisie manuelle | Airbyte, APIs automatisées, OCR |
| Stockage | Dataverse | Lakehouse → Data Warehouse (PostgreSQL) |
| Analyse | Power BI basique | ML, Pandas, Scikit-learn, Plotly |
| Diffusion | Power BI Desktop | Power BI Service + Streamlit + Chatbot IA |
| Sécurité | RLS basique | Azure AD + RLS avancé + journalisation |

## Sources de données (15+)
| # | Source | Type | Contenu |
|---|--------|------|---------|
| 1 | APF (DGSN) | Excel/API | Arrivées aux postes frontière |
| 2 | Hébergement classé | Excel | Nuitées, TO, capacité |
| 3 | Office des Changes | PDF/Excel | Recettes touristiques |
| 4 | ONDA | API | Trafic aéroportuaire |
| 5 | ANP | Excel | Trafic portuaire |
| 6 | Enquêtes de conjoncture | SPSS | Satisfaction, dépenses |
| 7 | Réseaux sociaux | API | Sentiment, tendances |
| 8 | HCP | PDF | Comptes satellites |
| 9 | Bank Al-Maghrib | PDF/API | Indicateurs monétaires |
| 10 | Booking/TripAdvisor | Scraping | Avis, tarifs |
| 11 | Google Trends | API | Intérêt de recherche |
| 12 | IATA/ICAO | API | Données aviation |
| 13 | Météo Maroc | API | Données climatiques |
| 14 | Événementiel | Manuel | Calendrier événements |
| 15 | Investissements SMIT | SQL Server | Projets touristiques |

## Fonctionnalités du chatbot multi-agent
| Agent | Fonction |
|-------|----------|
| 🏛️ Assistant Général | Conversation, orientation, aide |
| 🔍 Chercheur Tourisme | Recherche web + base de connaissances |
| 📊 Analyste de Données | Statistiques, graphiques, tendances |
| 🗄️ Requêteur Base de Données | Questions → requêtes SQL |
| 🛂 Analyste Flux Frontières | Analyse spécialisée APF |

## Sécurité et accès
- Authentification Azure AD
- Row-Level Security (RLS) : chaque DRT ne voit que ses données régionales
- Rôles : Admin National, Admin Régional, Analyste, Consultation
- Chiffrement des données en transit et au repos
- Journalisation des accès et requêtes
