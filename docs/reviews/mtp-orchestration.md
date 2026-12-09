# Refactorisation de l'orchestration MTP

Revue du 1er décembre 2026, référence `a7ecf8b` (0.3.41).
Périmètre : `generate_greedy_mtp_core` et ses contrats de sortie. Les kernels,
le vérifieur numérique, les options publiques et leurs défauts sont conservés.

Après levée de pause : **sept oracles GPU réussissent, un échoue également sur
la référence non refactorisée**. La validation du repli bf16 reste donc ouverte.
Le bilan détaillé figure en fin de document.

## Reprise du test BF16 le 2 décembre

La lecture de `prepare_mtp_decode` et `ensure_cold_prefill_kv_fits` révèle
que le repli, après retrait des préfixes bf16, refait une vérification mémoire
pour son prefill à froid. Le test exigeait un préfixe bf16 à chaque appel du
probe et fixait un plafond de 1 octet : il interdisait aussi le repli qu’il
devait vérifier. Cette incohérence existe dans le test de la base initiale.

La fixture utilise maintenant le budget de K/V calculé pour le prompt,
simule une empreinte au plafond tant que les préfixes bf16 sont publiés,
puis libérée après leur retrait, et enregistre les formats observés.
Ce probe force le refus même si l’arène peut adopter ses K/V sans les copier.
Les assertions exigent un contrôle après
semis bf16, puis des contrôles après retrait des préfixes, sans réémission du
premier token. Les comparaisons des caches, états, tokens et streaming sont
conservées. Aucun chemin de production ni tolérance n’est modifié par cette
correction du test.

**Le test GPU corrigé n’a pas encore été exécuté : mesures GPU en pause.**
La compilation ne suffira pas à le déclarer réussi. Le bilan GPU historique
reste sept réussites et un échec ; son relevé n’est pas réécrit.

Formatage, Clippy tous targets/features et compilation de la fixture
corrigée passent. Les quatre tests CPU d’orchestration ont également été
rejoués avec succès pendant cette reprise.
[Preuves de préparation](data/mtp-bf16-fixture-preparation-2026-12-02.json).

## Découpage

La fonction centrale passe de 778 à 333 lignes, commentaires compris.
Le volume total augmente avec les interfaces explicites et les tests ; ce
changement vise la séparation des responsabilités, pas une réduction globale
des lignes ni un gain de débit.

| Module | Responsabilité |
|---|---|
| [mtp.rs](../../src/decoder/generation/mtp.rs) | Validation, durée de vie de la garde de requête, choix des cycles, streaming et statistiques finales |
| [prefill.rs](../../src/decoder/generation/mtp/prefill.rs) | Préfill, premier token anticipé, préparation du cache résident ou repli f32 |
| [resident.rs](../../src/decoder/generation/mtp/resident.rs) | Exécution et commit des cycles fusionnés D1/D2 et du bloc GPU |
| [general.rs](../../src/decoder/generation/mtp/general.rs) | Draft, vérification, restauration de l'historique et token bonus |

`MtpDecodeState` porte la progression entre cycles. `MtpCycle` décrit le pas
choisi. Le chemin général consomme l'état final avant sa matérialisation CPU :
aucune ancienne copie CPU ne peut servir de repli. Les baux de l'état final
sont détruits avant les caches.

## Audit code ciblé

Méthode `cli-audit-code`. Les corps concernés ont été lus intégralement par
tranches pour suivre tous les `break`, `continue` et callbacks. Le reste du
décodeur n'a pas fait l'objet d'un nouvel audit exhaustif.

CQI indicatif du périmètre modifié : **7,87/10**, calcul pondéré ci-dessous.
Cette appréciation structurelle ne vaut pas validation GPU ni autorisation de
mise en production. La dette en heures n'est pas estimée.

| Dimension | Poids | Note /1 | Preuve ou limite |
|---|---:|---:|---|
| C1 Nommage | 8 | 0,85 | Étapes nommées ; `pending` et historique demandent encore une connaissance du protocole |
| C2 Fonctions | 12 | 0,55 | Boucle centrale 333 lignes ; chemin général 233 lignes, encore longs |
| C3 Modules | 10 | 0,80 | Quatre fichiers de 100 à 436 lignes, chacun lié à une étape MTP |
| C4 Duplication | 8 | 0,80 | État partagé explicite ; émission pendant D1/D2 encore similaire |
| C5 Erreurs | 10 | 0,90 | Propagation par `Result`, calculs d'offset vérifiés, erreurs d'entrée testées |
| C6 Types | 8 | 0,85 | Résultat fusionné typé ; contexte de cycle immuable ; Clippy toutes features |
| C7 Commentaires | 5 | 0,80 | Invariants D2 vers D1, repli CPU, callback réentrant et ordre de destruction |
| C8 Tests | 12 | 0,80 | Cinq tests CPU ajoutés ; sept oracles GPU réussis, repli bf16 non validé |
| C9 Validation | 10 | 0,85 | Sidecar, profondeur et prompt contrôlés avant génération ; aucune nouvelle entrée externe |
| C10 État | 7 | 0,75 | État possédé par la requête ; les flags runtime restent une dépendance implicite |
| C11 Contrôle | 5 | 0,65 | Dispatch explicite ; nombreuses conditions de sélection encore présentes |
| C12 Dépendances | 5 | 0,90 | Aucune dépendance ajoutée ; helpers privés du décodeur |

Constats :

- **Tier 2, confiance moyenne — Long Method** : le mélange initial de préfill,
  calcul, commit et streaming est séparé. La boucle centrale et le chemin
  général restent longs. Un découpage supplémentaire doit isoler une vraie
  responsabilité sans multiplier les paramètres ou raccourcir les gardes.
- **Tier 3, confiance élevée — preuve du repli bf16 incomplète** : le test
  `mtp_bf16_post_seed_refusal_rebuilds_f32_and_streams_once` échoue dans son
  probe de garde mémoire, qui attend un préfixe avec historique MTP bf16
  (`src/decoder/tests.rs:7253`). Le binaire de référence échoue sur la même
  assertion (`:7251`). Les journaux et la lecture du test situent l'échec avant
  l'entrée dans la boucle refactorisée. Ce contrôle exclut une attribution de
  cet échec à l'extraction, mais ne valide pas la suite du test. Il faut isoler
  la cause du probe puis rejouer ce contrat avant de déclarer ce chemin validé.

## Xray : invariants de l'extraction

Carte `XR-MTP-ORCHESTRATION`, refactorisation structurelle, sans gain mesuré.
Le flux reste : préfill → premier token → choix du cycle → draft/vérification
→ commit de l'historique → émission des tokens committés.

| Invariant | Risque évité | Vérification |
|---|---|---|
| Garde d'historique active jusqu'à la sortie de la génération | Changement fresh/committed en cours de requête | Garde conservée dans la boucle centrale ; revue statique |
| Même ordre des tirages et calculs | Dérive des tokens échantillonnés | Comparaison avant/après de 12 cas ; quatre snapshots CPU conservés dans les tests |
| Annulation avant commit de la sortie du cycle | Tokens renvoyés après annulation ou doublés | Annulations CPU et oracle réel de streaming, configurations D1/D2, émission différée et lookup |
| Flush du pending D2 avant D1 adaptatif | Historique résident plus court que l'offset suivi | Corps D1 conservé ; oracle de transition GPU encore requis |
| État résident consommé pour le repli | Utilisation d'un état CPU périmé | `into_cpu()` conservé au début du chemin général |
| Statistiques et troncature des stop sequences séparées | Confusion entre tokens vérifiés et tokens émis | Tests de séquences d'arrêt et compteurs ; ordre des opérations conservé |

Une comparaison lexicale normalisée des corps D1/D2 et du chemin général
retrouve les mêmes opérations, après adaptation des accès à l'état et des
retours d'orchestration. C'est une vérification d'extraction, pas une preuve
de comportement du GPU. Aucun ordre d'addition ni seuil numérique n'est changé.

## Audit des tests ciblé

Méthode `cli-audit-test`, portée limitée à l'orchestration. Cinq nouveaux tests
de composant dans [mtp_generation_tests.rs](../../src/decoder/mtp_generation_tests.rs),
sans poids externes : 60 combinaisons greedy (prompts, budgets, profondeurs),
annulations, stop tokens, stop sequences, réentrance, refus des entrées invalides,
cache chaud et 12 combinaisons sampled. Quatre snapshots figent des sorties et
compteurs de la référence CPU. Les oracles résidents existants sont dans
[tests.rs](../../src/decoder/tests.rs).

| Dimension | Poids | Note /4 | Preuve ou limite |
|---|---:|---:|---|
| D1 Périmètre | 7 | 4 | CPU, résident et modèle réel distingués |
| D2 Techniques | 12 | 3 | Bornes 0/1/2, profondeur supérieure au budget, partitions et transitions |
| D3 Niveaux | 7 | 3 | Composants CPU rapides et oracles GPU existants ; pyramide globale non évaluée |
| D4 Traçabilité | 11 | 3 | Tableau d'invariants ; aucune couverture instrumentée annoncée |
| D5 Cas négatifs | 8 | 3 | Entrées invalides et annulation ; pas d'injection de panne Metal |
| D6 Non fonctionnel | 9 | 1 | Aucune nouvelle mesure de débit, mémoire ou latence |
| D7 Risques | 7 | 3 | Tirages, streaming, historique et baux identifiés |
| D8 Automatisation | 9 | 3 | Tests ordinaires, snapshots et oracles GPU ; mesure de non-régression du refactoring encore absente |
| D9 CI | 7 | 3 | `rust.yml` exécute les tests CPU et toutes features ; aucune CI distante exécutée ici |
| D10 Critères de sortie | 5 | 3 | Gates locaux explicites ; contrat bf16 encore non validé |
| D11 Exploration | 5 | 1 | Revue ciblée, sans campagne exploratoire formalisée |
| D12 Données | 5 | 3 | Fixture déterministe locale et oracles 27B ; un chemin bf16 reste non validé |
| D13 Dérive | 8 | 2 | Snapshots et oracle AR ; pas de score de mutation mesuré sur ce diff |

Score pondéré : **67,75/100**, protection CPU utile mais validation opérationnelle
incomplète. Aucun niveau TMMi organisationnel n'est attribué. L'ancien besoin
de Metal ou de poids pour les tests complets de la boucle est réduit par cette
fixture ; elle ne remplace pas les oracles GPU.

## Validations locales

- `cargo fmt --all -- --check`.
- `cargo clippy --all-targets --all-features -- -D warnings`.
- `cargo build` ; trois avertissements préexistants dans `serve/relay.rs`.
- Suite bibliothèque sans Metal, features `devtools,serve,stt,tts` :
  **712 réussis, 50 ignorés**.
- Les quatre premiers tests CPU passent également avec le corps d'origine
  `a7ecf8b` ; les 12 sorties sampled et leurs compteurs sont identiques.
- Historique `cycle` : les quatre tests d'orchestration passent. Le snapshot
  du mode par défaut est exclu de ce contrôle, car il fixe un autre contrat.
- Compilation toutes features : les quatre tests d'orchestration passent
  avec leur modèle CPU, ce qui exerce aussi le repli compilé avec Metal,
  sans exécuter les cycles fusionnés sur un appareil GPU.

## Validation GPU après levée de pause

Exécution séquentielle sous verrou GPU, sur le code refactorisé, sans élargir
de tolérance et avec préconditions Metal/modèle réel obligatoires :

| Test | Résultat |
|---|---|
| `mtp_d1_resident_state_lease_survives_pool_reuse` | Réussi |
| `mtp_fixed_depths_match_ar_synthetic` | Réussi : profondeurs 1 à 4, acceptations et rejets |
| `mtp_bf16_post_seed_refusal_rebuilds_f32_and_streams_once` | Échec ; même assertion sur le binaire d'origine |
| `mtp_d1_resident_hidden_oracle_matches_ar` | Réussi : 64 tokens identiques à l'AR, états résidents activés/désactivés |
| `mtp_gpu_block_d2_and_capacity_fallback_without_mutation` | Réussi |
| `mtp_early_first_token_streams_once_and_stops_real_model` | Réussi |
| `mtp_sampled_matches_ar_at_low_temperature_real_model` | Réussi |
| `mtp_stop_sequences_match_ar_real_model` | Réussi : 33 positions, défaut/D1/D2/émission différée/lookup/fresh, puis sampled |

L'oracle D1 vérifie 33 propositions, 30 acceptations et trois rejets, avec les
transferts hidden attendus : `(66, 33)` désactivé et `(0, 1)` activé. Les
oracles réels utilisent le 27B 4-bit local. Le chargeur émet un avertissement
de regex de pré-tokenizer ; aucun asset n'a été changé.

Empreintes du binaire et des sources, réglages, résultats et contrôle de
référence : [relevé GPU](data/mtp-gpu-validation-2026-12-01.json). Aucun test
n'est passé par un retour de précondition manquante. Le bilan reste **sept
réussites et un échec**, pas une validation complète du repli bf16.

Ces exécutions vérifient la correction. Elles ne mesurent pas la non-régression
de débit de ce refactoring. L'ABBA reg4 est une expérience distincte sur la
branche du prototype de kernel ; aucune configuration de performance par
défaut n'est modifiée ici.
