# Guide du vocabulaire technique — projet chameleons (GREENATHON 1.0)

Ce guide explique, en mots simples, tous les termes techniques de notre travail.
Les termes sont rangés dans l'ordre du projet : données → entraînement → mesure de la qualité → modèles de fondation → carte embarquée → optimisation → agent n8n → rapport.

---

## 1. L'idée générale en 5 lignes

1. Un **drone** prend des photos de plages tunisiennes.
2. Nous apprenons à un **modèle** (un programme qui apprend à partir d'exemples) à trouver chaque **déchet** dans ces photos.
3. Pour chaque déchet, il dessine son **contour exact** (le **masque**) et donne sa **classe** (plastique, bois…).
4. Le modèle doit être **léger**, pour tourner sur une petite carte, la **Raspberry Pi 5**, comme sur un drone.
5. Nous mesurons sa **précision**, sa **vitesse** et son **énergie**, puis nous l'optimisons.

---

## 2. Les données

| Mot | Explication simple |
|---|---|
| **Dataset (jeu de données, base)** | L'ensemble des photos et de leurs annotations. Le nôtre s'appelle TUN-MED-MAR-UAV-LITTER. |
| **UAV** | « Unmanned Aerial Vehicle » : un drone. |
| **Annotation / label** | La « bonne réponse » dessinée par un humain sur une photo : où est chaque déchet et de quelle classe il est. |
| **Classe** | La catégorie d'un objet. Nous en avons 7 : Cardboard (carton), Fabrics (tissu), Glass (verre), Metal, Other (autre), Plastic, Wood (bois). |
| **Instance** | Un objet précis. Trois bouteilles sur une photo = trois instances de la classe Plastic. |
| **Polygone** | Le contour d'un déchet, dessiné par une suite de points reliés. C'est le format d'annotation de YOLO-seg. |
| **Masque** | Une image noir et blanc de la taille de la photo : blanc là où se trouve le déchet, noir ailleurs. C'est ce que le modèle doit prédire. |
| **Boîte englobante (bounding box, bbox)** | Le rectangle qui entoure un objet. Plus simple qu'un masque, mais moins précis. |
| **Train / validation / test (les 3 parties)** | **Train** : les photos qui servent à apprendre. **Validation (val)** : des photos pour choisir les réglages et le meilleur modèle. **Test** : des photos jamais vues, gardées pour la note finale. Règle d'or : on ne choisit **jamais** avec le test, sinon on « triche » sans le vouloir. |
| **Split groupé** | Découpage train/val/test qui garde ensemble les photos très semblables (même prise de vue). Sinon le modèle verrait presque la même photo en train et en test, et sa note serait trop belle. |
| **Déséquilibre des classes** | Certaines classes ont beaucoup d'exemples (Plastic) et d'autres très peu (Fabrics, Wood). Le modèle apprend mal les classes rares. |
| **Équilibrage (obligatoire dans le cahier des charges)** | Donner plus de poids aux classes rares. Nous avons utilisé le **repeat factor** : les photos qui contiennent des classes rares sont répétées plus souvent pendant l'apprentissage. |
| **Augmentation de données** | Créer de nouvelles images à partir des anciennes : retournement (flip), rotation, changement de taille ou de couleur… Le modèle voit plus de variété et généralise mieux. |
| **Mosaic** | Augmentation qui colle 4 photos en une seule image. |
| **Copy-paste (copier-coller)** | Augmentation qui découpe des déchets dans une photo et les colle dans une autre. Cela crée plus d'exemples des classes rares. |
| **Petits déchets** | Les objets de moins de 1 024 pixels² (environ 32 × 32 pixels). Ce sont les plus difficiles à voir depuis un drone. |
| **Pixel** | Le plus petit point d'une image. Nos images font 640 × 640 pixels. |
| **COCO / COCO JSON** | Un format standard de fichier pour décrire des objets et des masques. Notre soumission `chameleons_predictions.json` est dans ce format. |
| **RLE (Run-Length Encoding)** | Une façon compacte d'écrire un masque : au lieu de lister chaque pixel, on écrit « 120 pixels noirs, puis 15 blancs, puis… ». |
| **JSON / CSV / YAML** | Des formats de fichiers texte. JSON = données structurées ; CSV = tableau (comme Excel) ; YAML = fichier de réglages lisible. |

---

## 3. Le modèle et l'apprentissage

| Mot | Explication simple |
|---|---|
| **Intelligence artificielle / apprentissage automatique (machine learning)** | Un programme qui apprend à partir d'exemples au lieu de suivre des règles écrites à la main. |
| **Réseau de neurones** | Le type de modèle utilisé. C'est une grande fonction mathématique avec des millions de nombres réglables. |
| **Deep learning (apprentissage profond)** | Des réseaux de neurones avec beaucoup de couches. |
| **Couche** | Une étape de calcul du réseau. L'image passe d'une couche à l'autre ; chacune extrait des informations de plus en plus abstraites (bords → formes → objets). |
| **Convolution (conv)** | L'opération de base pour les images : une petite fenêtre (3 × 3 pixels, par exemple) glisse sur l'image et détecte des motifs. |
| **Canal (channel)** | Une « carte » de caractéristiques produite par une couche. Une couche à 64 canaux produit 64 cartes différentes. |
| **Poids (weights) / paramètres** | Les nombres réglables du réseau. Apprendre = trouver les bonnes valeurs de ces poids. Notre modèle en a environ 2,86 millions (2,12 millions pour la version élaguée). |
| **Backbone / neck / head (tête)** | Les trois parties du réseau. **Backbone** : il « regarde » l'image et extrait les informations. **Neck** : il mélange les informations de plusieurs tailles. **Head** : il donne la réponse finale (boîtes, classes, masques). |
| **Tête de segmentation / proto** | La partie qui fabrique les masques. Elle crée des « masques de base » (prototypes) et les combine pour chaque objet. |
| **Attention (C2PSA)** | Un bloc qui permet au réseau de regarder toute l'image et de décider quelles zones sont importantes. |
| **Segmentation d'instances** | Trouver chaque objet séparément **et** dessiner son masque. C'est notre tâche (plus difficile que la simple détection en boîtes). |
| **YOLO (You Only Look Once)** | Une famille de modèles rapides qui regardent l'image une seule fois. Nous avons utilisé **YOLO11n-seg** (le « n » = nano, la plus petite taille ; « seg » = segmentation) et **YOLO26n-seg** (version plus récente). |
| **Ultralytics** | La bibliothèque Python qui fournit YOLO et sert à l'entraîner, l'évaluer et l'exporter. |
| **PyTorch** | La bibliothèque de base pour le deep learning. Les fichiers `.pt` sont des modèles PyTorch. |
| **Poids pré-entraînés** | Un modèle qui a déjà appris sur une très grande base (COCO, avec 80 classes d'objets courants). On part de lui au lieu de partir de zéro : c'est le **transfert d'apprentissage**. |
| **Entraînement (training)** | La phase où le modèle regarde les photos du train, compare ses réponses aux annotations et corrige ses poids. |
| **Fine-tuning (réentraînement)** | Continuer d'entraîner un modèle déjà entraîné, sur nos données ou après une modification. |
| **Epoch (époque)** | Un passage complet sur toutes les photos du train. 120 epochs = le modèle a vu chaque photo environ 120 fois. |
| **Batch** | Le nombre d'images traitées ensemble avant de corriger les poids (8 chez nous à l'entraînement). Sur la Pi, on mesure en batch 1 : une image à la fois. |
| **Loss (perte)** | Un nombre qui dit à quel point le modèle se trompe. L'entraînement cherche à le faire baisser. (Ne pas confondre avec la « perte de précision » après optimisation.) |
| **Optimiseur (SGD)** | La méthode qui corrige les poids à chaque étape. SGD = descente de gradient stochastique. |
| **Learning rate (lr0, taux d'apprentissage)** | La taille des corrections. Trop grand : l'apprentissage est instable. Trop petit : il est très lent. |
| **Weight decay** | Un petit frein qui empêche les poids de devenir trop grands, pour éviter que le modèle « apprenne par cœur ». |
| **Warmup** | Les premières epochs, où le learning rate monte doucement. |
| **close_mosaic** | Arrêter l'augmentation mosaic pendant les dernières epochs, pour que le modèle finisse sur des images normales. |
| **Surapprentissage (overfitting)** | Le modèle apprend le train par cœur et devient mauvais sur des photos nouvelles. La validation sert à le détecter. |
| **Meilleure epoch (best.pt)** | Le moment de l'entraînement où le modèle était le meilleur sur la validation. On garde ce modèle-là. |
| **Hyperparamètres** | Les réglages choisis par nous, pas appris par le modèle : learning rate, nombre d'epochs, augmentations, etc. |
| **Seed (graine)** | Un nombre qui fixe le hasard (ordre des images, augmentations). Changer la seed donne un entraînement légèrement différent. Nous faisons 3 seeds (s0, s1, s2) pour mesurer la part de hasard. |
| **Run** | Un entraînement complet avec ses réglages. Exemples : `baseline_s0`, `sam2cp_s1`, `final_sam2cp_e120`. |
| **Baseline** | Le modèle de départ, sans nos améliorations. Il sert de point de comparaison. |
| **GPU / CUDA** | La carte graphique du PC (RTX 2050), très rapide pour entraîner. CUDA est le logiciel de NVIDIA qui permet de l'utiliser. |
| **CPU** | Le processeur classique. La Raspberry Pi n'a qu'un CPU (4 cœurs). |
| **VRAM / RAM** | La mémoire. VRAM = mémoire de la carte graphique (4 Go chez nous). RAM = mémoire normale. |
| **OOM (Out Of Memory)** | Erreur : la mémoire est pleine. |

---

## 4. Mesurer la qualité (précision)

| Mot | Explication simple |
|---|---|
| **Prédiction** | La réponse du modèle : un masque, une classe et un score de confiance. |
| **Confiance (score, conf)** | À quel point le modèle est sûr de lui (de 0 à 1). Avec le seuil 0,25, on garde les prédictions de plus de 25 % de confiance. |
| **IoU (Intersection over Union)** | La part de recouvrement entre le masque prédit et le vrai masque : surface commune ÷ surface totale des deux. 1 = parfait, 0 = aucun recouvrement. |
| **Vrai positif / faux positif / faux négatif** | **VP** : un déchet bien trouvé. **FP (fausse alarme)** : le modèle voit un déchet là où il n'y en a pas. **FN** : un déchet raté. |
| **Précision (precision)** | Parmi ce que le modèle annonce, la part qui est juste. |
| **Rappel (recall)** | Parmi les vrais déchets, la part que le modèle a trouvée. |
| **AP (Average Precision)** | Une note qui combine précision et rappel pour une classe, sur tous les seuils de confiance. |
| **mAP (mean AP)** | La moyenne des AP sur les 7 classes. C'est la note principale. |
| **mAP50** | Une prédiction compte comme juste si son IoU est d'au moins 0,50 (50 % de recouvrement). |
| **mAP50-95** | La moyenne des mAP pour des IoU de 0,50 à 0,95. C'est plus sévère : il faut des contours très précis. C'est la note officielle (P4). |
| **Mask mAP vs box mAP** | Mask mAP = la note calculée sur les masques. Box mAP = la note calculée sur les boîtes. Le challenge note les **masques**. |
| **mIoU** | L'IoU moyen. C'est la deuxième note du test (P4). |
| **Matrice de confusion** | Un tableau qui montre quelles classes le modèle confond entre elles (par exemple Other avec Plastic). |
| **Courbe PR (précision–rappel)** | Elle montre l'équilibre entre précision et rappel quand on change le seuil de confiance. |
| **pycocotools** | Le programme officiel qui calcule la note COCO à partir du fichier de prédictions. Notre fichier soumis obtient 0,4991. |

---

## 5. Les statistiques et la méthode scientifique

| Mot | Explication simple |
|---|---|
| **Moyenne ± écart-type** | Le résultat moyen sur les 3 seeds, et sa variation. Exemple : 0,518 ± 0,003 veut dire que les 3 entraînements donnent presque la même note. |
| **σ (sigma)** | L'écart-type. Un gain de 3,5 σ est bien plus grand que le hasard : il est fiable. |
| **Ablation** | Un tableau qui retire ou ajoute une seule idée à la fois, pour mesurer l'effet de chaque contribution (baseline, puis + SAM 2, puis + copier-coller…). |
| **Reproductibilité** | Quelqu'un d'autre peut refaire nos résultats : c'est pourquoi nous gardons le code, les versions, les seeds et les réglages (`record.json`). |
| **Pareto / front de Pareto** | Quand on veut plusieurs choses à la fois (précision haute, latence basse, énergie basse), aucune solution n'est la meilleure partout. Le front de Pareto regroupe les solutions « non dominées » : on ne peut pas faire mieux sur un critère sans faire moins bien sur un autre. |
| **Non dominé** | Aucune autre solution n'est meilleure sur tous les critères en même temps. |
| **Test de Friedman / Nemenyi (CD)** | Des tests statistiques qui disent si plusieurs réglages sont vraiment différents, ou si l'écart vient du hasard des mesures. Utilisés au tour 3 (irace). CD = « différence critique ». |

---

## 6. Les modèles de fondation (partie P3)

| Mot | Explication simple |
|---|---|
| **Modèle de fondation** | Un très grand modèle entraîné sur des millions d'images, qui sait déjà reconnaître beaucoup de choses. Il est trop lourd pour la carte, mais il peut « enseigner » à notre petit modèle. |
| **SAM 2 (Segment Anything Model 2)** | Le modèle de fondation de Meta qui sait découper n'importe quel objet dans une image. Nous l'avons utilisé comme « professeur ». |
| **Professeur / élève (teacher / student)** | Le gros modèle (professeur) aide à entraîner le petit modèle (élève). Seul l'élève est noté et embarqué. |
| **Pseudo-annotation / raffinement des masques** | Utiliser SAM 2 pour redessiner nos masques plus précisément. Résultat mesuré : cela **baisse** la note (0,450 au lieu de 0,514), car les masques changent trop par rapport à ceux du jury. |
| **SAM 2 strict (IoU ≥ 0,85)** | On ne garde le masque de SAM 2 que s'il ressemble beaucoup à l'original. Résultat : moins mauvais (0,493), mais toujours sous la baseline. |
| **SAM 2 copier-coller (sam2cp)** | Notre contribution retenue. SAM 2 découpe proprement des déchets des classes rares, qu'on colle dans d'autres photos. Cela ajoute des exemples de Fabrics, Other et Wood. |
| **Distillation** | L'élève apprend à imiter les sorties du professeur. C'est une autre façon d'utiliser un modèle de fondation. |
| **LoRA** | Une méthode pour adapter un gros modèle en ne changeant qu'une petite partie de ses poids. Nous ne l'avons pas utilisée. |
| **DINOv2, Grounding DINO, OWL-ViT** | D'autres modèles de fondation autorisés par le challenge (nous avons choisi SAM 2). |

---

## 7. L'embarqué : la Raspberry Pi 5 (partie P5)

| Mot | Explication simple |
|---|---|
| **Embarqué** | Faire tourner le modèle sur un petit appareil (carte, drone, téléphone) au lieu d'un gros PC. |
| **Raspberry Pi 5 (Pi)** | Un mini-ordinateur de la taille d'une carte de crédit : processeur ARM à 4 cœurs, 8 Go de RAM. C'est notre carte. |
| **ARM** | Le type de processeur de la Pi et des téléphones : économe en énergie. |
| **SSH** | Une connexion sécurisée pour piloter la Pi à distance depuis le PC, avec une **clé** au lieu d'un mot de passe. |
| **Inférence** | Utiliser le modèle pour prédire (après l'entraînement). Sur la Pi, on fait seulement de l'inférence. |
| **Export** | Convertir le modèle PyTorch (`.pt`) dans un format adapté à la carte. |
| **ONNX** | Un format standard de modèle, lisible par beaucoup de programmes (`.onnx`). Le cahier des charges le demande dans les livrables. |
| **NCNN** | Une bibliothèque de Tencent, très rapide sur les processeurs ARM. C'est notre format sur la Pi (fichiers `.param` et `.bin`). |
| **ONNX Runtime** | Le programme qui exécute les modèles ONNX. Sur la Pi, il était plus lent que NCNN. |
| **Précision numérique FP32 / FP16 / INT8** | La façon d'écrire chaque nombre du modèle. FP32 = 32 bits (précis, lourd). FP16 = 16 bits (2 fois plus léger, presque aussi précis). INT8 = entiers sur 8 bits (encore plus léger, mais on perd plus de précision). |
| **Quantification** | Passer de FP32 à FP16 ou INT8 pour accélérer. Le cahier des charges demande de mesurer la perte de mAP qu'elle cause. |
| **FPS (images par seconde)** | Le nombre d'images traitées par seconde. Notre modèle officiel : 11,06 FPS (barème : au moins 10 → 6 points). |
| **Latence** | Le temps pour traiter une image, en millisecondes (ms). |
| **p50 / p95** | **p50 (médiane)** : la moitié des images sont plus rapides que ce temps. **p95** : 95 % des images sont plus rapides ; c'est le « pire cas habituel ». Notre p95 : 101,6 ms (barème : moins de 150 → 4 points). |
| **Bout en bout** | Le temps total : lire l'image + faire tourner le réseau + nettoyer les résultats (NMS) + fabriquer les masques. C'est plus honnête que le temps du réseau seul. |
| **NMS (Non-Maximum Suppression)** | Quand le modèle propose plusieurs boîtes pour le même objet, on garde la meilleure et on supprime les doublons. |
| **Fastmask** | Notre astuce : calculer chaque masque seulement à l'intérieur de sa boîte, au lieu de toute l'image. Le résultat est identique pixel par pixel, mais bien plus rapide. |
| **Threads (fils d'exécution) / cœurs** | Le nombre de calculs menés en parallèle. La Pi a 4 cœurs ; nous utilisons 4 threads. |
| **Watts (W)** | La puissance électrique consommée. |
| **Énergie par image (J/image)** | L'énergie consommée pour traiter une image : puissance ÷ FPS. Plus c'est bas, plus c'est vert. |
| **Puissance nette** | Puissance pendant le calcul moins puissance au repos. On ne compte que ce que coûte le modèle. |
| **PMIC** | La puce de la Pi 5 qui gère l'alimentation. Elle sait mesurer la consommation, ce qui nous sert de wattmètre interne. |
| **FPS/W** | L'efficacité : le nombre d'images par seconde pour chaque watt. |
| **Température / throttling (bridage)** | Quand la Pi chauffe trop (environ 80 °C et plus), elle ralentit toute seule pour se protéger. On surveille la température et l'indicateur `throttled`. |
| **0x80000** | Un code de la Pi qui veut dire « la limite de 80 °C a été atteinte au moins une fois depuis le démarrage ». C'est un souvenir, pas un bridage en cours. Il s'efface au redémarrage. |
| **Ventilateur (Active Cooler)** | Il refroidit la Pi. Sans lui, elle chauffe et ralentit. |
| **Overclocking** | Faire tourner le processeur plus vite que prévu. **Nous avons refusé** : risque de chauffe et d'instabilité. |
| **jury.sh** | Notre script de mesure officielle en une commande, devant le jury. Il vérifie que la Pi est prête (rien d'autre ne tourne, température basse), puis mesure 300 images et affiche le tableau et les points. |
| **Chauffe (warmup)** | Les premières images, non comptées, car le programme démarre plus lentement. |
| **Démo en direct (live_server)** | La page web de la Pi (port 8080) qui montre les détections en temps réel. |
| **Processus resté actif** | Le 5 décembre au soir, un programme lancé par SSH a continué de tourner en cachette et a ralenti toutes les mesures. Solution : redémarrer la Pi avant le jury. |

---

## 8. L'optimisation (rendre le modèle plus rapide)

| Mot | Explication simple |
|---|---|
| **Optimisation** | Chercher automatiquement les meilleurs réglages. |
| **Tuner / auto-tuning** | Un programme qui essaie beaucoup de réglages, les mesure et garde le meilleur. |
| **Espace de recherche** | La liste des réglages possibles : nombre de threads, options de NCNN (winograd, sgemm, packing, lightmode…), affinité des cœurs, etc. |
| **Essai (trial)** | Un réglage testé et mesuré. |
| **Optuna** | La bibliothèque Python que nous utilisons pour l'optimisation. |
| **Mini-tuning** | Une petite optimisation des hyperparamètres d'entraînement (learning rate, mosaic, copy-paste…) sur la validation. Elle a donné le modèle final à 120 epochs. |
| **TPE (Tree-structured Parzen Estimator)** | Une méthode « intelligente » : elle apprend des essais précédents où chercher les bons réglages, au lieu de chercher au hasard. |
| **Hyperband / BOHB** | Hyperband arrête tôt les essais qui s'annoncent mauvais (mesure sur 20 images, puis 60, puis 150) pour gagner du temps. BOHB = TPE + Hyperband. C'est le **tour 1**. |
| **Fidélité** | La quantité de mesure donnée à un essai (20, 60 ou 150 images). Peu d'images = mesure rapide mais moins sûre. |
| **Multi-objectif / MOTPE** | Optimiser plusieurs buts à la fois (énergie la plus basse **et** FPS le plus haut), sous des **contraintes** (FPS ≥ 10,3, p95 ≤ 145 ms). C'est le **tour 2**. |
| **Démarrage à chaud (warm start)** | Réutiliser les résultats du tour précédent pour ne pas repartir de zéro. |
| **Hypervolume** | Une mesure de la qualité d'un front de Pareto. Si elle monte, l'optimisation progresse. |
| **Importance des paramètres (PED-ANOVA)** | Une méthode qui dit quels réglages comptent vraiment pour la vitesse ou l'énergie. |
| **irace / course itérée (F-Race)** | Le **tour 3** côté exécution. On fait « courir » plusieurs réglages sur les mêmes images et on élimine au fur et à mesure ceux qui sont nettement plus lents. Résultat : aucun réglage meilleur que l'actuel. |
| **Course finale (race)** | La comparaison finale des meilleurs candidats, avec beaucoup d'images et 2 passages en ordre inversé (pour équilibrer l'effet de la chaleur). |
| **Élagage (pruning)** | Le **tour 3** côté modèle. On retire les canaux les moins utiles du réseau : le modèle devient plus petit et plus rapide. |
| **Élagage structuré** | On retire des canaux entiers, ce qui accélère réellement le calcul (et pas seulement quelques poids isolés). |
| **Torch-Pruning / DepGraph** | La bibliothèque utilisée. DepGraph trouve automatiquement les couches liées entre elles, pour couper partout de façon cohérente. |
| **Ratio d'élagage (p20)** | Le pourcentage de canaux retirés. **p20 = 20 %**. C'est notre modèle officiel : 9,0 GFLOPs au lieu de 10,4, et 2,12 millions de paramètres au lieu de 2,86. |
| **Analyse de sensibilité** | On teste couche par couche ce que coûte l'élagage. Les premières couches (1 à 3) sont fragiles : on ne les coupe pas. |
| **Multiples de 8 (round_to 8)** | NCNN en FP16 calcule les canaux par paquets de 8. Si on garde des nombres de canaux multiples de 8, l'élagage accélère vraiment. Avec des multiples de 4, il n'y avait aucun gain. |
| **FLOPs / GFLOPs / MACs** | Le nombre d'opérations de calcul pour traiter une image (G = milliard). Moins de FLOPs, en général, veut dire plus rapide. Le cahier des charges demande de le déclarer. |
| **Perte due à l'optimisation** | La précision perdue en rendant le modèle plus léger. Pour p20 : validation NCNN 0,5515 → 0,5370 ; test 0,5244 → 0,5059. Nous la déclarons dans le rapport. |
| **Prédictions identiques** | Les réglages d'exécution ne doivent pas changer les résultats du modèle. Nous le vérifions à chaque essai. |
| **Transfert (Li et al., KDD 2022)** | Réutiliser ce qu'on a appris aux tours 1 et 2 pour réduire la recherche du tour 3. |

---

## 9. L'agent n8n et le tableau de bord (partie P6)

| Mot | Explication simple |
|---|---|
| **Agent IA / AutoML** | Un programme qui lance lui-même des expériences, mesure, compare et recommande, sans qu'on clique à chaque étape. |
| **n8n** | Un logiciel d'automatisation visuel : on relie des « nœuds » (étapes) pour construire un **workflow**. |
| **Workflow** | Une suite d'étapes automatiques : vérifier la Pi → planifier → mesurer chaque configuration → calculer les statistiques → construire le Pareto. |
| **Webhook** | Une adresse web qui déclenche le workflow quand on l'appelle (par exemple, le bouton « Démarrer » du tableau de bord). |
| **Lab API** | Notre petit serveur local (127.0.0.1:8787), qui fait le lien entre le tableau de bord, n8n et la Pi. Lui seul a la clé SSH de la Pi. |
| **API** | Une « porte » qui permet à deux programmes de se parler. |
| **Podman** | Un outil qui fait tourner n8n dans un « conteneur » isolé sur le PC (comme Docker). |
| **Tableau de bord (dashboard, tuner.html)** | La page web qui montre tous nos résultats : runs, courbes, ablation, Pareto, tuners, tour 3, agent. Elle fonctionne hors ligne. |
| **Clé de chiffrement n8n** | Un secret de n8n. Elle n'est jamais publiée sur GitHub ni dans les livrables. |

---

## 10. Outils et organisation du travail

| Mot | Explication simple |
|---|---|
| **Python / script** | Le langage de programmation utilisé. Un script = un fichier de programme (nos scripts sont numérotés de 01 à 23). |
| **venv (environnement virtuel)** | Un dossier qui contient les bibliothèques Python du projet, séparées du reste de l'ordinateur. |
| **Git / GitHub / commit / push** | Git garde l'historique de toutes les versions du code. Un **commit** est une version enregistrée ; un **push** envoie les commits sur GitHub (en ligne) pour que l'équipe les récupère. |
| **systemd (systemd-run)** | Le gestionnaire de services de Linux. Nous l'utilisons pour lancer les longs calculs, qui continuent même si la fenêtre est fermée. |
| **File d'attente (queue)** | Une liste de calculs lancés l'un après l'autre automatiquement (par exemple les seeds sur le GPU). |
| **Log (journal)** | Un fichier texte où un programme écrit ce qu'il fait, pour pouvoir vérifier après coup. |
| **record.json** | Le résumé complet d'un entraînement : réglages, versions, seed, note à chaque epoch, résultats sur la validation et le test. |
| **Livrables** | Ce qu'on remet au jury : modèles (.pt et .onnx), code, versions, résultats des seeds, courbe de Pareto, rapport, prédictions. Notre zip : `work/deliverables/chameleons_livrables.zip`. |
| **Soumission** | Le fichier de prédictions sur le test (`chameleons_predictions.json`), à déposer sur le Google Drive. Seule la dernière soumission compte (5 au maximum). |

---

## 11. Nos chiffres clés (pour le pitch)

- Baseline YOLO11n-seg (3 seeds) : validation 0,514, test 0,488.
- SAM 2 copier-coller (3 seeds) : validation 0,518 ± 0,003, test 0,493.
- Modèle final complet (120 epochs, réglages optimisés) : validation 0,5445, test 0,5244.
- **Modèle officiel p20 (élagué de 20 %)** : validation 0,5425, test 0,5059, COCO AP 0,4991.
- Raspberry Pi 5 : de **4,7 FPS au départ à 11,06 FPS**, p95 de 245 ms à 101,6 ms, **10/10 points** sur le barème FPS + latence.
- Énergie : environ 0,41 à 0,46 J par image ; température maximale 77,4 °C.
