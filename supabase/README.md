# Mettre en place Supabase pour la communauté

Le dépôt contient déjà le schéma du forum :
`migrations/202612010001_community.sql`. Il crée les profils, discussions,
réponses, règles de sécurité RLS et le profil automatique à l’inscription.

## 1. Créer le projet Supabase

1. Connecte-toi au tableau de bord Supabase et choisis **New project**.
2. Crée une organisation si le tableau de bord le demande.
3. Nom du projet : `sene-disease-community`.
4. Génère un mot de passe de base de données unique et conserve-le dans un
   gestionnaire de mots de passe. L’application Streamlit n’en a pas besoin.
5. Choisis une région proche des producteurs qui utiliseront l’application.
6. Attends que l’état du projet soit **Healthy**.

## 2. Créer les tables et activer leurs règles de sécurité

1. Ouvre **SQL Editor** dans le projet Supabase.
2. Dans le dépôt, ouvre
   `supabase/migrations/202612010001_community.sql` et copie tout son contenu.
3. Colle le SQL dans une nouvelle requête et sélectionne **Run**.
4. Vérifie dans **Table Editor** que les tables suivantes existent :
   `community_profiles`, `community_posts` et `community_comments`.
5. Ne désactive pas RLS. La migration active RLS et définit les règles de lecture
   publique, de publication réservée aux utilisateurs connectés et de gestion
   des propres discussions/réponses.

La migration peut être réexécutée si nécessaire : les tables, index, fonctions
et politiques utilisent des opérations idempotentes.

## 3. Régler la connexion par e-mail

1. Dans **Authentication → Providers**, vérifie que **Email** est activé.
2. Pour les essais, garde la confirmation d’adresse e-mail activée.
3. Dans **Authentication → URL Configuration**, définis **Site URL** sur
   l’adresse de l’application Streamlit utilisée pour les essais, par exemple
   `http://localhost:8501`.
4. Quand l’application sera déployée, remplace cette URL par son adresse HTTPS.
   Ajoute aussi cette adresse aux **Redirect URLs**.
5. Lorsqu’un producteur s’inscrit, il doit confirmer l’adresse e-mail depuis le
   message reçu, puis se connecter dans l’application.

## 4. Relier l’application Streamlit

Dans **Project Settings → API** (ou **API Keys**, selon la version du tableau de
bord), copie :

- **Project URL** ;
- une clé publique **Publishable** (`sb_publishable_...`) ou l’ancienne clé
  publique **anon**.

Ne copie jamais la clé **Secret** (`sb_secret_...`) ni l’ancienne clé
`service_role` dans l’application. Elles contournent les protections RLS.

Pour l’exécution locale, crée le fichier
`.streamlit/secrets.toml` (il ne faut pas le committer) :

```toml
SUPABASE_URL = "https://<project-ref>.supabase.co"
SUPABASE_ANON_KEY = "sb_publishable_<clé-publique>"
FACEBOOK_COMMUNITY_URL = "https://www.facebook.com/share/1NihohX5Qc/"
```

Le nom `SUPABASE_ANON_KEY` est conservé pour compatibilité avec le code ; il
accepte la clé publique Publishable ou anon. Dans les deux cas, la clé sert
uniquement à identifier le projet. L’application n’envoie le jeton Bearer que
pour la session d’un utilisateur connecté.

Pour l’application hébergée, ajoute les mêmes valeurs dans les **Secrets** de
Streamlit, sans guillemets supplémentaires. Ne colle pas les clés dans le chat
ni dans les fichiers suivis par Git.

## 5. Vérifier le branchement

1. Lance `streamlit run app.py`.
2. Ouvre la page **Communauté** : les discussions publiques doivent s’afficher,
   même avant la connexion.
3. Crée un compte avec une adresse e-mail accessible et un mot de passe d’au
   moins 8 caractères.
4. Confirme l’adresse depuis l’e-mail, connecte-toi, publie une discussion et
   ajoute une réponse.
5. Dans **Table Editor**, confirme que le profil, la discussion et la réponse
   sont enregistrés.

Pour attribuer le badge expert, un administrateur doit modifier `role` en
`expert` dans `community_profiles`. Ne donne jamais ce rôle depuis l’interface
publique.

Les messages et profils sont des données de forum partagées. Les images et
pièces jointes ne sont pas incluses dans cette première version.
