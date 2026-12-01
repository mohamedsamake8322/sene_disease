# Configurer le forum Sènè Disease

1. Créez un projet Supabase et activez la confirmation des adresses e-mail.
2. Exécutez `migrations/202612010001_community.sql` dans le SQL Editor de Supabase.
3. Dans les secrets de Streamlit, ajoutez les valeurs suivantes :

   ```toml
   SUPABASE_URL = "https://<project-ref>.supabase.co"
   SUPABASE_ANON_KEY = "<publishable-or-anon-key>"
   FACEBOOK_COMMUNITY_URL = "https://www.facebook.com/share/1NihohX5Qc/"
   ```

4. N’ajoutez jamais la clé `service_role` aux secrets utilisés par l’application.
   Le forum utilise la clé publique et applique les règles RLS de la migration.
5. Pour accorder le badge expert, un administrateur doit modifier `role` dans
   `community_profiles` depuis l’interface d’administration Supabase.

Le lien Facebook fourni par le propriétaire est intégré par défaut ; vous pouvez
le remplacer avec `FACEBOOK_COMMUNITY_URL`. Les discussions peuvent être lues publiquement ; la connexion par e-mail est
nécessaire pour publier ou répondre. Les pièces jointes et la modération depuis
l’interface administrateur sont à ajouter dans une étape suivante.
