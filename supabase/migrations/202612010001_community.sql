create table if not exists public.community_profiles (
    user_id uuid primary key references auth.users(id) on delete cascade,
    display_name text not null check (char_length(display_name) between 2 and 50),
    role text not null default 'producer'
        check (role in ('producer', 'expert', 'admin')),
    created_at timestamptz not null default now()
);

create or replace function public.create_community_profile()
returns trigger
language plpgsql
security definer
set search_path = public
as $$
declare
    profile_name text;
begin
    profile_name := left(
        coalesce(
            nullif(trim(new.raw_user_meta_data ->> 'display_name'), ''),
            nullif(split_part(coalesce(new.email, ''), '@', 1), ''),
            'Producteur'
        ),
        50
    );
    if char_length(profile_name) < 2 then
        profile_name := 'Producteur';
    end if;

    insert into public.community_profiles (user_id, display_name)
    values (new.id, profile_name)
    on conflict (user_id) do nothing;
    return new;
end;
$$;

drop trigger if exists create_community_profile_after_signup on auth.users;
create trigger create_community_profile_after_signup
    after insert on auth.users
    for each row execute procedure public.create_community_profile();

create or replace function public.is_community_admin()
returns boolean
language sql
stable
security definer
set search_path = public
as $$
    select exists (
        select 1
        from public.community_profiles
        where user_id = auth.uid() and role = 'admin'
    );
$$;

create table if not exists public.community_posts (
    id uuid primary key default gen_random_uuid(),
    author_id uuid not null default auth.uid()
        references public.community_profiles(user_id) on delete cascade,
    title text not null check (char_length(title) between 5 and 120),
    body text not null check (char_length(body) between 10 and 5000),
    topic text not null
        check (topic in ('general', 'culture', 'disease', 'market', 'expert')),
    crop text,
    is_published boolean not null default true,
    created_at timestamptz not null default now()
);

create table if not exists public.community_comments (
    id uuid primary key default gen_random_uuid(),
    post_id uuid not null references public.community_posts(id) on delete cascade,
    author_id uuid not null default auth.uid()
        references public.community_profiles(user_id) on delete cascade,
    body text not null check (char_length(body) between 1 and 3000),
    created_at timestamptz not null default now()
);

create index if not exists community_posts_created_at_idx
    on public.community_posts (created_at desc);
create index if not exists community_posts_topic_created_at_idx
    on public.community_posts (topic, created_at desc);
create index if not exists community_comments_post_created_at_idx
    on public.community_comments (post_id, created_at);

alter table public.community_profiles enable row level security;
alter table public.community_posts enable row level security;
alter table public.community_comments enable row level security;

grant select on public.community_profiles to anon, authenticated;
grant update (display_name) on public.community_profiles to authenticated;
grant select, insert, update, delete on public.community_posts to authenticated;
grant select on public.community_posts to anon;
grant select, insert, update, delete on public.community_comments to authenticated;
grant select on public.community_comments to anon;
grant execute on function public.is_community_admin() to authenticated, anon;

drop policy if exists "Public can read community profiles" on public.community_profiles;
create policy "Public can read community profiles"
    on public.community_profiles for select
    using (true);

drop policy if exists "Users can update their display name" on public.community_profiles;
create policy "Users can update their display name"
    on public.community_profiles for update to authenticated
    using (user_id = auth.uid())
    with check (user_id = auth.uid());

drop policy if exists "Public can read published discussions" on public.community_posts;
create policy "Public can read published discussions"
    on public.community_posts for select
    using (is_published or public.is_community_admin());

drop policy if exists "Authenticated users can create discussions" on public.community_posts;
create policy "Authenticated users can create discussions"
    on public.community_posts for insert to authenticated
    with check (author_id = auth.uid());

drop policy if exists "Authors and admins can update discussions" on public.community_posts;
create policy "Authors and admins can update discussions"
    on public.community_posts for update to authenticated
    using (author_id = auth.uid() or public.is_community_admin())
    with check (author_id = auth.uid() or public.is_community_admin());

drop policy if exists "Authors and admins can delete discussions" on public.community_posts;
create policy "Authors and admins can delete discussions"
    on public.community_posts for delete to authenticated
    using (author_id = auth.uid() or public.is_community_admin());

drop policy if exists "Public can read comments on published discussions" on public.community_comments;
create policy "Public can read comments on published discussions"
    on public.community_comments for select
    using (
        exists (
            select 1
            from public.community_posts
            where id = community_comments.post_id and is_published
        )
        or public.is_community_admin()
    );

drop policy if exists "Authenticated users can comment on published discussions" on public.community_comments;
create policy "Authenticated users can comment on published discussions"
    on public.community_comments for insert to authenticated
    with check (
        author_id = auth.uid()
        and exists (
            select 1
            from public.community_posts
            where id = community_comments.post_id and is_published
        )
    );

drop policy if exists "Authors and admins can update comments" on public.community_comments;
create policy "Authors and admins can update comments"
    on public.community_comments for update to authenticated
    using (author_id = auth.uid() or public.is_community_admin())
    with check (author_id = auth.uid() or public.is_community_admin());

drop policy if exists "Authors and admins can delete comments" on public.community_comments;
create policy "Authors and admins can delete comments"
    on public.community_comments for delete to authenticated
    using (author_id = auth.uid() or public.is_community_admin());
