-- 0021_grant_owner_service_delete
--
-- Tujuan:
--   Memberi owner izin menghapus layanan yang belum pernah dipakai pada pesanan
--   melalui server function deleteService (DELETE public.services memakai JWT owner).
--
-- Dependency:
--   - Migration 0018 hanya memberi INSERT dan UPDATE kolom pada public.services,
--     sehingga DELETE perlu diberikan eksplisit untuk authenticated.
--   - RLS policy services_delete_owner tetap membatasi DELETE hanya untuk owner
--     dan menolak sesi tanpa profil (NULL).
--   - Layanan yang masih direferensikan order_items dilindungi foreign key
--     ON DELETE RESTRICT (SQLSTATE 23503); deleteService memetakan kegagalan ini
--     menjadi pesan agar owner menonaktifkan layanan.
--   - Tidak memberi DELETE pada tabel transaksi.

DROP POLICY IF EXISTS "services_delete_owner" ON public.services;

CREATE POLICY "services_delete_owner" ON public.services
  FOR DELETE TO authenticated
  USING (public.current_user_role() IS NOT DISTINCT FROM 'owner');

GRANT DELETE ON TABLE public.services TO authenticated;
