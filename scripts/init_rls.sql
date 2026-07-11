-- init_rls.sql
-- Runs automatically when the PostgreSQL container first starts.
-- Enables Row Level Security on all tenant-scoped tables.
--
-- RLS ensures that even if application-layer tenant_id filtering
-- is accidentally bypassed, the database itself prevents cross-tenant
-- data access.
--
-- How it works:
--   1. RLS is ENABLED on the table
--   2. A POLICY restricts SELECT/UPDATE/DELETE to rows where
--      tenant_id matches the current_setting('app.tenant_id')
--   3. The application sets this setting at the start of each request:
--         SET LOCAL app.tenant_id = '<tenant_id>'
--
-- NOTE: For prototype simplicity, the FastAPI app uses explicit
-- tenant_id filtering in all queries (which is sufficient).
-- This SQL adds a second layer of protection for production hardening.

-- Wait for tables to be created by SQLAlchemy (called after app startup)
-- These statements are idempotent (safe to run multiple times).

DO $$
BEGIN
    -- agents table
    IF EXISTS (SELECT FROM information_schema.tables WHERE table_name = 'agents') THEN
        ALTER TABLE agents ENABLE ROW LEVEL SECURITY;

        DROP POLICY IF EXISTS tenant_isolation_agents ON agents;
        CREATE POLICY tenant_isolation_agents ON agents
            USING (tenant_id::text = current_setting('app.tenant_id', true));
    END IF;

    -- documents table
    IF EXISTS (SELECT FROM information_schema.tables WHERE table_name = 'documents') THEN
        ALTER TABLE documents ENABLE ROW LEVEL SECURITY;

        DROP POLICY IF EXISTS tenant_isolation_documents ON documents;
        CREATE POLICY tenant_isolation_documents ON documents
            USING (tenant_id::text = current_setting('app.tenant_id', true));
    END IF;

    -- document_chunks table
    IF EXISTS (SELECT FROM information_schema.tables WHERE table_name = 'document_chunks') THEN
        ALTER TABLE document_chunks ENABLE ROW LEVEL SECURITY;

        DROP POLICY IF EXISTS tenant_isolation_chunks ON document_chunks;
        CREATE POLICY tenant_isolation_chunks ON document_chunks
            USING (tenant_id::text = current_setting('app.tenant_id', true));
    END IF;

    RAISE NOTICE 'RLS policies applied successfully.';
END;
$$;
