
-- Add metadata for original uploaded PDF files.

ALTER TABLE financial_documents
ADD COLUMN IF NOT EXISTS file_hash VARCHAR(64);

ALTER TABLE financial_documents
ADD COLUMN IF NOT EXISTS file_size_bytes INTEGER;

-- Prevent duplicate PDF content.
-- Multiple NULL values are allowed for older records.

CREATE UNIQUE INDEX IF NOT EXISTS
uq_financial_documents_file_hash
ON financial_documents (file_hash)
WHERE file_hash IS NOT NULL;
