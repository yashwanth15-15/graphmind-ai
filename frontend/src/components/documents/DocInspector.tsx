import React, { useState, useEffect } from 'react';
import { getDocumentDetails } from '../../api/client';
import type { DocumentDetailResponse } from '../../types/api';
import { Modal } from '../common/Modal';
import { LoadingState } from '../common/LoadingState';
import { ErrorBanner } from '../common/ErrorBanner';
import { Badge } from '../common/Badge';
import { Layers } from 'lucide-react';

export interface DocInspectorProps {
  docId: string | null;
  onClose: () => void;
}

export const DocInspector: React.FC<DocInspectorProps> = ({ docId, onClose }) => {
  const [details, setDetails] = useState<DocumentDetailResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!docId) {
      setDetails(null);
      return;
    }

    const fetchDetails = async () => {
      setLoading(true);
      setError(null);
      try {
        const res = await getDocumentDetails(docId);
        setDetails(res);
      } catch (err: any) {
        setError(err.detail || err.message || 'Failed to fetch document metadata.');
      } finally {
        setLoading(false);
      }
    };

    fetchDetails();
  }, [docId]);

  if (!docId) return null;

  return (
    <Modal isOpen={!!docId} onClose={onClose} title="Document Details & Chunk Inspector" maxWidth="750px">
      {loading && <LoadingState message="Fetching chunk metadata from Qdrant..." />}

      {error && <ErrorBanner message={error} />}

      {details && !loading && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: '1.25rem' }}>
          {/* Header metadata summary */}
          <div
            style={{
              backgroundColor: 'var(--bg-card)',
              border: '1px solid var(--border-subtle)',
              borderRadius: 'var(--radius-md)',
              padding: '1rem',
              display: 'grid',
              gridTemplateColumns: 'repeat(auto-fit, minmax(140px, 1fr))',
              gap: '1rem',
            }}
          >
            <div>
              <span style={{ fontSize: '11px', color: 'var(--text-muted)', textTransform: 'uppercase' }}>
                Filename
              </span>
              <div style={{ fontWeight: 600, color: 'var(--text-primary)', fontSize: '0.95rem' }}>
                {details.filename}
              </div>
            </div>

            <div>
              <span style={{ fontSize: '11px', color: 'var(--text-muted)', textTransform: 'uppercase' }}>
                Document ID
              </span>
              <div style={{ fontFamily: 'monospace', fontSize: '0.85rem', color: '#a5b4fc' }}>
                {details.doc_id}
              </div>
            </div>

            <div>
              <span style={{ fontSize: '11px', color: 'var(--text-muted)', textTransform: 'uppercase' }}>
                Total Chunks
              </span>
              <span style={{ fontWeight: 600, color: 'var(--accent-cyan)', fontSize: '0.95rem' }}>
                {details.total_chunks} chunks
              </span>
            </div>

            <div>
              <span style={{ fontSize: '11px', color: 'var(--text-muted)', textTransform: 'uppercase' }}>
                Format / Pages
              </span>
              <div style={{ display: 'flex', alignItems: 'center', gap: '6px', marginTop: '2px' }}>
                <Badge variant="primary" size="sm">
                  {details.document_type.toUpperCase()}
                </Badge>
                <span style={{ fontSize: '12px', color: 'var(--text-secondary)' }}>
                  {details.page_count ?? (details.page_numbers?.length ?? 1)} page(s)
                </span>
              </div>
            </div>
          </div>

          {/* Chunk Previews Section */}
          <div>
            <h4
              style={{
                fontSize: '0.9rem',
                fontWeight: 600,
                color: 'var(--text-primary)',
                marginBottom: '0.75rem',
                display: 'flex',
                alignItems: 'center',
                gap: '6px',
              }}
            >
              <Layers size={15} style={{ color: 'var(--primary)' }} />
              Indexed Chunk Previews ({details.chunks ? details.chunks.length : 0})
            </h4>

            {details.chunks && details.chunks.length > 0 ? (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '0.6rem', maxHeight: '350px', overflowY: 'auto' }}>
                {details.chunks.map((chunk, idx) => (
                  <div
                    key={chunk.chunk_id || idx}
                    style={{
                      backgroundColor: 'var(--bg-input)',
                      border: '1px solid var(--border-subtle)',
                      borderRadius: 'var(--radius-md)',
                      padding: '0.75rem',
                      fontSize: '0.85rem',
                    }}
                  >
                    <div
                      style={{
                        display: 'flex',
                        alignItems: 'center',
                        justifyContent: 'space-between',
                        marginBottom: '0.4rem',
                        fontSize: '11px',
                        color: 'var(--text-muted)',
                      }}
                    >
                      <span style={{ fontWeight: 600, color: 'var(--text-secondary)' }}>
                        Chunk #{chunk.chunk_index !== undefined ? chunk.chunk_index : idx}
                      </span>
                      <span>Page {chunk.page_number || 1}</span>
                    </div>
                    <p style={{ color: '#e2e8f0', lineHeight: 1.4, margin: 0, whiteSpace: 'pre-wrap' }}>
                      {chunk.text_preview || '(No text preview available)'}
                    </p>
                  </div>
                ))}
              </div>
            ) : (
              <p style={{ fontSize: '0.85rem', color: 'var(--text-muted)' }}>
                No chunk text previews available for this document.
              </p>
            )}
          </div>
        </div>
      )}
    </Modal>
  );
};
