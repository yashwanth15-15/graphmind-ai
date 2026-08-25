import React, { useState, useEffect } from 'react';
import { getDocumentDetails } from '../../api/client';
import type { DocumentDetailResponse } from '../../types/api';
import { Modal } from '../common/Modal';
import { LoadingState } from '../common/LoadingState';
import { ErrorBanner } from '../common/ErrorBanner';
import { Badge } from '../common/Badge';
import { Layers, Hash, BookOpen, Search } from 'lucide-react';

export interface DocInspectorProps {
  docId: string | null;
  onClose: () => void;
}

export const DocInspector: React.FC<DocInspectorProps> = ({ docId, onClose }) => {
  const [details, setDetails] = useState<DocumentDetailResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [chunkFilter, setChunkFilter] = useState('');

  useEffect(() => {
    if (!docId) {
      setDetails(null);
      setChunkFilter('');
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

  const filteredChunks = (details?.chunks || []).filter((chunk) => {
    if (!chunkFilter.trim()) return true;
    const term = chunkFilter.toLowerCase();
    return (
      (chunk.text_preview && chunk.text_preview.toLowerCase().includes(term)) ||
      String(chunk.chunk_index).includes(term) ||
      String(chunk.page_number).includes(term)
    );
  });

  return (
    <Modal isOpen={!!docId} onClose={onClose} title="Document Details & Vector Chunks Inspector" maxWidth="780px">
      {loading && <LoadingState message="Retrieving chunk metadata from Qdrant vector store..." />}

      {error && <ErrorBanner message={error} />}

      {details && !loading && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: '1.25rem' }}>
          {/* Header Metadata Grid */}
          <div
            style={{
              backgroundColor: 'var(--bg-card)',
              border: '1px solid var(--border-subtle)',
              borderRadius: 'var(--radius-md)',
              padding: '1rem',
              display: 'grid',
              gridTemplateColumns: 'repeat(auto-fit, minmax(150px, 1fr))',
              gap: '1rem',
            }}
          >
            <div>
              <span style={{ fontSize: '10.5px', color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
                Filename
              </span>
              <div style={{ fontWeight: 700, color: 'var(--text-primary)', fontSize: '0.95rem', marginTop: '2px' }} className="truncate" title={details.filename}>
                {details.filename}
              </div>
            </div>

            <div>
              <span style={{ fontSize: '10.5px', color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
                Document ID
              </span>
              <div style={{ fontFamily: 'var(--font-mono)', fontSize: '0.82rem', color: '#cbd5e1', marginTop: '2px' }} className="truncate">
                {details.doc_id}
              </div>
            </div>

            <div>
              <span style={{ fontSize: '10.5px', color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
                Total Chunks
              </span>
              <div style={{ fontWeight: 700, color: 'var(--accent-cyan)', fontSize: '0.95rem', marginTop: '2px' }}>
                {details.total_chunks} chunks
              </div>
            </div>

            <div>
              <span style={{ fontSize: '10.5px', color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
                Format / Pages
              </span>
              <div style={{ display: 'flex', alignItems: 'center', gap: '6px', marginTop: '4px' }}>
                <Badge variant="primary" size="sm">
                  {details.document_type.toUpperCase()}
                </Badge>
                <span style={{ fontSize: '11.5px', color: 'var(--text-secondary)' }}>
                  {details.page_count ?? (details.page_numbers?.length ?? 1)} section(s)
                </span>
              </div>
            </div>
          </div>

          {/* Chunk Previews Section */}
          <div>
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '0.75rem', flexWrap: 'wrap', gap: '0.5rem' }}>
              <h4
                style={{
                  fontSize: '0.9rem',
                  fontWeight: 700,
                  color: 'var(--text-primary)',
                  display: 'flex',
                  alignItems: 'center',
                  gap: '6px',
                }}
              >
                <Layers size={15} style={{ color: 'var(--primary)' }} />
                Indexed Chunks ({filteredChunks.length} of {details.chunks ? details.chunks.length : 0})
              </h4>

              {/* Chunk search filter */}
              <div style={{ position: 'relative', width: '220px' }}>
                <input
                  type="text"
                  placeholder="Filter chunk text..."
                  value={chunkFilter}
                  onChange={(e) => setChunkFilter(e.target.value)}
                  style={{
                    width: '100%',
                    paddingLeft: '1.8rem',
                    fontSize: '11.5px',
                    paddingTop: '4px',
                    paddingBottom: '4px',
                  }}
                />
                <Search size={12} style={{ position: 'absolute', left: '0.6rem', top: '50%', transform: 'translateY(-50%)', color: 'var(--text-muted)' }} />
              </div>
            </div>

            {filteredChunks.length > 0 ? (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '0.6rem', maxHeight: '360px', overflowY: 'auto' }}>
                {filteredChunks.map((chunk, idx) => (
                  <div
                    key={chunk.chunk_id || idx}
                    style={{
                      backgroundColor: 'var(--bg-input)',
                      border: '1px solid var(--border-subtle)',
                      borderRadius: 'var(--radius-md)',
                      padding: '0.75rem 0.85rem',
                      fontSize: '0.84rem',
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
                      <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
                        <Hash size={11} style={{ color: 'var(--primary)' }} />
                        <span style={{ fontWeight: 600, color: 'var(--text-secondary)' }}>
                          Chunk #{chunk.chunk_index !== undefined ? chunk.chunk_index : idx}
                        </span>
                      </div>
                      {chunk.page_number !== undefined && (
                        <div style={{ display: 'flex', alignItems: 'center', gap: '4px' }}>
                          <BookOpen size={11} style={{ color: 'var(--accent-cyan)' }} />
                          <span>Page {chunk.page_number}</span>
                        </div>
                      )}
                    </div>
                    <p style={{ color: '#e2e8f0', lineHeight: 1.45, margin: 0, whiteSpace: 'pre-wrap', wordBreak: 'break-word', fontSize: '0.85rem' }}>
                      {chunk.text_preview || '(No text preview stored for this chunk)'}
                    </p>
                  </div>
                ))}
              </div>
            ) : (
              <p style={{ fontSize: '0.85rem', color: 'var(--text-muted)', padding: '1rem', textAlign: 'center' }}>
                {chunkFilter ? 'No chunks match your search query.' : 'No chunk previews available for this document.'}
              </p>
            )}
          </div>
        </div>
      )}
    </Modal>
  );
};
