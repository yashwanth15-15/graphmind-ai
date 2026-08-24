import React, { useState } from 'react';
import { useApp } from '../../context/AppContext';
import { deleteDocument } from '../../api/client';
import { UploadDropzone } from './UploadDropzone';
import { DocumentCard } from './DocumentCard';
import { DocInspector } from './DocInspector';
import { ConfirmDialog } from './ConfirmDialog';
import { EmptyState } from '../common/EmptyState';
import { LoadingState } from '../common/LoadingState';
import { ErrorBanner } from '../common/ErrorBanner';
import { FolderPlus, Search, RefreshCw } from 'lucide-react';
import { Button } from '../common/Button';

export const DocumentList: React.FC = () => {
  const {
    documents,
    loadingDocuments,
    documentsError,
    refreshDocuments,
    setSelectedDocId,
    selectedDocId,
  } = useApp();

  const [inspectDocId, setInspectDocId] = useState<string | null>(null);
  const [deleteDocId, setDeleteDocId] = useState<string | null>(null);
  const [deleting, setDeleting] = useState(false);
  const [searchTerm, setSearchTerm] = useState('');

  const docToDelete = documents.find((d) => d.doc_id === deleteDocId);

  const handleDeleteConfirm = async () => {
    if (!deleteDocId) return;
    setDeleting(true);
    try {
      await deleteDocument(deleteDocId);
      if (selectedDocId === deleteDocId) {
        setSelectedDocId(null);
      }
      await refreshDocuments();
      setDeleteDocId(null);
    } catch (err: any) {
      alert(`Delete failed: ${err.message}`);
    } finally {
      setDeleting(false);
    }
  };

  const filteredDocuments = documents.filter(
    (doc) =>
      doc.filename.toLowerCase().includes(searchTerm.toLowerCase()) ||
      doc.doc_id.toLowerCase().includes(searchTerm.toLowerCase())
  );

  return (
    <div style={{ padding: '1.5rem 2rem', overflowY: 'auto', height: '100%', backgroundColor: 'var(--bg-app)' }}>
      {/* Upload Zone */}
      <UploadDropzone />

      {/* Header with Search & Count */}
      <div
        style={{
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          marginBottom: '1.25rem',
          flexWrap: 'wrap',
          gap: '1rem',
        }}
      >
        <div>
          <h3 style={{ fontSize: '1.15rem', fontWeight: 700, color: 'var(--text-primary)' }}>
            Indexed Knowledge Documents
          </h3>
          <p style={{ fontSize: '0.85rem', color: 'var(--text-muted)' }}>
            {documents.length} document{documents.length === 1 ? '' : 's'} indexed in Qdrant collection
          </p>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem' }}>
          <div style={{ position: 'relative', width: '220px' }}>
            <input
              type="text"
              placeholder="Search documents..."
              value={searchTerm}
              onChange={(e) => setSearchTerm(e.target.value)}
              style={{
                width: '100%',
                paddingLeft: '2rem',
                fontSize: '0.85rem',
              }}
            />
            <Search size={14} style={{ position: 'absolute', left: '0.75rem', top: '50%', transform: 'translateY(-50%)', color: 'var(--text-muted)' }} />
          </div>

          <Button
            variant="secondary"
            size="sm"
            onClick={refreshDocuments}
            loading={loadingDocuments}
            icon={<RefreshCw size={14} />}
          >
            Refresh
          </Button>
        </div>
      </div>

      {documentsError && <ErrorBanner message={documentsError} onRetry={refreshDocuments} />}

      {loadingDocuments && documents.length === 0 && (
        <LoadingState message="Loading indexed documents from Qdrant..." />
      )}

      {!loadingDocuments && documents.length === 0 && (
        <EmptyState
          icon={<FolderPlus size={28} />}
          title="No documents indexed yet"
          description="Drag and drop your knowledge base files above to extract text, compute embeddings, and populate Qdrant vector storage."
        />
      )}

      {/* Grid of Document Cards */}
      {documents.length > 0 && (
        <div
          style={{
            display: 'grid',
            gridTemplateColumns: 'repeat(auto-fill, minmax(300px, 1fr))',
            gap: '1.25rem',
            paddingBottom: '2rem',
          }}
        >
          {filteredDocuments.map((doc) => (
            <DocumentCard
              key={doc.doc_id}
              document={doc}
              onInspect={(id) => setInspectDocId(id)}
              onDelete={(id) => setDeleteDocId(id)}
            />
          ))}
        </div>
      )}

      {/* Modals */}
      <DocInspector docId={inspectDocId} onClose={() => setInspectDocId(null)} />

      <ConfirmDialog
        isOpen={!!deleteDocId}
        onClose={() => setDeleteDocId(null)}
        onConfirm={handleDeleteConfirm}
        title="Delete Document"
        message={`Are you sure you want to delete "${docToDelete?.filename || deleteDocId}"? All ${docToDelete?.total_chunks || 'associated'} vector embeddings will be permanently purged from Qdrant and mapped cache entries will be invalidated.`}
        confirmText="Delete Document"
        loading={deleting}
      />
    </div>
  );
};
