import { publicDemo } from '../../api/mode';
import React from 'react';
import { FileText, Trash2, Eye, MessageSquare, Network } from 'lucide-react';
import type { DocumentSummary } from '../../types/api';
import { Badge } from '../common/Badge';
import { Button } from '../common/Button';
import { useApp } from '../../context/AppContext';

export interface DocumentCardProps {
  document: DocumentSummary;
  onInspect: (docId: string) => void;
  onDelete: (docId: string) => void;
}

export const DocumentCard: React.FC<DocumentCardProps> = ({ document, onInspect, onDelete }) => {
  const { selectedDocId, setSelectedDocId, setActiveTab, navigateToGraphDoc } = useApp();
  const isScoped = selectedDocId === document.doc_id;

  const handleScopeChat = () => {
    setSelectedDocId(document.doc_id);
    setActiveTab('ask');
  };

  const handleViewInGraph = () => {
    navigateToGraphDoc(document.doc_id);
  };

  const getFormatVariant = (type: string) => {
    switch (type.toLowerCase()) {
      case 'pdf':
        return 'rose';
      case 'pptx':
        return 'amber';
      case 'txt':
        return 'cyan';
      default:
        return 'primary';
    }
  };

  return (
    <div
      style={{
        backgroundColor: 'var(--bg-card)',
        border: isScoped ? '1px solid var(--primary)' : '1px solid var(--border-subtle)',
        borderRadius: 'var(--radius-lg)',
        padding: '1.25rem',
        display: 'flex',
        flexDirection: 'column',
        justifyContent: 'space-between',
        gap: '1rem',
        boxShadow: isScoped ? 'var(--shadow-glow)' : 'var(--shadow-sm)',
        transition: 'all var(--transition-fast)',
      }}
      onMouseEnter={(e) => {
        if (!isScoped) {
          e.currentTarget.style.borderColor = 'var(--border-medium)';
          e.currentTarget.style.backgroundColor = 'var(--bg-card-hover)';
        }
      }}
      onMouseLeave={(e) => {
        if (!isScoped) {
          e.currentTarget.style.borderColor = 'var(--border-subtle)';
          e.currentTarget.style.backgroundColor = 'var(--bg-card)';
        }
      }}
    >
      <div>
        {/* Top line: icon + badge + delete button */}
        <div style={{ display: 'flex', alignItems: 'flex-start', justifyContent: 'space-between', marginBottom: '0.75rem' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.6rem' }}>
            <div
              style={{
                width: '38px',
                height: '38px',
                borderRadius: 'var(--radius-md)',
                backgroundColor: 'rgba(99, 102, 241, 0.12)',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                color: 'var(--primary)',
              }}
            >
              <FileText size={20} />
            </div>
            <div>
              <Badge variant={getFormatVariant(document.document_type)} size="sm">
                {document.document_type.toUpperCase()}
              </Badge>
            </div>
          </div>

          {!publicDemo && <button
            onClick={() => onDelete(document.doc_id)}
            style={{
              color: 'var(--text-muted)',
              padding: '6px',
              borderRadius: 'var(--radius-sm)',
              transition: 'color var(--transition-fast)',
            }}
            title="Delete document and purge vectors from Qdrant"
            onMouseEnter={(e) => (e.currentTarget.style.color = 'var(--accent-rose)')}
            onMouseLeave={(e) => (e.currentTarget.style.color = 'var(--text-muted)')}
          >
            <Trash2 size={15} />
          </button>}
        </div>

        {/* Filename & ID */}
        <h4
          style={{
            fontSize: '0.98rem',
            fontWeight: 700,
            color: 'var(--text-primary)',
            marginBottom: '0.25rem',
            lineHeight: 1.3,
          }}
          className="truncate"
          title={document.filename}
        >
          {document.filename}
        </h4>
        <div style={{ fontSize: '11px', fontFamily: 'var(--font-mono)', color: 'var(--text-muted)' }} className="truncate">
          ID: {document.doc_id}
        </div>
      </div>

      {/* Stats footer & Actions */}
      <div style={{ borderTop: '1px solid var(--border-subtle)', paddingTop: '0.75rem' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '11.5px', color: 'var(--text-secondary)', marginBottom: '0.75rem' }}>
          <span>
            <strong style={{ color: 'var(--text-primary)' }}>{document.total_chunks}</strong> chunks
          </span>
          <span>
            <strong style={{ color: 'var(--text-primary)' }}>{document.page_count || 1}</strong> {document.page_count === 1 ? 'section/page' : 'sections/pages'}
          </span>
        </div>

        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr 1fr', gap: '0.4rem' }}>
          <Button
            variant="secondary"
            size="sm"
            onClick={() => onInspect(document.doc_id)}
            icon={<Eye size={12} />}
            style={{ fontSize: '11px', padding: '4px 6px' }}
            title="Inspect chunk splits and previews"
          >
            Inspect
          </Button>

          <Button
            variant="secondary"
            size="sm"
            onClick={handleViewInGraph}
            icon={<Network size={12} />}
            style={{ fontSize: '11px', padding: '4px 6px' }}
            title="View document node in Knowledge Graph"
          >
            Graph
          </Button>

          <Button
            variant={isScoped ? 'primary' : 'secondary'}
            size="sm"
            onClick={handleScopeChat}
            icon={<MessageSquare size={12} />}
            style={{ fontSize: '11px', padding: '4px 6px' }}
            title="Open Ask tab scoped to this document"
          >
            {isScoped ? 'In Scope' : 'Scope'}
          </Button>
        </div>
      </div>
    </div>
  );
};
