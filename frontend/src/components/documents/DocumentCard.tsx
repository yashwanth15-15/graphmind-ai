import React from 'react';
import { FileText, Trash2, Eye, MessageSquare } from 'lucide-react';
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
  const { selectedDocId, setSelectedDocId, setActiveTab } = useApp();
  const isScoped = selectedDocId === document.doc_id;

  const handleScopeChat = () => {
    setSelectedDocId(document.doc_id);
    setActiveTab('chat');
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
    >
      <div>
        {/* Top line: icon + badge + delete button */}
        <div style={{ display: 'flex', alignItems: 'flex-start', justifyContent: 'space-between', marginBottom: '0.75rem' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
            <div
              style={{
                width: '36px',
                height: '36px',
                borderRadius: 'var(--radius-md)',
                backgroundColor: 'rgba(255, 255, 255, 0.05)',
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

          <button
            onClick={() => onDelete(document.doc_id)}
            style={{
              color: 'var(--text-muted)',
              padding: '6px',
              borderRadius: 'var(--radius-sm)',
            }}
            title="Delete document and purge vectors"
          >
            <Trash2 size={16} style={{ color: 'var(--text-muted)' }} />
          </button>
        </div>

        {/* Filename & ID */}
        <h4
          style={{
            fontSize: '1rem',
            fontWeight: 600,
            color: 'var(--text-primary)',
            marginBottom: '0.25rem',
            overflow: 'hidden',
            textOverflow: 'ellipsis',
            whiteSpace: 'nowrap',
          }}
          title={document.filename}
        >
          {document.filename}
        </h4>
        <div style={{ fontSize: '11px', fontFamily: 'monospace', color: 'var(--text-muted)' }}>
          ID: {document.doc_id}
        </div>
      </div>

      {/* Stats footer & Actions */}
      <div style={{ borderTop: '1px solid var(--border-subtle)', paddingTop: '0.75rem' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '12px', color: 'var(--text-secondary)', marginBottom: '0.75rem' }}>
          <span>
            <strong>{document.total_chunks}</strong> chunks
          </span>
          <span>
            <strong>{document.page_count}</strong> pages/sections
          </span>
        </div>

        <div style={{ display: 'flex', gap: '0.5rem' }}>
          <Button
            variant="secondary"
            size="sm"
            style={{ flex: 1 }}
            onClick={() => onInspect(document.doc_id)}
            icon={<Eye size={13} />}
          >
            Inspect
          </Button>
          <Button
            variant={isScoped ? 'primary' : 'ghost'}
            size="sm"
            style={{ flex: 1 }}
            onClick={handleScopeChat}
            icon={<MessageSquare size={13} />}
            title="Open Chat scoped to this document"
          >
            {isScoped ? 'In Scope' : 'Scope Chat'}
          </Button>
        </div>
      </div>
    </div>
  );
};
