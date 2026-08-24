import React from 'react';
import { useApp } from '../../context/AppContext';
import { Layers, RefreshCw } from 'lucide-react';
import { Button } from '../common/Button';

export const Header: React.FC = () => {
  const { activeTab, selectedDocId, selectedDocName, setSelectedDocId, refreshDocuments, loadingDocuments } =
    useApp();

  const getTitle = () => {
    switch (activeTab) {
      case 'chat':
        return 'Grounded Knowledge Chat';
      case 'documents':
        return 'Document Base & Ingestion';
      case 'search':
        return 'Vector Similarity Explorer';
    }
  };

  const getSubtitle = () => {
    switch (activeTab) {
      case 'chat':
        return 'Ask questions with automated query routing and grounded source citations';
      case 'documents':
        return 'Upload, inspect chunk splits, compute embeddings, and manage Qdrant vectors';
      case 'search':
        return 'Direct semantic search inspection and chunk relevance debugging';
    }
  };

  return (
    <header
      style={{
        padding: '1rem 1.75rem',
        borderBottom: '1px solid var(--border-subtle)',
        backgroundColor: 'var(--bg-app)',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'space-between',
        flexShrink: 0,
      }}
    >
      <div>
        <h2 style={{ fontSize: '1.25rem', fontWeight: 700, color: 'var(--text-primary)', letterSpacing: '-0.01em' }}>
          {getTitle()}
        </h2>
        <p style={{ fontSize: '0.85rem', color: 'var(--text-muted)' }}>{getSubtitle()}</p>
      </div>

      <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem' }}>
        {/* Active Scope Badge */}
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            gap: '6px',
            backgroundColor: 'var(--bg-card)',
            padding: '4px 10px',
            borderRadius: 'var(--radius-full)',
            border: '1px solid var(--border-subtle)',
            fontSize: '12px',
          }}
        >
          <Layers size={13} style={{ color: selectedDocId ? 'var(--primary)' : 'var(--text-muted)' }} />
          <span style={{ color: 'var(--text-muted)' }}>Scope:</span>
          <span style={{ fontWeight: 600, color: selectedDocId ? '#a5b4fc' : 'var(--text-secondary)' }}>
            {selectedDocName}
          </span>
          {selectedDocId && (
            <button
              onClick={() => setSelectedDocId(null)}
              style={{
                marginLeft: '4px',
                color: 'var(--text-muted)',
                fontSize: '11px',
                padding: '0 2px',
              }}
              title="Clear document scope (search all documents)"
            >
              ×
            </button>
          )}
        </div>

        {/* Quick Refresh Button */}
        <Button
          variant="secondary"
          size="sm"
          onClick={refreshDocuments}
          loading={loadingDocuments}
          icon={<RefreshCw size={14} />}
          title="Refresh indexed documents"
        >
          Sync
        </Button>
      </div>
    </header>
  );
};
