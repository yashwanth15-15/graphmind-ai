import { publicDemo } from '../../api/mode';
import React from 'react';
import { useApp } from '../../context/AppContext';
import { Layers, RefreshCw, Menu, X } from 'lucide-react';
import { Button } from '../common/Button';

export const Header: React.FC = () => {
  const {
    activeTab,
    selectedDocId,
    selectedDocName,
    setSelectedDocId,
    refreshDocuments,
    loadingDocuments,
    mobileMenuOpen,
    setMobileMenuOpen,
  } = useApp();

  const getTitle = () => {
    switch (activeTab) {
      case 'ask':
        return 'Ask GraphMind Intelligence';
      case 'library':
        return 'Knowledge Library & Ingestion';
      case 'graph':
        return 'Knowledge Graph Explorer';
      case 'quizzes':
        return 'Knowledge Quizzes & Active Recall';
      case 'tools':
        return 'Vector Similarity Workbench';
      default:
        return 'GraphMind AI';
    }
  };

  const getSubtitle = () => {
    if (publicDemo) return 'Public demo · Sample documents · Cited excerpts, no AI generation';
    switch (activeTab) {
      case 'ask':
        return 'Synthesize grounded answers with verified citations and automated query routing';
      case 'library':
        return 'Manage document lifecycle, inspect vector chunks, and index knowledge into Qdrant';
      case 'graph':
        return 'Explore structural document-to-chunk graph relationships and point metadata';
      case 'quizzes':
        return 'Automated question generation and spaced recall exercises (Coming Soon)';
      case 'tools':
        return 'Developer workbench for raw Qdrant semantic search and cosine similarity analysis';
      default:
        return 'Evidence-First AI Knowledge Workspace';
    }
  };

  return (
    <header
      className="header-container"
      style={{
        padding: '0.85rem 1.5rem',
        borderBottom: '1px solid var(--border-subtle)',
        backgroundColor: 'var(--bg-app)',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'space-between',
        flexShrink: 0,
        gap: '0.75rem',
        zIndex: 20,
      }}
    >
      <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem', minWidth: 0, flex: 1 }}>
        {/* Mobile Hamburger Toggle */}
        <button
          onClick={() => setMobileMenuOpen(!mobileMenuOpen)}
          style={{
            display: 'none',
            color: 'var(--text-secondary)',
            padding: '6px',
            borderRadius: 'var(--radius-sm)',
            backgroundColor: 'var(--bg-card)',
            border: '1px solid var(--border-subtle)',
            flexShrink: 0,
          }}
          className="mobile-menu-btn"
          aria-label="Toggle navigation menu"
        >
          {mobileMenuOpen ? <X size={18} /> : <Menu size={18} />}
        </button>

        <div style={{ minWidth: 0 }}>
          <h2
            style={{
              fontSize: '1.15rem',
              fontWeight: 700,
              color: 'var(--text-primary)',
              letterSpacing: '-0.01em',
              lineHeight: 1.3,
            }}
            className="truncate"
          >
            {getTitle()}
          </h2>
          <p
            style={{
              fontSize: '0.8rem',
              color: 'var(--text-muted)',
              lineHeight: 1.3,
              marginTop: '1px',
            }}
            className="header-subtitle truncate"
          >
            {getSubtitle()}
          </p>
        </div>
      </div>

      <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', flexShrink: 0 }}>
        {/* Active Scope Pill */}
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            gap: '6px',
            backgroundColor: 'var(--bg-surface)',
            padding: '4px 8px',
            borderRadius: 'var(--radius-full)',
            border: selectedDocId ? '1px solid rgba(99, 102, 241, 0.4)' : '1px solid var(--border-subtle)',
            fontSize: '11.5px',
            minWidth: 0,
          }}
        >
          <Layers size={13} style={{ color: selectedDocId ? 'var(--primary)' : 'var(--text-muted)', flexShrink: 0 }} />
          <span style={{ color: 'var(--text-muted)', fontSize: '11px', flexShrink: 0 }}>Scope:</span>
          <span
            style={{
              fontWeight: 600,
              color: selectedDocId ? '#a5b4fc' : 'var(--text-secondary)',
              maxWidth: '120px',
            }}
            className="header-scope-text truncate"
            title={selectedDocName}
          >
            {selectedDocName}
          </span>
          {selectedDocId && (
            <button
              onClick={() => setSelectedDocId(null)}
              style={{
                marginLeft: '2px',
                color: 'var(--text-muted)',
                fontSize: '12px',
                padding: '0 2px',
                lineHeight: 1,
                flexShrink: 0,
              }}
              title="Clear document scope filter (search all documents)"
            >
              ×
            </button>
          )}
        </div>

        {/* Quick Refresh Sync Button */}
        <Button
          variant="secondary"
          size="sm"
          onClick={refreshDocuments}
          loading={loadingDocuments}
          icon={<RefreshCw size={13} />}
          title="Refresh document inventory"
        >
          Sync
        </Button>
      </div>
    </header>
  );
};
