import { publicDemo } from '../../api/mode';
import React, { useState } from 'react';
import { Layers, Database, Zap, FileText, ChevronRight, PanelRightClose, PanelRightOpen } from 'lucide-react';
import { useApp } from '../../context/AppContext';
import { ChatContainer } from '../chat/ChatContainer';
import { SourceCard } from '../chat/SourceCard';
import { Badge } from '../common/Badge';
import { Button } from '../common/Button';

export const AskWorkspace: React.FC = () => {
  const {
    documents,
    selectedDocId,
    setSelectedDocId,
    selectedDocName,
    activeSources,
    activeCitationIndex,
    setActiveTab,
  } = useApp();

  const [evidencePanelOpen, setEvidencePanelOpen] = useState(() => window.matchMedia('(min-width: 1100px)').matches);

  // Close evidence panel on Escape key
  React.useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && evidencePanelOpen) {
        setEvidencePanelOpen(false);
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [evidencePanelOpen]);

  return (
    <div
      style={{
        display: 'flex',
        flexDirection: 'column',
        height: '100%',
        width: '100%',
        overflow: 'hidden',
        backgroundColor: 'var(--bg-app)',
      }}
    >
      {/* Ask Sub-Header: Scope Selector Bar */}
      <div
        className="ask-sub-header"
        style={{
          padding: '0.6rem 1.5rem',
          borderBottom: '1px solid var(--border-subtle)',
          backgroundColor: 'var(--bg-card)',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          flexWrap: 'wrap',
          gap: '0.75rem',
          flexShrink: 0,
          zIndex: 10,
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem', flexWrap: 'wrap', flex: '1 1 auto', minWidth: 0 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '6px', flexShrink: 0 }}>
            <Layers size={14} style={{ color: selectedDocId ? 'var(--primary)' : 'var(--text-muted)' }} />
            <span style={{ fontSize: '11px', fontWeight: 700, color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
              Query Scope:
            </span>
          </div>

          <select
            value={selectedDocId || ''}
            onChange={(e) => setSelectedDocId(e.target.value || null)}
            aria-label="Filter queries to specific document"
            style={{
              fontSize: '12px',
              padding: '3px 8px',
              backgroundColor: 'var(--bg-input)',
              color: 'var(--text-primary)',
              borderRadius: 'var(--radius-md)',
              border: selectedDocId ? '1px solid var(--primary)' : '1px solid var(--border-subtle)',
              maxWidth: '260px',
              minWidth: 0,
              flex: '1 1 auto',
            }}
          >
            <option value="">Global (All Documents)</option>
            {documents.map((doc) => (
              <option key={doc.doc_id} value={doc.doc_id}>
                {doc.filename} ({doc.total_chunks} chunks)
              </option>
            ))}
          </select>

          {selectedDocId && (
            <div style={{ display: 'flex', alignItems: 'center', gap: '4px', flexShrink: 0 }}>
              <Badge variant="primary" size="sm">
                Locked: {selectedDocName}
              </Badge>
              <button
                onClick={() => setSelectedDocId(null)}
                style={{
                  color: 'var(--text-muted)',
                  fontSize: '11px',
                  padding: '2px 6px',
                  borderRadius: 'var(--radius-xs)',
                  backgroundColor: 'rgba(255, 255, 255, 0.06)',
                }}
                title="Clear filter and search all documents"
              >
                Clear ×
              </button>
            </div>
          )}
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem', fontSize: '11.5px', color: 'var(--text-muted)', flexShrink: 0 }}>
          <span>{documents.length} document{documents.length === 1 ? '' : 's'} available</span>
          {documents.length === 0 && (
            <Button
              variant="ghost"
              size="sm"
              onClick={() => setActiveTab('library')}
              icon={<FileText size={12} />}
              style={{ fontSize: '11px', padding: '2px 8px', color: 'var(--primary)' }}
            >
              Add Documents
            </Button>
          )}

          {/* Toggle Evidence Panel on smaller screens */}
          <button
            onClick={() => setEvidencePanelOpen(!evidencePanelOpen)}
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: '4px',
              color: evidencePanelOpen ? 'var(--primary)' : 'var(--text-muted)',
              fontSize: '11px',
              padding: '2px 6px',
              borderRadius: 'var(--radius-xs)',
              border: '1px solid var(--border-subtle)',
            }}
            title={evidencePanelOpen ? 'Hide Evidence Panel' : 'Show Evidence Panel'}
          >
            {evidencePanelOpen ? <PanelRightClose size={13} /> : <PanelRightOpen size={13} />}
            <span>Evidence</span>
          </button>
        </div>
      </div>

      {/* Main Dual Pane Content Area (Chat + Grounding Evidence) */}
      <div style={{ display: 'flex', flex: 1, minHeight: 0, overflow: 'hidden', position: 'relative' }}>
        {/* Left Column: Chat Conversation */}
        <div style={{ flex: 1, display: 'flex', flexDirection: 'column', minWidth: 0, height: '100%', overflow: 'hidden' }}>
          <ChatContainer />
        </div>

        {/* Right Column: First-Class Grounding Evidence Panel */}
        {evidencePanelOpen && (
          <>
            <div
              className="ask-evidence-backdrop"
              onClick={() => setEvidencePanelOpen(false)}
            />
            <aside
              className="ask-evidence-panel animate-slide-right"
              style={{
                backgroundColor: 'var(--bg-sidebar)',
                display: 'flex',
                flexDirection: 'column',
                height: '100%',
                overflow: 'hidden',
              }}
            >
              {/* Panel Header */}
              <div
                style={{
                  padding: '0.85rem 1.15rem',
                  borderBottom: '1px solid var(--border-subtle)',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  backgroundColor: 'rgba(0, 0, 0, 0.18)',
                  flexShrink: 0,
                  gap: '0.5rem',
                }}
              >
                <div style={{ display: 'flex', alignItems: 'center', gap: '8px', minWidth: 0 }}>
                  <Database size={15} style={{ color: 'var(--accent-cyan)', flexShrink: 0 }} />
                  <span style={{ fontSize: '0.88rem', fontWeight: 700, color: 'var(--text-primary)', letterSpacing: '-0.01em' }}>
                    Grounding Evidence
                  </span>
                </div>

                <div style={{ display: 'flex', alignItems: 'center', gap: '6px', flexShrink: 0 }}>
                  {activeSources.length > 0 ? (
                    <Badge variant="cyan" size="sm">
                      {activeSources.length} Source{activeSources.length === 1 ? '' : 's'}
                    </Badge>
                  ) : (
                    <Badge variant="neutral" size="sm">
                      Direct Response
                    </Badge>
                  )}
                  <button
                    onClick={() => setEvidencePanelOpen(false)}
                    style={{
                      color: 'var(--text-muted)',
                      padding: '3px',
                      borderRadius: 'var(--radius-sm)',
                    }}
                    title="Close evidence panel"
                    aria-label="Close evidence panel"
                  >
                    <PanelRightClose size={15} />
                  </button>
                </div>
              </div>

            {/* Panel Content Body */}
            <div style={{ flex: 1, overflowY: 'auto', padding: '0.85rem', display: 'flex', flexDirection: 'column', gap: '0.65rem' }}>
              {activeSources.length > 0 ? (
                <>
                  <div style={{ fontSize: '11px', color: 'var(--text-muted)', display: 'flex', alignItems: 'center', justifyContent: 'space-between', padding: '0 2px' }}>
                    <span>{publicDemo ? 'Matching passages' : 'Verified Qdrant Vector Matches'}</span>
                    <span>Click [n] in answer to focus</span>
                  </div>
                  {activeSources.map((source, idx) => (
                    <SourceCard
                      key={`${source.doc_id || source.source}_${idx}`}
                      source={source}
                      index={idx}
                      isHighlighted={activeCitationIndex === idx}
                    />
                  ))}
                </>
              ) : (
                <div
                  style={{
                    display: 'flex',
                    flexDirection: 'column',
                    alignItems: 'center',
                    justifyContent: 'center',
                    textAlign: 'center',
                    padding: '2.5rem 1rem',
                    gap: '0.75rem',
                    color: 'var(--text-muted)',
                    height: '100%',
                  }}
                >
                  <div
                    style={{
                      width: '42px',
                      height: '42px',
                      borderRadius: 'var(--radius-md)',
                      backgroundColor: 'rgba(255, 255, 255, 0.04)',
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'center',
                      color: 'var(--text-muted)',
                    }}
                  >
                    <Zap size={20} style={{ color: 'var(--accent-amber)', opacity: 0.85 }} />
                  </div>
                  <div>
                    <h4 style={{ fontSize: '0.88rem', fontWeight: 600, color: 'var(--text-secondary)', marginBottom: '0.25rem' }}>
                      No document evidence
                    </h4>
                    <p style={{ fontSize: '0.78rem', color: 'var(--text-muted)', lineHeight: 1.5 }}>
                      Matching sources will appear here when available.
                    </p>
                  </div>
                </div>
              )}
            </div>

            {/* Panel Footer */}
            <div
              style={{
                padding: '0.75rem 1rem',
                borderTop: '1px solid var(--border-subtle)',
                backgroundColor: 'rgba(0, 0, 0, 0.22)',
                fontSize: '11px',
                color: 'var(--text-muted)',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'space-between',
                flexShrink: 0,
              }}
            >
              <span>Evidence Pipeline</span>
              <button
                onClick={() => setActiveTab('graph')}
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  gap: '4px',
                  color: 'var(--primary)',
                  fontWeight: 600,
                  fontSize: '11px',
                }}
              >
                Knowledge Graph <ChevronRight size={12} />
              </button>
            </div>
          </aside>
        </>
      )}
    </div>
  </div>
  );
};

export default AskWorkspace;
