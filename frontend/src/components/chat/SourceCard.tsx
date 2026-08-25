import React, { useState } from 'react';
import { FileText, ChevronDown, ChevronUp, Network, Hash, BookOpen } from 'lucide-react';
import type { RAGSource } from '../../types/api';
import { ScoreMeter } from '../common/ScoreMeter';
import { Badge } from '../common/Badge';
import { Button } from '../common/Button';
import { useApp } from '../../context/AppContext';

export interface SourceCardProps {
  source: RAGSource;
  index: number;
  isHighlighted?: boolean;
}

export const SourceCard: React.FC<SourceCardProps> = ({ source, index, isHighlighted = false }) => {
  const [expanded, setExpanded] = useState(false);
  const { navigateToGraphDoc, activeCitationIndex } = useApp();

  const active = isHighlighted || activeCitationIndex === index;

  const getFormatVariant = (type?: string) => {
    switch (type?.toLowerCase()) {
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

  const displayName = source.source || (source.doc_id ? `Document (${source.doc_id})` : `Source #${index + 1}`);

  return (
    <div
      id={`evidence-card-${index}`}
      style={{
        backgroundColor: active ? 'rgba(99, 102, 241, 0.12)' : 'var(--bg-card)',
        border: active ? '1px solid var(--primary)' : '1px solid var(--border-subtle)',
        borderRadius: 'var(--radius-md)',
        overflow: 'hidden',
        transition: 'all var(--transition-fast)',
        boxShadow: active ? 'var(--shadow-glow)' : 'var(--shadow-xs)',
      }}
    >
      <div
        onClick={() => setExpanded(!expanded)}
        style={{
          padding: '0.7rem 0.85rem',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          cursor: 'pointer',
          userSelect: 'none',
          gap: '0.75rem',
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.6rem', flex: 1, minWidth: 0 }}>
          {/* Citation Index Badge */}
          <span
            style={{
              fontSize: '11px',
              fontWeight: 700,
              color: active ? '#ffffff' : 'var(--primary)',
              width: '22px',
              height: '22px',
              borderRadius: 'var(--radius-xs)',
              backgroundColor: active ? 'var(--primary)' : 'var(--primary-light)',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              flexShrink: 0,
              border: active ? '1px solid var(--primary)' : '1px solid rgba(99, 102, 241, 0.25)',
            }}
          >
            {index + 1}
          </span>

          <FileText size={15} style={{ color: 'var(--primary)', flexShrink: 0 }} />

          {/* Filename */}
          <span
            style={{
              fontSize: '0.85rem',
              fontWeight: 600,
              color: 'var(--text-primary)',
              overflow: 'hidden',
              textOverflow: 'ellipsis',
              whiteSpace: 'nowrap',
            }}
            title={displayName}
          >
            {displayName}
          </span>

          {/* Format Badge */}
          {source.document_type && (
            <Badge variant={getFormatVariant(source.document_type)} size="sm">
              {source.document_type.toUpperCase()}
            </Badge>
          )}

          {/* Page Number if present */}
          {source.page_number !== undefined && source.page_number !== null && !isNaN(source.page_number) && (
            <Badge variant="neutral" size="sm">
              p. {source.page_number}
            </Badge>
          )}
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: '0.65rem', flexShrink: 0 }}>
          {source.score !== undefined && source.score !== null && !isNaN(source.score) && (
            <ScoreMeter score={source.score} />
          )}
          <button
            type="button"
            aria-label={expanded ? 'Collapse source details' : 'Expand source details'}
            style={{ color: 'var(--text-muted)', padding: '2px', background: 'none', border: 'none', display: 'flex', alignItems: 'center' }}
          >
            {expanded ? <ChevronUp size={15} /> : <ChevronDown size={15} />}
          </button>
        </div>
      </div>

      {expanded && (
        <div
          style={{
            padding: '0.75rem 0.85rem',
            borderTop: '1px solid var(--border-subtle)',
            backgroundColor: 'rgba(0, 0, 0, 0.22)',
            fontSize: '0.82rem',
            color: 'var(--text-secondary)',
            display: 'flex',
            flexDirection: 'column',
            gap: '0.65rem',
          }}
        >
          {/* Metadata Grid */}
          <div
            style={{
              display: 'grid',
              gridTemplateColumns: 'repeat(auto-fit, minmax(130px, 1fr))',
              gap: '0.5rem',
              fontSize: '11px',
              color: 'var(--text-muted)',
            }}
          >
            {source.doc_id && (
              <div>
                <span style={{ fontWeight: 600, color: 'var(--text-secondary)' }}>Doc ID:</span>{' '}
                <span style={{ fontFamily: 'var(--font-mono)', color: '#cbd5e1' }}>{source.doc_id}</span>
              </div>
            )}
            {source.chunk_index !== undefined && source.chunk_index !== null && !isNaN(source.chunk_index) && (
              <div style={{ display: 'flex', alignItems: 'center', gap: '4px' }}>
                <Hash size={11} style={{ color: 'var(--primary)' }} />
                <span style={{ fontWeight: 600, color: 'var(--text-secondary)' }}>Chunk Index:</span>{' '}
                <span>#{source.chunk_index}</span>
              </div>
            )}
            {source.chunk_id && (
              <div style={{ gridColumn: 'span 2' }}>
                <span style={{ fontWeight: 600, color: 'var(--text-secondary)' }}>Vector Point ID:</span>{' '}
                <span style={{ fontFamily: 'var(--font-mono)', color: '#94a3b8' }}>{source.chunk_id}</span>
              </div>
            )}
            {source.page_number !== undefined && source.page_number !== null && !isNaN(source.page_number) && (
              <div style={{ display: 'flex', alignItems: 'center', gap: '4px' }}>
                <BookOpen size={11} style={{ color: 'var(--accent-cyan)' }} />
                <span style={{ fontWeight: 600, color: 'var(--text-secondary)' }}>Page:</span>{' '}
                <span>{source.page_number}</span>
              </div>
            )}
          </div>

          {/* Action button: View in graph */}
          {source.doc_id && (
            <div style={{ display: 'flex', justifyContent: 'flex-end', paddingTop: '0.35rem', borderTop: '1px solid rgba(255, 255, 255, 0.05)' }}>
              <Button
                variant="secondary"
                size="sm"
                onClick={(e) => {
                  e.stopPropagation();
                  if (source.doc_id) {
                    navigateToGraphDoc(source.doc_id);
                  }
                }}
                icon={<Network size={12} />}
                style={{ fontSize: '11px', padding: '3px 9px' }}
              >
                View in Knowledge Graph →
              </Button>
            </div>
          )}
        </div>
      )}
    </div>
  );
};
