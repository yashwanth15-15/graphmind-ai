import React, { useState } from 'react';
import { FileText, ChevronDown, ChevronUp } from 'lucide-react';
import type { RAGSource } from '../../types/api';
import { ScoreMeter } from '../common/ScoreMeter';
import { Badge } from '../common/Badge';

export interface SourceCardProps {
  source: RAGSource;
  index: number;
}

export const SourceCard: React.FC<SourceCardProps> = ({ source, index }) => {
  const [expanded, setExpanded] = useState(false);

  return (
    <div
      style={{
        backgroundColor: 'rgba(255, 255, 255, 0.03)',
        border: '1px solid var(--border-subtle)',
        borderRadius: 'var(--radius-md)',
        overflow: 'hidden',
        transition: 'border-color var(--transition-fast)',
      }}
    >
      <div
        onClick={() => setExpanded(!expanded)}
        style={{
          padding: '0.6rem 0.85rem',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          cursor: 'pointer',
          userSelect: 'none',
          gap: '0.75rem',
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.6rem', flex: 1, minWidth: 0 }}>
          <span
            style={{
              fontSize: '11px',
              fontWeight: 700,
              color: 'var(--text-muted)',
              width: '18px',
              height: '18px',
              borderRadius: '4px',
              backgroundColor: 'rgba(255, 255, 255, 0.06)',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              flexShrink: 0,
            }}
          >
            {index + 1}
          </span>
          <FileText size={15} style={{ color: 'var(--primary)', flexShrink: 0 }} />
          <span
            style={{
              fontSize: '0.85rem',
              fontWeight: 600,
              color: 'var(--text-primary)',
              overflow: 'hidden',
              textOverflow: 'ellipsis',
              whiteSpace: 'nowrap',
            }}
            title={source.source}
          >
            {source.source}
          </span>
          {source.page_number !== undefined && source.page_number !== null && (
            <Badge variant="neutral" size="sm">
              p. {source.page_number}
            </Badge>
          )}
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem', flexShrink: 0 }}>
          {source.score !== undefined && source.score !== null && (
            <ScoreMeter score={source.score} />
          )}
          <button style={{ color: 'var(--text-muted)', padding: '2px' }}>
            {expanded ? <ChevronUp size={16} /> : <ChevronDown size={16} />}
          </button>
        </div>
      </div>

      {expanded && (
        <div
          style={{
            padding: '0.75rem 0.85rem',
            borderTop: '1px solid var(--border-subtle)',
            backgroundColor: 'rgba(0, 0, 0, 0.25)',
            fontSize: '0.85rem',
            color: 'var(--text-secondary)',
          }}
        >
          <div
            style={{
              display: 'grid',
              gridTemplateColumns: 'repeat(auto-fit, minmax(120px, 1fr))',
              gap: '0.5rem',
              fontSize: '11px',
              color: 'var(--text-muted)',
            }}
          >
            {source.doc_id && (
              <div>
                <span style={{ fontWeight: 600 }}>Doc ID:</span> {source.doc_id}
              </div>
            )}
            {source.chunk_index !== undefined && source.chunk_index !== null && (
              <div>
                <span style={{ fontWeight: 600 }}>Chunk Index:</span> {source.chunk_index}
              </div>
            )}
            {source.document_type && (
              <div>
                <span style={{ fontWeight: 600 }}>Format:</span> {source.document_type.toUpperCase()}
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
};
