import React from 'react';
import type { SearchResultItem } from '../../types/api';
import { ScoreMeter } from '../common/ScoreMeter';
import { Badge } from '../common/Badge';
import { FileText, Hash } from 'lucide-react';

export interface SearchResultCardProps {
  result: SearchResultItem;
  rank: number;
}

export const SearchResultCard: React.FC<SearchResultCardProps> = ({ result, rank }) => {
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

  return (
    <div
      style={{
        backgroundColor: 'var(--bg-card)',
        border: '1px solid var(--border-subtle)',
        borderRadius: 'var(--radius-lg)',
        padding: '1.25rem',
        display: 'flex',
        flexDirection: 'column',
        gap: '0.75rem',
        boxShadow: 'var(--shadow-sm)',
        transition: 'all var(--transition-fast)',
      }}
      onMouseEnter={(e) => {
        e.currentTarget.style.borderColor = 'var(--border-medium)';
        e.currentTarget.style.backgroundColor = 'var(--bg-card-hover)';
      }}
      onMouseLeave={(e) => {
        e.currentTarget.style.borderColor = 'var(--border-subtle)';
        e.currentTarget.style.backgroundColor = 'var(--bg-card)';
      }}
    >
      {/* Top line: Rank + Source + Page + Relevance Score */}
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: '0.5rem' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
          <span
            style={{
              fontSize: '11px',
              fontWeight: 700,
              color: '#ffffff',
              backgroundColor: 'var(--primary)',
              borderRadius: 'var(--radius-xs)',
              padding: '2px 7px',
              boxShadow: '0 0 8px rgba(99, 102, 241, 0.3)',
            }}
          >
            Rank #{rank}
          </span>

          <div style={{ display: 'flex', alignItems: 'center', gap: '5px' }}>
            <FileText size={15} style={{ color: 'var(--primary)' }} />
            <span style={{ fontWeight: 700, fontSize: '0.9rem', color: 'var(--text-primary)' }}>
              {result.source}
            </span>
          </div>

          {result.document_type && (
            <Badge variant={getFormatVariant(result.document_type)} size="sm">
              {result.document_type.toUpperCase()}
            </Badge>
          )}

          {result.page_number !== undefined && result.page_number !== null && !isNaN(result.page_number) && (
            <Badge variant="neutral" size="sm">
              p. {result.page_number}
            </Badge>
          )}
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
          <span style={{ fontSize: '11px', color: 'var(--text-muted)' }}>Cosine Sim:</span>
          <ScoreMeter score={result.score} />
        </div>
      </div>

      {/* Chunk Content Text */}
      <div
        style={{
          backgroundColor: 'var(--bg-input)',
          border: '1px solid var(--border-subtle)',
          borderRadius: 'var(--radius-md)',
          padding: '0.85rem 1rem',
          fontSize: '0.85rem',
          color: '#e2e8f0',
          lineHeight: 1.5,
          whiteSpace: 'pre-wrap',
          wordBreak: 'break-word',
        }}
      >
        {result.text}
      </div>

      {/* Metadata footer */}
      <div
        style={{
          display: 'flex',
          alignItems: 'center',
          gap: '1.25rem',
          fontSize: '11px',
          color: 'var(--text-muted)',
          flexWrap: 'wrap',
          borderTop: '1px solid rgba(255, 255, 255, 0.04)',
          paddingTop: '0.5rem',
        }}
      >
        {result.doc_id && (
          <div>
            <span style={{ fontWeight: 600, color: 'var(--text-secondary)' }}>Doc ID:</span>{' '}
            <span style={{ fontFamily: 'var(--font-mono)' }}>{result.doc_id}</span>
          </div>
        )}
        {result.chunk_index !== undefined && result.chunk_index !== null && !isNaN(result.chunk_index) && (
          <div style={{ display: 'flex', alignItems: 'center', gap: '4px' }}>
            <Hash size={11} style={{ color: 'var(--primary)' }} />
            <span style={{ fontWeight: 600, color: 'var(--text-secondary)' }}>Chunk Index:</span>{' '}
            <span>#{result.chunk_index}</span>
          </div>
        )}
        {result.chunk_id && (
          <div>
            <span style={{ fontWeight: 600, color: 'var(--text-secondary)' }}>Point ID:</span>{' '}
            <span style={{ fontFamily: 'var(--font-mono)' }}>{result.chunk_id}</span>
          </div>
        )}
      </div>
    </div>
  );
};
