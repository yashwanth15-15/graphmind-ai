import React from 'react';
import type { SearchResultItem } from '../../types/api';
import { ScoreMeter } from '../common/ScoreMeter';
import { Badge } from '../common/Badge';
import { FileText } from 'lucide-react';

export interface SearchResultCardProps {
  result: SearchResultItem;
  rank: number;
}

export const SearchResultCard: React.FC<SearchResultCardProps> = ({ result, rank }) => {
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
        transition: 'border-color var(--transition-fast)',
      }}
    >
      {/* Top line: Rank + Source + Page + Relevance Score */}
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: '0.5rem' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
          <span
            style={{
              fontSize: '11px',
              fontWeight: 700,
              color: 'var(--primary)',
              backgroundColor: 'var(--primary-light)',
              borderRadius: 'var(--radius-sm)',
              padding: '2px 6px',
            }}
          >
            Rank #{rank}
          </span>

          <div style={{ display: 'flex', alignItems: 'center', gap: '5px' }}>
            <FileText size={15} style={{ color: 'var(--text-muted)' }} />
            <span style={{ fontWeight: 600, fontSize: '0.9rem', color: 'var(--text-primary)' }}>
              {result.source}
            </span>
          </div>

          {result.page_number && (
            <Badge variant="neutral" size="sm">
              Page {result.page_number}
            </Badge>
          )}

          {result.document_type && (
            <Badge variant="cyan" size="sm">
              {result.document_type.toUpperCase()}
            </Badge>
          )}
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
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
          padding: '0.85rem',
          fontSize: '0.88rem',
          color: '#e2e8f0',
          lineHeight: 1.5,
          whiteSpace: 'pre-wrap',
          wordBreak: 'break-word',
          fontFamily: 'inherit',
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
        }}
      >
        {result.doc_id && (
          <div>
            <span style={{ fontWeight: 600 }}>Doc ID:</span> {result.doc_id}
          </div>
        )}
        {result.chunk_index !== undefined && (
          <div>
            <span style={{ fontWeight: 600 }}>Chunk Index:</span> {result.chunk_index}
          </div>
        )}
        {result.chunk_id && (
          <div>
            <span style={{ fontWeight: 600 }}>Vector Point ID:</span> {result.chunk_id}
          </div>
        )}
      </div>
    </div>
  );
};
