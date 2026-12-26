import { publicDemo } from '../../api/mode';
import React from 'react';
import { Zap, BookOpen } from 'lucide-react';
import type { RouteDecision } from '../../types/api';
import { Badge } from '../common/Badge';

export interface RouteBadgeProps {
  decision?: RouteDecision;
}

export const RouteBadge: React.FC<RouteBadgeProps> = ({ decision }) => {
  if (!decision) return null;
  if (publicDemo) return <small>Sample library · BM25 search</small>;

  const isDocument = decision.route === 'DOCUMENT';
  const confidencePercent = Math.round((decision.confidence ?? 1) * 100);

  return (
    <Badge
      variant={isDocument ? 'primary' : 'cyan'}
      size="sm"
      icon={isDocument ? <BookOpen size={11} /> : <Zap size={11} />}
      title={
        decision.reason
          ? `Routing: ${isDocument ? 'Document RAG' : 'Direct Answer'} (${confidencePercent}% confidence) — ${decision.reason}`
          : `Routing: ${decision.route}`
      }
    >
      {isDocument ? `Grounded RAG (${confidencePercent}%)` : `Direct Answer (${confidencePercent}%)`}
    </Badge>
  );
};
