import React from 'react';
import { Zap, BookOpen } from 'lucide-react';
import type { RouteDecision } from '../../types/api';
import { Badge } from '../common/Badge';

export interface RouteBadgeProps {
  decision?: RouteDecision;
}

export const RouteBadge: React.FC<RouteBadgeProps> = ({ decision }) => {
  if (!decision) return null;

  const isDocument = decision.route === 'DOCUMENT';

  return (
    <Badge
      variant={isDocument ? 'primary' : 'cyan'}
      size="sm"
      icon={isDocument ? <BookOpen size={12} /> : <Zap size={12} />}
      title={decision.reason ? `Route: ${decision.route} (${Math.round(decision.confidence * 100)}% confidence) - ${decision.reason}` : `Route: ${decision.route}`}
    >
      {isDocument ? 'Grounded RAG' : 'Direct AI'}
    </Badge>
  );
};
