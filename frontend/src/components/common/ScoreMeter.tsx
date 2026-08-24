import React from 'react';

export interface ScoreMeterProps {
  score: number; // 0.0 to 1.0
  threshold?: number;
  showPercentage?: boolean;
}

export const ScoreMeter: React.FC<ScoreMeterProps> = ({
  score,
  threshold = 0.3,
  showPercentage = true,
}) => {
  const percentage = Math.min(100, Math.max(0, Math.round(score * 100)));
  const isAboveThreshold = score >= threshold;

  // Determine color based on relevance tiers
  let barColor = 'var(--accent-rose)';
  let textColor = '#fda4af';
  if (score >= 0.75) {
    barColor = 'var(--accent-emerald)';
    textColor = '#6ee7b7';
  } else if (score >= 0.5) {
    barColor = 'var(--accent-cyan)';
    textColor = '#67e8f9';
  } else if (score >= 0.3) {
    barColor = 'var(--accent-amber)';
    textColor = '#fcd34d';
  }

  return (
    <div style={{ display: 'flex', alignItems: 'center', gap: '8px', minWidth: '120px' }}>
      <div
        style={{
          flex: 1,
          height: '6px',
          backgroundColor: 'rgba(255, 255, 255, 0.1)',
          borderRadius: 'var(--radius-full)',
          overflow: 'hidden',
          position: 'relative',
        }}
      >
        <div
          style={{
            height: '100%',
            width: `${percentage}%`,
            backgroundColor: barColor,
            borderRadius: 'var(--radius-full)',
            transition: 'width 0.4s ease',
          }}
        />
      </div>
      {showPercentage && (
        <span
          style={{
            fontSize: '11px',
            fontWeight: 600,
            color: textColor,
            minWidth: '34px',
            textAlign: 'right',
          }}
          title={isAboveThreshold ? 'Above Relevance Threshold' : 'Below Relevance Threshold'}
        >
          {percentage}%
        </span>
      )}
    </div>
  );
};
