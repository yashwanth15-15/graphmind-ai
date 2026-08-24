import React from 'react';

export interface BadgeProps {
  children: React.ReactNode;
  variant?: 'primary' | 'cyan' | 'emerald' | 'amber' | 'rose' | 'neutral';
  size?: 'sm' | 'md';
  icon?: React.ReactNode;
  className?: string;
  title?: string;
}

export const Badge: React.FC<BadgeProps> = ({
  children,
  variant = 'primary',
  size = 'sm',
  icon,
  className = '',
  title,
}) => {
  const variantStyles: Record<string, React.CSSProperties> = {
    primary: {
      backgroundColor: 'rgba(99, 102, 241, 0.15)',
      color: '#a5b4fc',
      border: '1px solid rgba(99, 102, 241, 0.3)',
    },
    cyan: {
      backgroundColor: 'rgba(6, 182, 212, 0.15)',
      color: '#67e8f9',
      border: '1px solid rgba(6, 182, 212, 0.3)',
    },
    emerald: {
      backgroundColor: 'rgba(16, 185, 129, 0.15)',
      color: '#6ee7b7',
      border: '1px solid rgba(16, 185, 129, 0.3)',
    },
    amber: {
      backgroundColor: 'rgba(245, 158, 11, 0.15)',
      color: '#fcd34d',
      border: '1px solid rgba(245, 158, 11, 0.3)',
    },
    rose: {
      backgroundColor: 'rgba(244, 63, 94, 0.15)',
      color: '#fda4af',
      border: '1px solid rgba(244, 63, 94, 0.3)',
    },
    neutral: {
      backgroundColor: 'rgba(255, 255, 255, 0.07)',
      color: '#94a3b8',
      border: '1px solid rgba(255, 255, 255, 0.12)',
    },
  };

  const sizeStyles: Record<string, React.CSSProperties> = {
    sm: { padding: '2px 8px', fontSize: '11px', fontWeight: 600 },
    md: { padding: '4px 10px', fontSize: '12px', fontWeight: 600 },
  };

  return (
    <span
      title={title}
      style={{
        display: 'inline-flex',
        alignItems: 'center',
        gap: '4px',
        borderRadius: '9999px',
        lineHeight: 1.2,
        letterSpacing: '0.02em',
        textTransform: 'uppercase',
        userSelect: 'none',
        ...variantStyles[variant],
        ...sizeStyles[size],
      }}
      className={className}
    >
      {icon && <span style={{ display: 'flex', alignItems: 'center' }}>{icon}</span>}
      {children}
    </span>
  );
};
