import React from 'react';
import { DocumentList } from '../documents/DocumentList';

export const LibraryWorkspace: React.FC = () => {
  return (
    <div style={{ width: '100%', height: '100%', overflow: 'hidden', display: 'flex', flexDirection: 'column' }}>
      <DocumentList />
    </div>
  );
};

export default LibraryWorkspace;
