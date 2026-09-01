import type {
  HealthResponse,
  DocumentListResponse,
  DocumentDetailResponse,
  DocumentDeleteResponse,
  DocumentIndexResponse,
  SearchResponse,
  UnifiedQueryResponse
} from '../types/api';

const RAW_BASE_URL = import.meta.env.VITE_API_BASE_URL || import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000';
const BASE_URL = RAW_BASE_URL.replace(/\/+$/, '');

export class ApiError extends Error {
  status: number;
  detail?: string;

  constructor(status: number, message: string, detail?: string) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.detail = detail;
  }
}

async function request<T>(endpoint: string, options: RequestInit = {}): Promise<T> {
  const url = `${BASE_URL}${endpoint}`;
  try {
    const response = await fetch(url, {
      ...options,
      headers: {
        ...(options.headers || {}),
      },
    });

    if (!response.ok) {
      let errorDetail = '';
      try {
        const errorJson = await response.json();
        errorDetail = errorJson.detail || errorJson.message || JSON.stringify(errorJson);
      } catch {
        errorDetail = await response.text();
      }

      let message = `Request failed with status ${response.status}`;
      if (response.status === 503) {
        message = 'Local AI Service (Ollama) is unavailable or starting up.';
      } else if (response.status === 404) {
        message = 'Requested resource was not found.';
      } else if (response.status === 413) {
        message = 'Uploaded file exceeds the maximum 50MB limit.';
      } else if (response.status === 400) {
        message = errorDetail || 'Bad request or empty query.';
      }

      throw new ApiError(response.status, message, errorDetail);
    }

    return await response.json();
  } catch (err: any) {
    if (err instanceof ApiError) {
      throw err;
    }
    throw new ApiError(0, err.message || 'Network error: Cannot reach GraphMind backend.');
  }
}

// 1. Health Check
export async function getHealth(): Promise<HealthResponse> {
  return request<HealthResponse>('/health');
}

// 2. Document Lifecycle Management
export async function getDocuments(): Promise<DocumentListResponse> {
  return request<DocumentListResponse>('/api/v1/documents');
}

export async function getDocumentDetails(docId: string): Promise<DocumentDetailResponse> {
  return request<DocumentDetailResponse>(`/api/v1/documents/${encodeURIComponent(docId)}`);
}

export async function deleteDocument(docId: string): Promise<DocumentDeleteResponse> {
  return request<DocumentDeleteResponse>(`/api/v1/documents/${encodeURIComponent(docId)}`, {
    method: 'DELETE',
  });
}

export async function indexDocument(
  file: File,
  docId?: string,
  chunkSize: number = 1000,
  chunkOverlap: number = 150
): Promise<DocumentIndexResponse> {
  const formData = new FormData();
  formData.append('file', file);
  formData.append('chunk_size', String(chunkSize));
  formData.append('chunk_overlap', String(chunkOverlap));
  if (docId) {
    formData.append('doc_id', docId);
  }

  return request<DocumentIndexResponse>('/api/v1/documents/index', {
    method: 'POST',
    body: formData,
  });
}

// 3. Semantic Vector Search
export async function searchVectors(
  query: string,
  topK: number = 5,
  docId?: string,
  source?: string
): Promise<SearchResponse> {
  return request<SearchResponse>('/api/v1/search', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({
      query,
      top_k: topK,
      ...(docId ? { doc_id: docId } : {}),
      ...(source ? { source: source } : {}),
    }),
  });
}

// 4. Unified Query (Intelligent Router + Grounded RAG)
export async function sendUnifiedQuery(
  query: string,
  topK: number = 5,
  docId?: string,
  sessionId?: string
): Promise<UnifiedQueryResponse> {
  return request<UnifiedQueryResponse>('/api/v1/query', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({
      query,
      top_k: topK,
      ...(docId ? { doc_id: docId } : {}),
      ...(sessionId ? { session_id: sessionId } : {}),
    }),
  });
}
