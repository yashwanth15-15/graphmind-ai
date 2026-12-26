// Stateless public edition. No shared uploads, external model calls or private data.
const library = {
  retrieval: ['GraphMind guide.txt',
    'GraphMind helps readers find evidence in documents. This public demo ranks sample passages by keyword relevance and quotes them with citations. The full local application uses FastAPI, Qdrant and Ollama.',
    'Hybrid search combines keyword retrieval with semantic retrieval. BM25 rewards matching terms, especially rare terms. Dense embeddings can match passages with related meanings even when their wording differs.',
    'Reciprocal rank fusion (RRF) combines ranked lists by adding a contribution of 1 / (k + rank) for each occurrence. The lists do not need comparable raw scores.',
    'Reranking compares a question with each candidate passage. This can improve the first result, but the extra model calls add latency.',
    'Citations link an answer to a source passage. Check whether the passage supports the claim before relying on the answer.'],
  memory: ['Operating systems.txt',
    'A page fault occurs when a process accesses a virtual memory page without a usable mapping. The operating system must handle the fault before the instruction can resume.',
    'A major page fault slows a program down because it requires reading data from storage, which is much slower than accessing RAM. A minor fault can be resolved without disk input.',
    'Thrashing happens when processes spend most of their time moving pages between storage and memory instead of executing useful instructions.'],
  algorithms: ['Algorithms.txt',
    'Binary search requires a sorted sequence. Compare the target with the middle element, then discard the half that cannot contain the target.',
    'Binary search takes O(log n) comparisons because each step halves the remaining search interval. Iterative binary search needs constant extra space.',
    'Linear search checks elements one by one. It works on unsorted data but may require n comparisons in the worst case.']
};

const documents = Object.entries(library).map(([doc_id, [filename, ...texts]]) => ({
  doc_id, filename, document_type: 'txt', total_chunks: texts.length, page_count: 1,
  page_numbers: [1], chunks: texts.map((text_preview, chunk_index) => ({
    chunk_index, chunk_id: doc_id + '-' + chunk_index, page_number: 1, text_preview
  }))
}));
const stop = new Set('a an the of how does do is it in on for to and or what why which are with me explain about can i you tell please from that this work works'.split(' '));
const terms = text => (text.toLowerCase().match(/[a-z0-9]+/g) || [])
  .filter(t => !stop.has(t)).map(t => t.replace(/([^s])s$/, '$1'));
const rows = documents.flatMap(d => d.chunks.map(c => ({
  ...c, doc_id:d.doc_id, source:d.filename, tokens:terms(c.text_preview)
})));
const avg = rows.reduce((n,r) => n+r.tokens.length,0)/rows.length;

function search(query, scope, limit) {
  const words = [...new Set(terms(query))].slice(0,40);
  const weights = words.map(w => Math.log((rows.length+1)/(0.5+rows.filter(r=>r.tokens.includes(w)).length)));
  return rows.filter(r => !scope || r.doc_id === scope).map(({tokens,text_preview,...meta}) => {
    const score = words.reduce((sum,w,i) => {
      const f = tokens.filter(t=>t===w).length;
      return sum + weights[i]*f*2.2/(f+1.2*(0.25+0.75*tokens.length/avg));
    },0);
    return {...meta, document_type:'txt', text:text_preview, score:score/(1+score)};
  }).filter(r=>r.score>0).sort((a,b)=>b.score-a.score).slice(0,limit);
}

export default function handler(req,res) {
  res.setHeader('Cache-Control','no-store');
  const path = req.query.path;
  const fail = (code,detail) => res.status(code).json({detail});
  const base = '/api/v1/documents';
  if (req.method === 'GET') {
    if (path === '/health') return res.json({status:'ok',message:'Public excerpt search'});
    if (path === base) return res.json({total_documents:documents.length,documents:documents.map(({chunks,page_numbers,...d})=>d)});
    const doc = documents.find(d => path === base+'/'+d.doc_id);
    return doc ? res.json(doc) : fail(404,'Document not found');
  }
  if (req.method !== 'POST' || !['/api/v1/query','/api/v1/search'].includes(path)) return fail(405,'Read-only sample library');
  const {query,doc_id,top_k} = req.body || {};
  if (typeof query !== 'string' || !query.trim() || query.length>2000) return fail(400,'Enter a question of up to 2000 characters.');
  if (doc_id && !documents.some(d=>d.doc_id===doc_id)) return fail(404,'Unknown document');
  const results = search(query,doc_id,Number.isInteger(top_k)?Math.max(1,Math.min(top_k,10)):5);
  if (path === '/api/v1/search') return res.json({query,results});
  const sources = results.slice(0,2).filter(r=>r.score>=results[0].score*0.75);
  const answer = sources.length ? sources.map((s,i)=>s.text+' ['+(i+1)+']').join('\n\n')
    : 'No matching passage in this selection. Try a question about hybrid search, page faults or binary search, or select all documents.';
  return res.json({query,answer,sources,route_decision:{route:'DOCUMENT',confidence:1,reason:'Fixed document-only route. Excerpts are ranked using BM25.'}});
}
