import {test} from 'node:test';
import assert from 'node:assert/strict';
import handler from '../api/demo.js';
function call(path,body,method=body?'POST':'GET') {
  const res={code:200,setHeader(){},status(c){this.code=c;return this},json(data){return {code:this.code,data}}};
  return handler({method,query:{path},body},res);
}
const query=(query,doc_id)=>call('/api/v1/query',{query,doc_id}).data;
test('health and library',()=>{
  assert.equal(call('/health').data.status,'ok');
  assert.equal(call('/api/v1/documents').data.total_documents,3);
});
for(const [question,expected] of [
  ['How does hybrid search work?','BM25'],
  ['Why does a major page fault slow a program down?','storage'],
  ['What is reciprocal rank fusion?','ranked lists'],
  ['Why does binary search take O(log n) comparisons?','halves']
]) test(question,()=>{
  const {answer,sources}=query(question);
  assert.equal(sources.length,1);
  assert.ok(sources[0].text.includes(expected));
  for(const [i,s] of sources.entries()){
    const doc=call('/api/v1/documents/'+s.doc_id).data;
    assert.equal(doc.chunks[s.chunk_index].text_preview,s.text);
    assert.ok(answer.includes(s.text+' ['+(i+1)+']'));
  }
});
test('scope, abstention, input bounds and read-only access',()=>{
  assert.equal(query('page fault','algorithms').sources.length,0);
  assert.equal(query('weather tomorrow').sources.length,0);
  assert.equal(call('/api/v1/query',{query:' '}).code,400);
  assert.equal(call('/api/v1/query',{query:'a'.repeat(2001)}).code,400);
  assert.equal(call('/api/v1/documents/memory',null,'DELETE').code,405);
});
