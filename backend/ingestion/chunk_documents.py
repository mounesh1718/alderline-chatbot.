"""Structure-aware token-bounded chunking with source span accounting."""
from pathlib import Path
import json
import re

from langchain_text_splitters import RecursiveCharacterTextSplitter

from ingestion.schemas import Chunk, Document, digest
from ingestion.text_cleaner import markdown_table


class Chunker:
    def __init__(self, tokenizer, settings):
        self.tokenizer, self.settings = tokenizer, settings

    def count(self, text):
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def split(self, text, context, table=False):
        prefix='\n'.join(v for v in context if v)
        def embedding(body):
            return '\n'.join(v for v in (prefix,body.strip()) if v)
        if len(self.tokenizer.encode(embedding(text),add_special_tokens=True)) <= self.settings.chunk_size:
            return [(text.strip(),0,len(text),0)]
        budget=self.settings.chunk_size-self.count(prefix)-8
        if budget <= self.settings.overlap:
            raise ValueError('Section heading leaves insufficient space for content and overlap.')
        splitter=RecursiveCharacterTextSplitter(chunk_size=budget,chunk_overlap=min(self.settings.overlap,budget//3),
            length_function=self.count,keep_separator=True,strip_whitespace=False,is_separator_regex=True,
            separators=([r'\n',r'(?<=[.!?])\s+',r' ',r''] if table else [r'\n\s*\n',r'(?<=[.!?])\s+',r'\n',r' ',r'']))
        parts=splitter.split_text(text)
        result,previous_end=[],0
        for part in parts:
            start=text.find(part,max(0,previous_end-len(text))) if not result else text.find(part,max(result[-1][1]+1,previous_end-len(part)-500))
            # Source offsets must be unambiguous and cover all content.
            if start<0 or (result and start>previous_end and text[previous_end:start].strip()):
                raise ValueError('Splitter altered or skipped source content.')
            end=start+len(part)
            overlap=self.count(text[start:min(previous_end,end)]) if result else 0
            if overlap>self.settings.overlap:
                raise ValueError('Actual overlap exceeds configured token target.')
            result.append((part.strip(),start,end,overlap))
            previous_end=end
            if len(self.tokenizer.encode(embedding(part),add_special_tokens=True))>self.settings.chunk_size:
                raise ValueError('Final embedding text exceeds token limit; no silent truncation allowed.')
        if not result or text[previous_end:].strip():
            raise ValueError('Unassigned section text after splitting.')
        return result

    def chunk(self, document: Document):
        groups=[]
        pending=[]
        for page in document.pages:
            for block in page.blocks:
                if block.excluded_as_layout:
                    continue
                if block.block_type=='heading':
                    pending.append((page,block))
                    continue
                key=(block.heading,block.subheading)
                if not groups or groups[-1][0]!=key:
                    groups.append((key,[]))
                groups[-1][1].extend(pending)
                pending=[]
                groups[-1][1].append((page,block))
        if pending:
            # Retain even orphan headings rather than silently discard them.
            groups.append(((pending[-1][1].heading,pending[-1][1].subheading),pending))
        chunks=[]
        for (heading,subheading),entries in groups:
            body_entries=[entry for entry in entries if entry[1].block_type!='heading'] or entries
            sku_matches=re.findall(r'\b[A-Z]{2,8}-[A-Z]*\d[A-Z0-9-]*\b',' '.join(b.text for _,b in body_entries))
            sku=sku_matches[0] if sku_matches and document.document_type=='product_catalog' else None
            context=[heading,subheading]
            if sku and not any(sku in (v or '') for v in context):
                context.append(sku)
            # Tables use their own row-aware splitting but retain the section/product context.
            runs=[]
            for entry in body_entries:
                if entry[1].block_type=='table':
                    runs.append([entry])
                elif not runs or runs[-1][0][1].block_type=='table':
                    runs.append([entry])
                else:
                    runs[-1].append(entry)
            whole='\n\n'.join(b.text for _,b in body_entries)
            whole_embedding='\n'.join(v for v in [*context,whole] if v)
            if len(self.tokenizer.encode(whole_embedding,add_special_tokens=True))<=self.settings.chunk_size:
                runs=[body_entries]
            for run in runs:
                table=run[0][1] if len(run)==1 and run[0][1].block_type=='table' else None
                # Join wrapped native/OCR lines, retaining block paragraph gaps.
                text=''
                spans=[]
                for page,block in run:
                    if text:
                        prior=run[len(spans)-1][1]
                        gap=block.bounding_box[1]-prior.bounding_box[3]
                        text+='\n\n' if gap>7 or block.block_type=='list' else '\n'
                    start=len(text)
                    text+=block.text
                    spans.append((start,len(text),page,block))
                context=[heading,subheading]
                if sku and not any(sku in (v or '') for v in context):
                    context.append(sku)
                if table:
                    prefix=markdown_table(table.columns or [],[])
                    rows=table.rows or []
                    batches=[]
                    current=[]
                    for row in rows:
                        candidate=markdown_table(table.columns or [],current+[row])
                        full='\n'.join(v for v in [*context,candidate] if v)
                        if current and len(self.tokenizer.encode(full,add_special_tokens=True))>self.settings.chunk_size:
                            batches.append(markdown_table(table.columns or [],current))
                            current=[]
                        current.append(row)
                    if current or not rows:
                        batches.append(markdown_table(table.columns or [],current))
                    pieces=[]
                    for batch in batches:
                        # Repeat table headers even when a single pathological row must split.
                        if len(self.tokenizer.encode('\n'.join(v for v in [*context,batch] if v),add_special_tokens=True))<=self.settings.chunk_size:
                            pieces.append((batch,0,len(text),0))
                        else:
                            body=batch[len(prefix):].strip()
                            for part,_,_,overlap in self.split(body,[*context,prefix],table=True):
                                pieces.append((prefix+'\n'+part,0,len(text),overlap))
                else:
                    pieces=self.split(text,context)
                for part,start,end,overlap in pieces:
                    refs=[(p,b) for lo,hi,p,b in spans if lo<end and hi>start]
                    refs.extend((p,b) for p,b in entries if b.block_type=='heading')
                    index=len(chunks)+1
                    embedding_text='\n'.join(v for v in [*context,part] if v).strip()
                    count=len(self.tokenizer.encode(embedding_text,add_special_tokens=True))
                    recipe=digest(f'{self.settings.chunk_size}:{self.settings.overlap}:{document.processing_version}:'+Path(__file__).read_text(encoding='utf-8'))[:12]
                    chunks.append(Chunk(chunk_id=f'{document.document_id}_{document.document_version or "unversioned"}_{document.file_hash[:16]}_{recipe}_C{index:05d}',
                        document_id=document.document_id,document_name=document.document_name,document_type=document.document_type,
                        document_version=document.document_version,heading=heading,subheading=subheading,
                        page_start=min(p.page_number for p,_ in refs),page_end=max(p.page_number for p,_ in refs),
                        source_block_ids=list(dict.fromkeys(b.block_id for _,b in refs)),chunk_type='table' if table else ('mixed' if any(b.block_type=='table' for _,b in run) else 'paragraph'),
                        chunk_index=index,chunk_text=part,embedding_text=embedding_text,token_count=count,overlap_tokens=overlap,
                        extraction_method='+'.join(sorted({p.extraction_method for p,_ in refs})),
                        content_hash=digest(embedding_text),product_sku=sku))
        if not chunks:
            raise ValueError('No chunks generated.')
        assigned={i for c in chunks for i in c.source_block_ids}
        expected={b.block_id for p in document.pages for b in p.blocks if not b.excluded_as_layout}
        if assigned!=expected:
            raise ValueError(f'Unassigned source blocks: {sorted(expected-assigned)}')
        for i,chunk in enumerate(chunks):
            chunk.previous_chunk_id=chunks[i-1].chunk_id if i else None
            chunk.next_chunk_id=chunks[i+1].chunk_id if i+1<len(chunks) else None
        return chunks


def write_chunks(path: Path, chunks):
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix('.tmp')
    temporary.write_text(''.join(json.dumps(c.model_dump(),ensure_ascii=False)+'\n' for c in chunks),encoding='utf-8')
    temporary.replace(path)
