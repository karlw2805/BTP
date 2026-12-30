"""Method-blind semantic review packet and strict offline verdict validation."""
import json
import unicodedata
from rubric import semantic_points


def norm(s):
    return ' '.join(unicodedata.normalize('NFKC', s).casefold().split())


def parse_verdict(raw, points, claims):
    """Validate shapes, excerpt provenance and permitted citation indices."""
    from protocol import strict_object
    v = strict_object(raw)
    if set(v) != {"key_points","error","responsive","support","reason"}:
        raise ValueError("Invalid verdict fields")
    if type(v["error"]) is not bool or type(v["responsive"]) is not bool or not isinstance(v["reason"],str):
        raise ValueError("Invalid verdict types")
    excerpts = v["key_points"]
    if not isinstance(excerpts,list) or len(excerpts)!=len(points):
        raise ValueError(f"Expected {len(points)} key point entries")
    answer=norm(" ".join(c["text"] for c in claims))
    hit,credited=[],{}
    for point,excerpt in zip(points,excerpts):
        if excerpt is None: continue
        if not isinstance(excerpt,str) or not excerpt.strip() or norm(excerpt) not in answer:
            raise ValueError(f"Key-point {point['id']} excerpt must occur in answer")
        hit.append(point["id"]); credited[point["id"]]=excerpt
    support=v["support"]
    if not isinstance(support,list) or len(support)!=len(claims):
        raise ValueError(f"Expected {len(claims)} support entries")
    checks=[]
    for c,indices in zip(claims,support):
        allowed={x["index"] for x in c["valid_citations"]}
        if indices is not None and (not isinstance(indices,list) or not indices or
              not all(type(j) is int and j in allowed for j in indices) or len(indices)!=len(set(indices))):
            raise ValueError(f"Claim {c['index']} support must be null or unique valid indices {sorted(allowed)}")
        checks.append({"index":c["index"],"fully_supported":indices is not None,"supporting_citations":indices or []})
    return {"key_points_met":hit,"key_point_excerpts":credited,"material_error":v["error"],
            "responsive":v["responsive"],"claim_checks":checks,"reason":v["reason"]}


def review_packet(res, q, chunks, citation_results):
    """Build method-blind evidence/rubric payload for both human and assisted review."""
    claims, offset, passages = [], 0, {}
    for i, claim in enumerate(res['answer']['claims']):
        citations = []
        for j, cit in enumerate(claim['citations']):
            check = citation_results[offset]
            offset += 1
            if check['valid']:
                passages[cit['chunk_id']] = chunks[cit['chunk_id']]['text']
                citations.append({'index': j, 'paper': check['paper'], 'quote': cit['quote'],
                                  'passage_id': cit['chunk_id']})
        claims.append({'index': i, 'text': claim['text'], 'valid_citations': citations})
    points = semantic_points(q)
    # Deliberately omit method identity and regex patterns from the judge input.
    payload = {'question': q['question'], 'reference_answer': q.get('reference_answer',''),
               'required_papers': q['papers'], 'reference_pages': q.get('evidence_pages', {}),
               'key_points': points, 'claims': claims, 'passages_by_id': passages}
    schema = {'key_points': [None] * len(points), 'error': False, 'responsive': True,
              'support': [None] * len(claims), 'reason': 'brief explanation'}
    return payload, schema


